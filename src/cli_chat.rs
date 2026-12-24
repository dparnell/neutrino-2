//! Terminal chat REPL and the throughput benchmark.

use crate::{Loaded, engine, metrics, sampler, text};
use anyhow::Result;
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::sync::Arc;

pub fn repl(engine: engine::EngineHandle, tp: Arc<text::TextProcessor>, effort: &str, temperature: f32, max_tokens: usize) -> Result<()> {
    let mut messages: Vec<Value> = Vec::new();
    println!("Neutrino-2 chat. Powered by Neutrino, Fermion Research\nCommands: /reset, /effort <none|minimal|low|medium|high|xhigh>, /quit");
    let mut effort = effort.to_string();
    let stdin = std::io::stdin();
    loop {
        print!("\n> ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            return Ok(());
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "/quit" || line == "/exit" {
            return Ok(());
        }
        if line == "/reset" {
            messages.clear();
            println!("(conversation cleared)");
            continue;
        }
        if let Some(e) = line.strip_prefix("/effort ") {
            effort = e.trim().to_string();
            println!("(reasoning effort: {effort})");
            continue;
        }
        messages.push(json!({"role": "user", "content": line}));
        let rendered = tp.render(&Value::Array(messages.clone()), None, Some(&json!(effort)), None)?;
        let prompt = tp.encode(&rendered)?;
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let id = metrics::metrics().queued("cli", "text".into(), "text", true, prompt.len());
        let sampling = sampler::SamplingParams { temperature, ..Default::default() };
        engine.submit(engine::GenRequest { id, prompt, thinking_budget: engine::default_thinking_budget(Some(&json!(effort)), max_tokens), max_tokens, sampling, stop: vec![], raw: false, tools: false, events: tx })?;
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut in_reasoning = false;
        while let Some(ev) = rx.blocking_recv() {
            match ev {
                engine::GenEvent::Reasoning(s) => {
                    if !in_reasoning {
                        print!("\x1b[2m[thinking] ");
                        in_reasoning = true;
                    }
                    print!("{s}");
                    reasoning.push_str(&s);
                }
                engine::GenEvent::Content(s) => {
                    if in_reasoning {
                        print!("\x1b[0m\n\n");
                        in_reasoning = false;
                    }
                    print!("{s}");
                    content.push_str(&s);
                }
                engine::GenEvent::ToolCall { name, arguments } => println!("[tool call {name}({arguments})]"),
                engine::GenEvent::Progress { .. } => {}
                engine::GenEvent::Done { usage, finish } => {
                    if in_reasoning {
                        print!("\x1b[0m");
                    }
                    println!(
                        "\n\x1b[2m[{} prompt tokens ({} cached), {} generated, {}]\x1b[0m",
                        usage.prompt_tokens,
                        usage.cached_tokens,
                        usage.completion_tokens,
                        finish.as_str()
                    );
                    break;
                }
                engine::GenEvent::Error(e) => {
                    println!("\nerror: {e}");
                    break;
                }
            }
            std::io::stdout().flush()?;
        }
        let mut msg = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            msg["reasoning_content"] = json!(reasoning);
        }
        messages.push(msg);
    }
}

pub fn bench(l: &mut Loaded, lens: &[usize], n_gen: usize, batches: &[usize]) -> Result<()> {
    let corpus = l.tp.encode(&include_str!("../docs/FORMAT.md").repeat(64))?;
    for &n in lens {
        l.model.reset(&l.gpu);
        let ids = &corpus[..n.min(corpus.len())];
        let t0 = std::time::Instant::now();
        let mut pos = 0;
        let mut logits = None;
        while pos < ids.len() {
            let c = l.model.tm.min(ids.len() - pos);
            logits = l.model.forward(&mut l.gpu, &ids[pos..pos + c], pos, pos + c == ids.len())?;
            pos += c;
        }
        let pf = t0.elapsed().as_secs_f64();
        show_profile(&l.gpu, "prefill", ids.len().div_ceil(l.model.tm));
        let mut next = sampler::argmax(&logits.unwrap());
        let t1 = std::time::Instant::now();
        for i in 0..n_gen {
            let lg = l.model.forward(&mut l.gpu, &[next], ids.len() + i, true)?.unwrap();
            next = sampler::argmax(&lg);
        }
        let dt = t1.elapsed().as_secs_f64();
        show_profile(&l.gpu, "decode", n_gen);
        println!(
            "prompt {:>6}: prefill {:>7.1} tok/s ({pf:.2} s) | decode {:>6.2} tok/s",
            ids.len(),
            ids.len() as f64 / pf,
            n_gen as f64 / dt
        );
        // short batches, as used to verify drafted tokens
        let mut pos = ids.len() + n_gen;
        for &b in batches {
            let reps = (n_gen / 2).max(4);
            l.model.forward(&mut l.gpu, &corpus[..b], pos, true)?;
            l.gpu.take_profile();
            let t = std::time::Instant::now();
            for i in 0..reps {
                l.model.forward(&mut l.gpu, &corpus[i * b..(i + 1) * b], pos + (i + 1) * b, true)?;
            }
            println!("  batch of {b:>2}: {:.2} ms", t.elapsed().as_secs_f64() * 1e3 / reps as f64);
            show_profile(&l.gpu, "batch", reps);
            pos += (reps + 1) * b;
        }
    }
    Ok(())
}

fn show_profile(gpu: &crate::gpu::Gpu, what: &str, passes: usize) {
    let p = gpu.take_profile();
    if p.is_empty() {
        return;
    }
    println!("{what}: {:.2} ms of GPU time per forward pass", p.iter().map(|x| x.2).sum::<f64>() / passes as f64);
    for (k, n, ms) in p {
        println!("  {:<22} {:>6.1} dispatches {:>9.3} ms", format!("{k:?}"), n as f64 / passes as f64, ms / passes as f64);
    }
}
