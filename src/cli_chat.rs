//! Terminal chat REPL and the throughput benchmark.

use crate::model::Part;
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
        engine.submit(engine::GenRequest { id, index: 0, prompt, thinking_budget: engine::default_thinking_budget(Some(&json!(effort)), max_tokens), max_tokens, sampling, stop: vec![], raw: false, tools: false, logprobs: None, grammar: None, events: tx })?;
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut in_reasoning = false;
        while let Some(ev) = rx.blocking_recv() {
            match ev.1 {
                engine::GenEvent::Reasoning(s) => {
                    if !in_reasoning {
                        print!("\x1b[2m[thinking] ");
                        in_reasoning = true;
                    }
                    print!("{s}");
                    reasoning.push_str(&s);
                }
                engine::GenEvent::Content(s, _) => {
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
        l.model.reset(&l.gpu, 0);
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

/// Compare the logits of `ids[start..]` with plain decoding, evaluated in three other ways: one at
/// a time after a prefill in other chunks (the control: rounding alone), in batches of 1 to 5, and
/// in such batches followed by 3 wrong tokens that are dropped again.
pub fn check_batches(l: &mut Loaded, ids: &[u32], start: usize) -> Result<()> {
    let run = |l: &mut Loaded, chunk: usize, sizes: &[usize], wrong: u32| -> Result<Vec<f32>> {
        l.model.reset(&l.gpu, 0);
        for (i, c) in ids[..start].chunks(chunk).enumerate() {
            l.model.forward(&mut l.gpu, c, i * chunk, false)?;
        }
        let (mut pos, mut out) = (start, Vec::new());
        for size in sizes.iter().cycle() {
            let n = (*size).min(ids.len() - pos);
            if n == 0 {
                break;
            }
            let mut batch = ids[pos..pos + n].to_vec();
            batch.extend((1..=wrong).map(|i| i * 1000 + pos as u32));
            let r = l.model.run(&mut l.gpu, &[Part { seq: 0, pos, tokens: &batch }], crate::model::Want::All)?.unwrap();
            out.extend_from_slice(&r.logits[..n * l.model.n_vocab]);
            pos += n;
        }
        Ok(out)
    };
    let (tm, nv) = (l.model.tm, l.model.n_vocab);
    let plain = run(l, tm, &[1], 0)?;
    let batches = [1, 2, 3, 4, 5];
    for (name, chunk, sizes, wrong) in [("other prefill chunks", tm * 4 / 5, &[1][..], 0), ("batches", tm, &batches, 0), ("batches with wrong drafts", tm, &batches, 3)] {
        let other = run(l, chunk, sizes, wrong)?;
        let mut kl = Vec::new();
        for (i, (a, b)) in plain.chunks(nv).zip(other.chunks(nv)).enumerate() {
            let d = crate::logit_stats(a, b).1;
            kl.push(d);
            let x = crate::top_k(a, 2);
            if x[0].0 as u32 != sampler::argmax(b) {
                println!("  position {}: another top token; margin in plain decoding {:.4}, KL {d:.1e}", start + i, x[0].1 - x[1].1);
            }
        }
        kl.sort_by(f64::total_cmp);
        println!("{name:<26} KL median {:.1e}, 90% {:.1e}, largest {:.1e}", kl[kl.len() / 2], kl[kl.len() * 9 / 10], kl[kl.len() - 1]);
    }
    Ok(())
}

/// Perplexity of `ids[start..]`, given the tokens before it.
pub fn perplexity(l: &mut Loaded, ids: &[u32], start: usize) -> Result<()> {
    let (tm, nv) = (l.model.tm, l.model.n_vocab);
    l.model.reset(&l.gpu, 0);
    for (i, c) in ids[..start].chunks(tm).enumerate() {
        l.model.forward(&mut l.gpu, c, i * tm, false)?;
    }
    let (mut nll, mut right, mut n) = (0.0f64, 0, 0);
    // the last token is only predicted
    let last = ids.len() - 1;
    for (i, c) in ids[start..last].chunks(crate::gpu::SHORT as usize).enumerate() {
        let pos = start + i * crate::gpu::SHORT as usize;
        let out = l.model.run(&mut l.gpu, &[Part { seq: 0, pos, tokens: c }], crate::model::Want::All)?.unwrap();
        for (j, row) in out.logits.chunks(nv).take(c.len()).enumerate() {
            let next = ids[pos + j + 1];
            nll -= engine::TokenLogprob::new(row, next, 0, 0).logprob as f64;
            right += (sampler::argmax(row) == next) as usize;
            n += 1;
        }
    }
    println!("{n} tokens after {start}: perplexity {:.4}, top token right {:.2}%", (nll / n as f64).exp(), 100.0 * right as f64 / n as f64);
    Ok(())
}
