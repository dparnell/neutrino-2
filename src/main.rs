mod cli_chat;
mod codec;
mod config;
mod download;
mod draft;
mod engine;
mod gpu;
mod metrics;
mod model;
mod qmat;
mod reference;
mod sampler;
mod server;
mod text;
mod tui;
mod weights;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "neutrino", version, about = "Neutrino-2 inference engine (Rust + wgpu). Powered by Neutrino, Fermion Research.")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
enum Kv {
    F16,
    Int8,
}

#[derive(clap::Args, Clone)]
struct ModelArgs {
    /// Directory with the weights file, tokenizer and chat template.
    #[arg(long, default_value = "models/Neutrino-2", env = "NEUTRINO_MODEL_DIR")]
    model_dir: PathBuf,
    /// Maximum context length (tokens).
    #[arg(long, default_value_t = 32768)]
    ctx: usize,
    /// Prefill chunk size (tokens per forward pass) [default: 512, or 64 on integrated GPUs]
    #[arg(long)]
    chunk: Option<usize>,
    /// Precision of the KV cache: f16, or int8 to halve its size.
    #[arg(long, value_enum, default_value_t = Kv::F16)]
    kv: Kv,
    /// Requests to serve at the same time. Each needs its own KV cache of `--ctx` tokens.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=8))]
    parallel: u8,
    /// Do not use the speculative decoding head, even if it is installed.
    #[arg(long)]
    no_draft: bool,
    /// Time every GPU kernel (slows everything down; used by `bench`).
    #[arg(long, hide = true)]
    profile: bool,
    /// GPU adapter index (see `neutrino devices`).
    #[arg(long)]
    adapter: Option<usize>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Download model weights from Hugging Face.
    Download {
        #[arg(long, default_value = download::DEFAULT_REPO)]
        repo: String,
        #[arg(long, default_value = "main")]
        revision: String,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Skip the speculative decoding head.
        #[arg(long)]
        no_draft: bool,
    },
    /// Render the chat template for a JSON file {messages, tools?, reasoning_effort?} (debug).
    Template {
        #[arg(long, default_value = "models/Neutrino-2")]
        model_dir: PathBuf,
        messages: PathBuf,
    },
    /// Compute next-token logits for a raw prompt on the GPU (validation).
    Logits {
        #[command(flatten)]
        m: ModelArgs,
        /// Prompt text (special tokens allowed).
        #[arg(long, default_value = "")]
        prompt: String,
        /// Read the prompt from this file instead.
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// Run the last N tokens one at a time (validation of decoding after a long prefill).
        #[arg(long, default_value_t = 0)]
        tail: usize,
        /// Write logits (f32 LE) here.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Prefill the prompt in chunks of this many tokens (validation of chunking).
        #[arg(long)]
        step: Option<usize>,
        /// Dump each layer application's hidden state into this directory.
        #[arg(long)]
        dump: Option<PathBuf>,
        /// Keep only the first N prompt tokens.
        #[arg(long)]
        truncate: Option<usize>,
        /// Also draft this many tokens with the speculative head; writes `<out>.draft`.
        #[arg(long, default_value_t = 0)]
        draft: usize,
    },
    /// Same as `logits` on the CPU reference implementation (slow).
    Reference {
        #[arg(long, default_value = "models/Neutrino-2")]
        model_dir: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        dump: Option<PathBuf>,
        /// Also draft this many tokens with the speculative head; writes `<out>.draft`.
        #[arg(long, default_value_t = 0)]
        draft: usize,
    },
    /// Compare two logit files, or two directories written by `--dump`.
    Compare { a: PathBuf, b: PathBuf },
    /// Check that evaluating tokens in batches with wrong drafts gives the logits of plain decoding.
    CheckBatches {
        #[command(flatten)]
        m: ModelArgs,
        prompt_file: PathBuf,
        /// Tokens to prefill first.
        #[arg(long, default_value_t = 1024)]
        prefill: usize,
        /// Tokens to compare.
        #[arg(long, default_value_t = 96)]
        n: usize,
    },
    /// Perplexity of a text, to compare settings such as `--kv`.
    Perplexity {
        #[command(flatten)]
        m: ModelArgs,
        file: PathBuf,
        /// Tokens of the text that only serve as context.
        #[arg(long, default_value_t = 1)]
        skip: usize,
        /// Tokens to evaluate.
        #[arg(long, default_value_t = 1000)]
        n: usize,
    },
    /// List GPU adapters.
    Devices,
    /// Serve the OpenAI-compatible API, the web chat UI and the browser dashboard.
    Serve {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Name reported in /v1/models.
        #[arg(long, default_value = "neutrino-2")]
        served_model_name: String,
        /// Require `Authorization: Bearer <key>`.
        #[arg(long, env = "NEUTRINO_API_KEY")]
        api_key: Option<String>,
        /// Show the live terminal performance dashboard.
        #[arg(long)]
        tui: bool,
        /// Do not serve the web chat UI and dashboard.
        #[arg(long)]
        no_ui: bool,
        /// Default reasoning effort when a request sets none (none|minimal|low|medium|high|xhigh).
        #[arg(long)]
        reasoning_effort: Option<String>,
        /// Download the weights first if the model directory is missing or incomplete.
        #[arg(long)]
        download: bool,
    },
    /// Interactive chat in the terminal.
    Chat {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long, default_value = "medium")]
        reasoning_effort: String,
        /// 0 is greedy decoding.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 16384)]
        max_tokens: usize,
        /// Download the weights first if the model directory is missing or incomplete.
        #[arg(long)]
        download: bool,
    },
    /// Measure prefill and decode throughput.
    Bench {
        #[command(flatten)]
        m: ModelArgs,
        /// Prompt lengths to test.
        #[arg(long, value_delimiter = ',', default_value = "128,1024")]
        prompt: Vec<usize>,
        /// Tokens to decode after each prompt.
        #[arg(long = "gen", default_value_t = 64)]
        n_gen: usize,
        /// Also time forward passes of this many tokens after each prompt.
        #[arg(long, value_delimiter = ',')]
        batch: Vec<usize>,
    },
}

fn write_f32(p: &Path, v: &[f32]) -> Result<()> {
    std::fs::write(p, bytemuck::cast_slice(v)).with_context(|| format!("writing {}", p.display()))
}

fn read_f32(p: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
    Ok(bytemuck::cast_slice(&b).to_vec())
}

pub(crate) fn top_k(l: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
    idx.into_iter().take(k).map(|i| (i, l[i])).collect()
}

fn show_top(tp: &text::TextProcessor, l: &[f32]) {
    for (i, v) in top_k(l, 8) {
        println!("  {i:>7} {v:>9.4} {:?}", tp.decode(&[i as u32]));
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(&p, &q)| p as f64 * q as f64).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt().max(1e-30)
}

fn compare(a: &[f32], b: &[f32]) -> String {
    let max = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    format!("max_abs {max:.5} cos {:.7}", cosine(a, b))
}

/// (largest absolute difference, KL divergence of `b` from `a`).
pub(crate) fn logit_stats(a: &[f32], b: &[f32]) -> (f32, f64) {
    let lse = |x: &[f32]| {
        let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
    };
    let (la, lb) = (lse(a), lse(b));
    let kl: f64 = a.iter().zip(b).map(|(&x, &y)| {
        let pa = (x as f64 - la).exp();
        pa * ((x as f64 - la) - (y as f64 - lb))
    }).sum();
    (a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())), kl)
}

fn logit_report(a: &[f32], b: &[f32]) -> String {
    let ta: Vec<usize> = top_k(a, 5).into_iter().map(|x| x.0).collect();
    let tb: Vec<usize> = top_k(b, 5).into_iter().map(|x| x.0).collect();
    let (_, kl) = logit_stats(a, b);
    format!("{} | top5 {} | argmax {} | KL {kl:.2e}", compare(a, b), if ta == tb { "same" } else { "DIFFERENT" }, if ta[0] == tb[0] { "same" } else { "DIFFERENT" })
}

pub struct Loaded {
    pub gpu: gpu::Gpu,
    pub model: model::Model,
    pub tp: Arc<text::TextProcessor>,
}

pub(crate) fn load_model(m: &ModelArgs) -> Result<Loaded> {
    let w = Arc::new(weights::Weights::open(&m.model_dir)?);
    let cfg = w.config.clone();
    let tp = Arc::new(text::TextProcessor::load(&m.model_dir)?);
    let gpu = gpu::Gpu::new(m.adapter, m.profile, m.kv == Kv::Int8)?;
    tracing::info!("GPU: {} ({:?})", gpu.info.name, gpu.info.backend);
    let opts = model::ModelOptions { ctx: m.ctx, chunk: m.chunk.unwrap_or(if gpu.is_discrete() { 512 } else { 64 }), rewind_slack: 2048, seqs: m.parallel as usize };
    let mut model = model::Model::load(&gpu, w, &cfg.text_config, &opts)?;
    if !m.no_draft && draft::path(&m.model_dir).exists() {
        model.load_draft(&gpu, &draft::DraftWeights::open(&m.model_dir)?)?;
        tracing::info!("speculative decoding head loaded");
    }
    Ok(Loaded { gpu, model, tp })
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // the terminal chat only shows problems, so that log lines do not interleave with replies
    let level = if matches!(cli.cmd, Cmd::Chat { .. }) { "warn" } else { "info,wgpu_core=warn,wgpu_hal=warn,naga=warn" };
    let filter = || tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| level.into());
    if matches!(cli.cmd, Cmd::Serve { tui: true, .. }) {
        // logs go to the dashboard's log panel instead of the terminal
        tracing_subscriber::fmt()
            .with_env_filter(filter())
            .with_ansi(false)
            .with_target(false)
            .with_timer(tracing_subscriber::fmt::time::Uptime::default())
            .with_writer(metrics::LogWriter::new)
            .init();
        let dash = tui::Tui::start().context("starting the terminal dashboard")?;
        let res = run(cli);
        dash.stop();
        res
    } else {
        // terminal, plus a copy for the browser dashboard's log panel
        use tracing_subscriber::prelude::*;
        tracing_subscriber::registry()
            .with(filter())
            .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
            .with(tracing_subscriber::fmt::layer().with_ansi(false).with_target(false).with_timer(tracing_subscriber::fmt::time::Uptime::default()).with_writer(metrics::LogWriter::new))
            .init();
        run(cli)
    }
}

fn ensure_model(m: &ModelArgs, download_flag: bool) -> Result<()> {
    let ok = [weights::WEIGHTS_FILE, "tokenizer.json", "chat_template.jinja"].iter().all(|f| m.model_dir.join(f).exists());
    if ok && (download::is_complete(&m.model_dir) || !download_flag) {
        return Ok(());
    }
    if !download_flag {
        anyhow::bail!(
            "no model found in {}.\nRun `neutrino download` or pass --download to fetch {} from Hugging Face",
            m.model_dir.display(),
            download::DEFAULT_REPO
        );
    }
    tokio::runtime::Runtime::new()?.block_on(download::download_model(&m.model_dir, !m.no_draft))
}

fn run(cli: Cli) -> Result<()> {
    match cli.cmd {
        Cmd::Download { repo, revision, model_dir, no_draft } => {
            let dir = model_dir.unwrap_or_else(|| download::default_dir(&repo));
            let rt = tokio::runtime::Runtime::new()?;
            if repo == download::DEFAULT_REPO && revision == "main" {
                rt.block_on(download::download_model(&dir, !no_draft))
            } else {
                rt.block_on(download::download(&repo, &revision, &dir))
            }
        }
        Cmd::Template { model_dir, messages } => {
            let tp = text::TextProcessor::load(&model_dir)?;
            let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(messages)?)?;
            let s = tp.render(&j["messages"], j.get("tools"), j.get("reasoning_effort"), j.get("enable_thinking").and_then(|v| v.as_bool()))?;
            println!("{s}");
            println!("{:?}", tp.encode(&s)?);
            Ok(())
        }
        Cmd::Logits { m, prompt, prompt_file, tail, out, step, dump, truncate, draft } => {
            let mut l = load_model(&m)?;
            let prompt = match prompt_file {
                Some(f) => std::fs::read_to_string(&f).with_context(|| format!("reading {}", f.display()))?,
                None => prompt,
            };
            let mut ids = l.tp.encode(&prompt)?;
            if let Some(n) = truncate {
                ids.truncate(n);
            }
            println!("{} tokens", ids.len());
            if dump.is_some() {
                l.model.dump = Some(Vec::new());
            }
            let step = step.unwrap_or(l.model.tm).min(l.model.tm);
            let t0 = std::time::Instant::now();
            let mut last = None;
            let mut pos = 0;
            while pos < ids.len() {
                let batched = ids.len().saturating_sub(tail);
                let n = if pos < batched { step.min(batched - pos) } else { 1 };
                let want = if pos + n == ids.len() { model::Want::Last } else { model::Want::Nothing };
                last = l.model.run(&mut l.gpu, &[model::Part { seq: 0, pos, tokens: &ids[pos..pos + n] }], want)?;
                pos += n;
            }
            let dt = t0.elapsed().as_secs_f64();
            println!("forward {dt:.2} s ({:.1} tok/s)", ids.len() as f64 / dt);
            let model::Output { logits, taps } = last.context("empty prompt")?;
            show_top(&l.tp, &logits);
            if draft > 0 {
                let mut n = 0;
                let t0 = std::time::Instant::now();
                let steps = l.model.draft(&mut l.gpu, 0, sampler::argmax(&logits), ids.len(), &taps, |_| {
                    n += 1;
                    n < draft
                })?;
                println!("{:.2} ms per draft step", t0.elapsed().as_secs_f64() * 1e3 / draft as f64);
                for d in &steps {
                    println!("draft {:>7} {:?} confidence {:.3}", d.token, l.tp.decode(&[d.token]), d.confidence);
                }
                if let Some(o) = &out {
                    write_f32(&o.with_extension("draft"), &steps.iter().flat_map(|d| d.logits.iter().map(|x| (x / 30.0).tanh() * 30.0)).collect::<Vec<_>>())?;
                }
            }
            if let Some(o) = out {
                write_f32(&o, &logits)?;
            }
            if let (Some(dir), Some(d)) = (dump, &l.model.dump) {
                std::fs::create_dir_all(&dir)?;
                for (i, v) in d.iter().enumerate() {
                    write_f32(&dir.join(format!("app{i:02}.bin")), v)?;
                }
            }
            Ok(())
        }
        Cmd::Reference { model_dir, prompt, out, dump, draft } => {
            let tp = text::TextProcessor::load(&model_dir)?;
            let st = weights::Weights::open(&model_dir)?;
            let ids = tp.encode(&prompt)?;
            println!("{} tokens", ids.len());
            let mut r = reference::Reference::new(&st, &st.config.text_config);
            let t0 = std::time::Instant::now();
            let logits = r.forward(&ids)?;
            println!("reference forward {:.1} s", t0.elapsed().as_secs_f64());
            show_top(&tp, &logits);
            if draft > 0 {
                let dw = draft::DraftWeights::open(&model_dir)?;
                let mut all = Vec::new();
                for d in r.draft(&dw, sampler::argmax(&logits), draft)? {
                    println!("draft {:>7} {:?} confidence {:.3}", d.token, tp.decode(&[d.token]), d.confidence);
                    all.extend(d.logits);
                }
                if let Some(o) = &out {
                    write_f32(&o.with_extension("draft"), &all)?;
                }
            }
            if let Some(o) = out {
                write_f32(&o, &logits)?;
            }
            if let Some(dir) = dump {
                std::fs::create_dir_all(&dir)?;
                for (i, v) in r.dump.iter().enumerate() {
                    write_f32(&dir.join(format!("app{i:02}.bin")), v)?;
                }
            }
            Ok(())
        }
        Cmd::Compare { a, b } => {
            if a.is_dir() {
                let mut i = 0;
                while let (Ok(x), Ok(y)) = (read_f32(&a.join(format!("app{i:02}.bin"))), read_f32(&b.join(format!("app{i:02}.bin")))) {
                    let rows: Vec<String> = x.chunks(2304).zip(y.chunks(2304)).map(|(p, q)| format!("{:.5}", cosine(p, q))).collect();
                    println!("app {i:02} {} | per token: {}", compare(&x, &y), rows.join(" "));
                    i += 1;
                }
                anyhow::ensure!(i > 0, "no app*.bin dumps found in both directories");
            } else {
                let (a, b) = (read_f32(&a)?, read_f32(&b)?);
                // drafts hold one row per token over the head's own vocabulary
                let row = if a.len() % draft::VOCAB == 0 { draft::VOCAB } else { a.len() };
                a.chunks(row).zip(b.chunks(row)).for_each(|(a, b)| println!("{}", logit_report(a, b)));
            }
            Ok(())
        }
        Cmd::Serve { m, host, port, served_model_name, api_key, tui: _, no_ui, reasoning_effort, download } => {
            ensure_model(&m, download)?;
            metrics::metrics().set_info(|i| {
                i.model = served_model_name.clone();
                i.status = "loading".into();
            });
            let l = load_model(&m)?;
            metrics::metrics().set_info(|i| i.gpu = format!("{} ({:?})", l.gpu.info.name, l.gpu.info.backend));
            metrics::spawn_sampler(l.gpu.info.name.clone());
            let engine = engine::spawn(l.gpu, l.model, l.tp);
            server::run(
                engine,
                server::ServerOptions {
                    model_name: served_model_name,
                    host,
                    port,
                    api_key,
                    ui: !no_ui,
                    default_reasoning_effort: reasoning_effort,
                },
            )
        }
        Cmd::Chat { m, reasoning_effort, temperature, max_tokens, download } => {
            ensure_model(&m, download)?;
            let l = load_model(&m)?;
            let tp = l.tp.clone();
            let engine = engine::spawn(l.gpu, l.model, l.tp);
            cli_chat::repl(engine, tp, &reasoning_effort, temperature, max_tokens)
        }
        Cmd::Bench { m, prompt, n_gen, batch } => {
            ensure_model(&m, false)?;
            let mut l = load_model(&m)?;
            cli_chat::bench(&mut l, &prompt, n_gen, &batch)
        }
        Cmd::CheckBatches { m, prompt_file, prefill, n } => {
            let mut l = load_model(&m)?;
            let ids = l.tp.encode(&std::fs::read_to_string(&prompt_file)?)?;
            anyhow::ensure!(ids.len() >= prefill + n, "the file has only {} tokens", ids.len());
            cli_chat::check_batches(&mut l, &ids[..prefill + n], prefill)
        }
        Cmd::Perplexity { m, file, skip, n } => {
            let mut l = load_model(&m)?;
            let mut ids = l.tp.encode(&std::fs::read_to_string(&file)?)?;
            ids.truncate(skip + n + 1);
            anyhow::ensure!(skip > 0 && ids.len() > skip + 1, "the file has only {} tokens", ids.len());
            cli_chat::perplexity(&mut l, &ids, skip)
        }
        Cmd::Devices => {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = wgpu::Backends::all();
            let inst = wgpu::Instance::new(desc);
            for (i, a) in pollster::block_on(inst.enumerate_adapters(wgpu::Backends::all())).iter().enumerate() {
                let info = a.get_info();
                println!("{i}: {} ({:?}, {:?})", info.name, info.backend, info.device_type);
            }
            Ok(())
        }
    }
}
