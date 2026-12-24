//! Generation engine: owns the GPU and the model on a dedicated thread and serves requests one at
//! a time.
//!
//! The state of the previous request is kept: a prompt that extends the previous sequence only
//! prefills the new suffix; one that shares a prefix up to the previous *prompt* rewinds to a
//! snapshot taken right before that prompt's last token.

use crate::metrics::metrics;
use crate::model::{Model, Output, Want};
use crate::sampler::{Sampler, SamplingParams};
use crate::text::{ParseEvent, ResponseParser, TextProcessor, tok};
use anyhow::{Context, bail};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Instant;
use tokio::sync::mpsc::UnboundedSender;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub reasoning_tokens: usize,
}

#[derive(Debug)]
pub enum GenEvent {
    Reasoning(String),
    Content(String),
    ToolCall { name: String, arguments: String },
    /// Running token counts: once after prefill, then after every generated token.
    Progress { prompt_tokens: usize, cached_tokens: usize, completion_tokens: usize },
    Done { finish: FinishReason, usage: Usage },
    Error(String),
}

pub struct GenRequest {
    pub id: u64,
    pub prompt: Vec<u32>,
    /// Close the reasoning section after this many tokens.
    pub thinking_budget: Option<usize>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    /// Raw completion: stream every token as content (no chat structure parsing).
    pub raw: bool,
    /// The request offers tools, so the reply may be a tool call instead of text.
    pub tools: bool,
    pub events: UnboundedSender<GenEvent>,
}

#[derive(Clone)]
pub struct EngineHandle {
    tx: mpsc::Sender<GenRequest>,
    pub tp: Arc<TextProcessor>,
    pub max_ctx: usize,
}

impl EngineHandle {
    pub fn submit(&self, req: GenRequest) -> anyhow::Result<()> {
        self.tx.send(req).map_err(|_| anyhow::anyhow!("engine thread has stopped"))
    }
}

pub fn spawn(gpu: crate::gpu::Gpu, model: Model, tp: Arc<TextProcessor>) -> EngineHandle {
    let (tx, rx) = mpsc::channel::<GenRequest>();
    let max_ctx = model.ctx;
    let tpc = tp.clone();
    std::thread::Builder::new()
        .name("neutrino-engine".into())
        .spawn(move || {
            let mut engine = Engine { gpu, model, tp: tpc, history: Vec::new(), batch: Batch::default(), drafted: 0, accepted: 0 };
            while let Ok(req) = rx.recv() {
                let events = req.events.clone();
                let id = req.id;
                metrics().started(id);
                let res = engine.run(req);
                if let Err(e) = &res {
                    metrics().failed(id, format!("{e:#}"));
                }
                metrics().close(id);
                if let Err(e) = res {
                    tracing::error!("generation failed: {e:#}");
                    engine.model.reset(&engine.gpu);
                    engine.history.clear();
                    let _ = events.send(GenEvent::Error(format!("{e:#}")));
                }
            }
        })
        .expect("spawning engine thread");
    EngineHandle { tx, tp, max_ctx }
}

struct Engine {
    gpu: crate::gpu::Gpu,
    model: Model,
    tp: Arc<TextProcessor>,
    /// Tokens the model state holds.
    history: Vec<u32>,
    /// The last forward pass, whose later rows may be the drafted continuation.
    batch: Batch,
    /// Drafted tokens of the current request, and how many of them were used.
    drafted: usize,
    accepted: usize,
}

/// Results of a forward pass over a token and the drafted tokens after it.
#[derive(Default)]
struct Batch {
    tokens: Vec<u32>,
    logits: Vec<f32>,
    taps: Vec<f32>,
    /// The last row that is part of the history.
    row: usize,
}

impl Batch {
    fn new(tokens: Vec<u32>, out: Output) -> Self {
        Self { tokens, logits: out.logits, taps: out.taps, row: 0 }
    }
    fn part<'a>(&self, v: &'a [f32]) -> &'a [f32] {
        let n = v.len() / self.tokens.len();
        &v[self.row * n..(self.row + 1) * n]
    }
}

/// Most tokens drafted per forward pass.
const MAX_DRAFT: usize = 5;
/// Stop drafting once the estimated probability that all drafted tokens are right falls below
/// this: a step and another row cost about 4 ms, a third of a plain decoding step.
const MIN_CONFIDENCE: f32 = 0.4;

/// Appended to the reasoning when its token budget runs out.
const WRAP_UP: &str = "\n\nI have thought about this enough; now I will write the final answer.";

/// Tokens the model must never emit (unused / placeholder specials).
fn suppressed() -> Vec<u32> {
    let mut v = vec![199998, tok::IMAGE_PLACEHOLDER, tok::BEGIN_OF_TEXT, tok::CONTENT_IMAGE, 200007, 200009, 200023];
    v.extend(200011..=200021);
    v.extend(200025..=200027);
    v.extend(200029..=200048);
    v.extend(200050..=200056);
    v
}

impl Engine {
    /// Bring the model state to `keys[..n]` for the largest reusable `n < keys.len()`; returns `n`.
    fn reuse_prefix(&mut self, keys: &[u32]) -> usize {
        let h = self.history.len();
        if h > 0 && h < keys.len() && keys[..h] == self.history[..] {
            return h;
        }
        if let Some(sp) = self.model.snap_pos {
            if sp > 0 && sp < keys.len() && sp <= h && keys[..sp] == self.history[..sp] {
                if let Some(sp) = self.model.restore(&self.gpu, h) {
                    self.history.truncate(sp);
                    return sp;
                }
            }
        }
        self.model.reset(&self.gpu);
        self.history.clear();
        0
    }

    fn run(&mut self, req: GenRequest) -> anyhow::Result<()> {
        let prompt = &req.prompt;
        if prompt.is_empty() {
            bail!("empty prompt");
        }
        if prompt.len() >= self.model.ctx {
            bail!("prompt has {} tokens, which exceeds the context window of {}", prompt.len(), self.model.ctx);
        }
        let t0 = Instant::now();

        let cached = self.reuse_prefix(prompt);

        // ---- prefill the uncached suffix in chunks; snapshot one row before the end
        let tm = self.model.tm;
        let end = prompt.len() - 1;
        let mut pos = cached;
        while pos < end {
            let n = tm.min(end - pos);
            self.model.forward(&mut self.gpu, &prompt[pos..pos + n], pos, false)?;
            self.history.extend_from_slice(&prompt[pos..pos + n]);
            pos += n;
            metrics().progress(req.id, pos - cached, prompt.len() - cached);
        }
        self.model.snapshot(&self.gpu, pos);
        let out = self.model.run(&mut self.gpu, &prompt[end..], end, Want::Last)?.context("no logits")?;
        let logits = out.logits.clone();
        self.batch = Batch::new(vec![prompt[end]], out);
        self.history.push(prompt[end]);
        let prefill_s = t0.elapsed().as_secs_f64();
        metrics().prefilled(req.id, cached, prompt.len() - cached);
        tracing::info!(
            "prefill {} tokens ({} cached) in {:.2} s ({:.0} tok/s)",
            prompt.len() - cached,
            cached,
            prefill_s,
            (prompt.len() - cached) as f64 / prefill_s.max(1e-9)
        );
        self.generate(&req, logits, cached, prefill_s)
    }

    /// Append `id` to the sequence and return the logits after it. Runs the model only if `id` is
    /// not the token that was drafted for this position; then drafts up to `max_draft` more tokens
    /// and evaluates them in the same pass.
    fn advance(&mut self, id: u32, max_draft: usize, logits: &mut Vec<f32>) -> anyhow::Result<()> {
        let b = &mut self.batch;
        if b.tokens.get(b.row + 1) == Some(&id) {
            b.row += 1;
            self.accepted += 1;
        } else {
            let pos = self.history.len();
            let mut tokens = vec![id];
            let max = max_draft.min(MAX_DRAFT).min(self.model.ctx - pos - 1);
            if self.model.draft.is_some() && max > 0 {
                let mut sure = 1.0;
                let mut n = 0;
                let steps = self.model.draft(&mut self.gpu, id, pos, b.part(&b.taps), |s| {
                    sure *= s.confidence;
                    n += (sure >= MIN_CONFIDENCE) as usize;
                    sure >= MIN_CONFIDENCE && n < max
                })?;
                tokens.extend(steps[..n].iter().map(|s| s.token));
                self.drafted += n;
            }
            let out = self.model.run(&mut self.gpu, &tokens, pos, Want::All)?.context("no logits")?;
            self.batch = Batch::new(tokens, out);
        }
        self.history.push(id);
        logits.clear();
        logits.extend_from_slice(self.batch.part(&self.batch.logits));
        Ok(())
    }

    fn generate(&mut self, req: &GenRequest, mut logits: Vec<f32>, cached: usize, prefill_s: f64) -> anyhow::Result<()> {
        let mut sampler = Sampler::new(req.sampling.clone());
        (self.drafted, self.accepted) = (0, 0);
        for &t in &req.prompt {
            sampler.observe(t);
        }
        let suppress = suppressed();
        let mut usage = Usage { prompt_tokens: req.prompt.len(), cached_tokens: cached, ..Default::default() };
        let mut parser = ResponseParser::new();
        let mut content = String::new();
        let mut emitted = 0usize;
        let max_stop = req.stop.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut had_tool = false;
        let t1 = Instant::now();
        let mut n = 0usize;
        let mut finish = FinishReason::Length;
        let mut raw_text_ids: Vec<u32> = Vec::new();
        let mut raw_emitted = 0usize;
        let progress = |n: usize| GenEvent::Progress { prompt_tokens: req.prompt.len(), cached_tokens: cached, completion_tokens: n };
        if req.events.send(progress(0)).is_err() {
            metrics().cancelled(req.id);
            return Ok(());
        }
        // tokens to emit instead of sampling: closes the reasoning once its budget is spent
        let mut forced: VecDeque<u32> = VecDeque::new();
        let mut budget = req.thinking_budget.filter(|_| !req.raw);
        loop {
            for &s in &suppress {
                if let Some(l) = logits.get_mut(s as usize) {
                    *l = f32::NEG_INFINITY;
                }
            }
            if budget.is_some_and(|b| n >= b) && parser.in_reasoning() {
                budget = None;
                tracing::info!("thinking budget of {} tokens reached", n);
                forced.extend(self.tp.encode(WRAP_UP)?);
                forced.extend([tok::END_MESSAGE, tok::MESSAGE_MODEL]);
                if !req.tools {
                    forced.push_back(tok::CONTENT_TEXT);
                }
            }
            let id = forced.pop_front().unwrap_or_else(|| sampler.sample(&mut logits));
            sampler.observe(id);
            n += 1;
            usage.completion_tokens = n;
            metrics().token(req.id);
            let _ = req.events.send(progress(n));

            let mut stop_now = false;
            if self.tp.eos.contains(&id) {
                finish = if had_tool { FinishReason::ToolCalls } else { FinishReason::Stop };
                stop_now = true;
            } else if !req.raw && matches!(id, tok::MESSAGE_USER | tok::MESSAGE_SYSTEM | tok::MESSAGE_TOOL | tok::ENDOFTEXT) {
                // the model started another participant's turn: the reply is over
                finish = if had_tool { FinishReason::ToolCalls } else { FinishReason::Stop };
                stop_now = true;
            }
            let mut events = Vec::new();
            if req.raw {
                if !stop_now {
                    raw_text_ids.push(id);
                    let s = self.tp.decode(&raw_text_ids);
                    let safe = s.trim_end_matches('\u{FFFD}').len();
                    if safe > raw_emitted {
                        events.push(ParseEvent::Content(s[raw_emitted..safe].to_string()));
                        raw_emitted = safe;
                    }
                }
            } else if stop_now {
                events = parser.finish(&self.tp);
            } else {
                events = parser.push(&self.tp, id);
            }
            for ev in events {
                let msg = match ev {
                    ParseEvent::Reasoning(s) => {
                        usage.reasoning_tokens = n;
                        GenEvent::Reasoning(s)
                    }
                    ParseEvent::ToolCall(name, arguments) => {
                        had_tool = true;
                        GenEvent::ToolCall { name, arguments }
                    }
                    ParseEvent::Content(s) => {
                        content.push_str(&s);
                        // stop strings: cut at the first match, hold back a possible partial match
                        let mut hit = None;
                        if max_stop > 0 {
                            for st in &req.stop {
                                if let Some(i) = content.find(st.as_str()) {
                                    hit = Some(hit.map_or(i, |x: usize| x.min(i)));
                                }
                            }
                        }
                        let upto = match hit {
                            Some(at) => at,
                            None if max_stop > 0 => {
                                let mut keep = content.len();
                                for k in (1..max_stop).rev() {
                                    let start = content.len().saturating_sub(k);
                                    if content.is_char_boundary(start) && req.stop.iter().any(|s| s.starts_with(&content[start..])) {
                                        keep = start;
                                        break;
                                    }
                                }
                                keep.max(emitted)
                            }
                            None => content.len(),
                        };
                        if hit.is_some() {
                            stop_now = true;
                            finish = FinishReason::Stop;
                        }
                        if upto > emitted {
                            let piece = content[emitted..upto].to_string();
                            emitted = upto;
                            GenEvent::Content(piece)
                        } else {
                            continue;
                        }
                    }
                };
                if req.events.send(msg).is_err() {
                    tracing::info!("client went away; stopping generation");
                    metrics().cancelled(req.id);
                    return Ok(());
                }
            }
            if stop_now {
                break;
            }
            if n >= req.max_tokens || self.history.len() + 1 >= self.model.ctx {
                finish = FinishReason::Length;
                for ev in parser.finish(&self.tp) {
                    let m = match ev {
                        ParseEvent::Reasoning(s) => GenEvent::Reasoning(s),
                        ParseEvent::Content(s) => GenEvent::Content(s),
                        ParseEvent::ToolCall(name, arguments) => GenEvent::ToolCall { name, arguments },
                    };
                    let _ = req.events.send(m);
                }
                break;
            }
            self.advance(id, req.max_tokens - n - 1, &mut logits)?;
        }
        if finish != FinishReason::Stop || emitted < content.len() {
            // flush held-back text when no stop string matched
            if emitted < content.len() && !req.stop.iter().any(|s| content[emitted..].contains(s.as_str())) {
                let _ = req.events.send(GenEvent::Content(content[emitted..].to_string()));
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        tracing::info!(
            "prompt {} tok ({} cached) in {:.2} s | generated {} tok in {:.2} s ({:.1} tok/s, {} of {} drafts used) | {}",
            usage.prompt_tokens,
            usage.cached_tokens,
            prefill_s,
            usage.completion_tokens,
            decode_s,
            usage.completion_tokens as f64 / decode_s.max(1e-9),
            self.accepted,
            self.drafted,
            finish.as_str()
        );
        metrics().finished(req.id, finish.as_str(), &usage);
        let _ = req.events.send(GenEvent::Done { finish, usage });
        Ok(())
    }
}

/// Reasoning tokens allowed before the engine closes the section, by effort, always leaving part
/// of `max_tokens` for the answer.
pub fn default_thinking_budget(effort: Option<&serde_json::Value>, max_tokens: usize) -> Option<usize> {
    let by_effort = match effort {
        Some(serde_json::Value::String(s)) => match s.trim().to_lowercase().as_str() {
            "none" => 0,
            "minimal" | "low" => 2048,
            "medium" => 4096,
            "high" => 12288,
            _ => usize::MAX,
        },
        Some(v) => match v.as_f64().unwrap_or(0.45) {
            x if x <= 0.0 => 0,
            x if x <= 0.25 => 2048,
            x if x <= 0.6 => 4096,
            x if x < 0.9 => 12288,
            _ => usize::MAX,
        },
        None => 4096,
    };
    Some(by_effort.min((max_tokens / 2).max(max_tokens.saturating_sub(2048))))
}
