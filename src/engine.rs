//! Generation engine: owns the GPU and the model on a dedicated thread and serves up to
//! `Model::seqs` requests at a time.
//!
//! Every pass of the model evaluates the next token of each request, plus drafted ones. A request's
//! rows are computed exactly as if it were alone, so its reply does not depend on the others.
//! Prompts are processed one at a time, in chunks between those passes.
//!
//! The state of finished requests is kept: a prompt that extends a previous sequence only prefills
//! the new suffix; one that shares a prefix up to a previous *prompt* starts from a snapshot taken
//! right before that prompt's last token.

use crate::metrics::metrics;
use crate::gpu::SHORT;
use crate::model::{Model, Part, Want};
use crate::sampler::{Sampler, SamplingParams};
use crate::text::{ParseEvent, ResponseParser, TextProcessor, tok};
use anyhow::Context;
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

/// Log probability of a generated token under the model's own distribution (before temperature,
/// penalties, bias and grammar), with the most likely alternatives.
#[derive(Debug, Clone)]
pub struct TokenLogprob {
    pub id: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
    /// Where the token starts in the reply's text (bytes).
    pub offset: usize,
}

impl TokenLogprob {
    pub fn new(logits: &[f32], id: u32, top: usize, offset: usize) -> Self {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let norm = max as f64 + logits.iter().map(|&l| ((l - max) as f64).exp()).sum::<f64>().ln();
        let lp = |i: u32| (logits[i as usize] as f64 - norm) as f32;
        let mut best: Vec<u32> = Vec::new();
        if top > 0 {
            best = (0..logits.len() as u32).collect();
            let order = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
            best.select_nth_unstable_by(top - 1, order);
            best.truncate(top);
            best.sort_unstable_by(order);
        }
        Self { id, logprob: lp(id), top: best.into_iter().map(|i| (i, lp(i))).collect(), offset }
    }
}

#[derive(Debug)]
pub enum GenEvent {
    Reasoning(String),
    /// Text of the reply, and its tokens if log probabilities were requested.
    Content(String, Vec<TokenLogprob>),
    ToolCall { name: String, arguments: String },
    /// Running token counts: once after prefill, then after every generated token.
    Progress { prompt_tokens: usize, cached_tokens: usize, completion_tokens: usize },
    Done { finish: FinishReason, usage: Usage },
    Error(String),
}

pub struct GenRequest {
    pub id: u64,
    /// Number of the choice this generates; sent with every event.
    pub index: usize,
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
    /// Report log probabilities of the reply's tokens, with this many alternatives.
    pub logprobs: Option<usize>,
    /// Restricts the reply's text (not the reasoning before it).
    pub grammar: Option<llguidance::Matcher>,
    pub events: UnboundedSender<(usize, GenEvent)>,
}

impl GenRequest {
    /// False if the client has gone away.
    fn send(&self, ev: GenEvent) -> bool {
        self.events.send((self.index, ev)).is_ok()
    }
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
            let mut engine = Engine::new(gpu, model, tpc);
            loop {
                // prompts are processed one at a time, which also lets equal ones share the work
                while !engine.prefilling() && engine.has_room() {
                    let next = if engine.idle() { rx.recv().ok() } else { rx.try_recv().ok() };
                    match next {
                        Some(req) => engine.admit(req),
                        None if engine.idle() => return,
                        None => break,
                    }
                }
                engine.step();
            }
        })
        .expect("spawning engine thread");
    EngineHandle { tx, tp, max_ctx }
}

/// A model sequence: the tokens its state holds, and the request that uses it.
#[derive(Default)]
struct Slot {
    history: Vec<u32>,
    job: Option<Job>,
    /// When it was last given to a request, to replace the oldest state first.
    used: u64,
}

struct Engine {
    gpu: crate::gpu::Gpu,
    model: Model,
    tp: Arc<TextProcessor>,
    slots: Vec<Slot>,
    clock: u64,
}

/// The rows a request had in the last forward pass: a token and the drafted ones after it.
#[derive(Default)]
struct Batch {
    tokens: Vec<u32>,
    logits: Vec<f32>,
    taps: Vec<f32>,
    /// The last row that is part of the history.
    row: usize,
}

impl Batch {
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
/// The same for integrated GPUs, where another row costs three quarters of a decoding step.
const MIN_CONFIDENCE_SLOW: f32 = 0.8;
/// Prefill chunk while other requests are generating, which wait for it.
const SHARED_CHUNK: usize = 128;
/// Copy another sequence's state only if it saves processing this many tokens.
const MIN_COPY: usize = 64;

/// The confidence needed to draft for `n` requests at once. A pass over more rows takes less time
/// per row, so that a drafted token has to be likelier to be worth its row.
fn min_confidence(discrete: bool, n: usize) -> f32 {
    if discrete { (MIN_CONFIDENCE * 4.0 * n as f32 / (3 + n) as f32).min(0.95) } else { MIN_CONFIDENCE_SLOW }
}

/// Appended to the reasoning when its token budget runs out.
const WRAP_UP: &str = "\n\nI have thought about this enough; now I will write the final answer.";

/// Tokens the model must never emit (unused / placeholder specials).
fn suppressed() -> &'static [u32] {
    static IDS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    IDS.get_or_init(|| {
        let mut v = vec![199998, tok::IMAGE_PLACEHOLDER, tok::BEGIN_OF_TEXT, tok::CONTENT_IMAGE, 200007, 200009, 200023];
        v.extend(200011..=200021);
        v.extend(200025..=200027);
        v.extend(200029..=200048);
        v.extend(200050..=200056);
        v
    })
}

/// What to do with a request after one of its tokens has been chosen.
enum Next {
    /// Evaluate this token.
    Go(u32),
    Done,
}

/// A request being served.
struct Job {
    req: GenRequest,
    grammar: Option<llguidance::Matcher>,
    sampler: Sampler,
    parser: ResponseParser,
    /// Prompt tokens evaluated so far, including `cached` ones; the reply starts when all are.
    pos: usize,
    cached: usize,
    /// Logits for the next token.
    logits: Vec<f32>,
    batch: Batch,
    /// Drafted tokens, and how many of them were used.
    drafted: usize,
    accepted: usize,
    /// Start of the prompt processing, then of the generation.
    started: Instant,
    prefill_s: f64,
    /// Generated tokens.
    n: usize,
    usage: Usage,
    finish: FinishReason,
    had_tool: bool,
    /// Text of the reply, and how much of it has been sent.
    content: String,
    emitted: usize,
    raw_ids: Vec<u32>,
    raw_emitted: usize,
    /// Tokens to emit instead of sampling: closes the reasoning once its budget is spent.
    forced: VecDeque<u32>,
    budget: Option<usize>,
    /// The next token belongs to the reply's text.
    in_text: bool,
    grammar_done: bool,
    /// Tokens whose text has not been sent yet.
    lps: Vec<TokenLogprob>,
}

impl Job {
    fn new(mut req: GenRequest, cached: usize) -> Self {
        let mut sampler = Sampler::new(req.sampling.clone());
        for &t in &req.prompt {
            sampler.observe(t);
        }
        Self {
            grammar: req.grammar.take(),
            sampler,
            parser: ResponseParser::new(),
            pos: cached,
            cached,
            logits: Vec::new(),
            batch: Batch::default(),
            drafted: 0,
            accepted: 0,
            started: Instant::now(),
            prefill_s: 0.0,
            n: 0,
            usage: Usage { prompt_tokens: req.prompt.len(), cached_tokens: cached, ..Default::default() },
            finish: FinishReason::Length,
            had_tool: false,
            content: String::new(),
            emitted: 0,
            raw_ids: Vec::new(),
            raw_emitted: 0,
            forced: VecDeque::new(),
            budget: req.thinking_budget.filter(|_| !req.raw),
            // without reasoning the prompt already opens the text section
            in_text: req.raw || req.prompt.last() == Some(&tok::CONTENT_TEXT),
            grammar_done: false,
            lps: Vec::new(),
            req,
        }
    }

    fn prefilling(&self) -> bool {
        self.pos < self.req.prompt.len()
    }

    /// Report the token counts; false if the client has gone away.
    fn progress(&self) -> bool {
        self.req.send(GenEvent::Progress { prompt_tokens: self.usage.prompt_tokens, cached_tokens: self.cached, completion_tokens: self.n })
    }

    /// Choose the next token from `logits`.
    fn choose(&mut self, tp: &TextProcessor) -> anyhow::Result<u32> {
        let logits = &mut self.logits;
        for &s in suppressed() {
            if let Some(l) = logits.get_mut(s as usize) {
                *l = f32::NEG_INFINITY;
            }
        }
        if self.budget.is_some_and(|b| self.n >= b) && self.parser.in_reasoning() {
            self.budget = None;
            tracing::info!("thinking budget of {} tokens reached", self.n);
            self.forced.extend(tp.encode(WRAP_UP)?);
            self.forced.extend([tok::END_MESSAGE, tok::MESSAGE_MODEL]);
            if !self.req.tools {
                self.forced.push_back(tok::CONTENT_TEXT);
            }
        }
        let original = self.req.logprobs.filter(|_| self.in_text).map(|top| (top, logits.clone()));
        if let Some(g) = &mut self.grammar {
            let mut forbid = |i: usize| logits[i] = f32::NEG_INFINITY;
            if self.in_text {
                g.compute_mask_or_eos()?.iter_unset_entries(&mut forbid);
            } else if self.grammar_done {
                self.forced.push_back(tok::END_SAMPLING);
            } else if self.parser.is_idle() {
                // text without a header would escape the grammar, and so would no text at all
                (0..tok::FIRST_SPECIAL as usize).for_each(&mut forbid);
                if !self.had_tool {
                    forbid(tok::END_SAMPLING as usize);
                }
            }
        }
        let id = self.forced.pop_front().unwrap_or_else(|| self.sampler.sample(logits));
        self.sampler.observe(id);
        if let Some(g) = self.grammar.as_mut().filter(|g| self.in_text && !g.is_stopped()) {
            g.consume_token(id)?;
        }
        if let (Some((top, l)), true) = (&original, id < tok::FIRST_SPECIAL) {
            self.lps.push(TokenLogprob::new(l, id, *top, self.content.len()));
        }
        Ok(id)
    }

    /// Append `s` to the reply's text and return the part that can be sent: up to the first stop
    /// string, whose beginnings are held back.
    fn add_text(&mut self, s: &str, stop_now: &mut bool) -> Option<GenEvent> {
        self.content.push_str(s);
        let (content, stop) = (&self.content, &self.req.stop);
        let upto = if let Some(at) = stop.iter().filter_map(|st| content.find(st.as_str())).min() {
            *stop_now = true;
            self.finish = FinishReason::Stop;
            at
        } else {
            let longest = stop.iter().map(|s| s.len()).max().unwrap_or(0);
            let partial = |start: &usize| content.is_char_boundary(*start) && stop.iter().any(|s| s.starts_with(&content[*start..]));
            (1..longest).rev().map(|k| content.len().saturating_sub(k)).find(partial).unwrap_or(content.len()).max(self.emitted)
        };
        self.send_text(upto)
    }

    fn send_text(&mut self, upto: usize) -> Option<GenEvent> {
        if upto <= self.emitted {
            return None;
        }
        let piece = self.content[self.emitted..upto].to_string();
        self.emitted = upto;
        let sent = self.lps.iter().take_while(|l| l.offset < upto).count();
        Some(GenEvent::Content(piece, self.lps.drain(..sent).collect()))
    }

    /// Choose the next token and send what it completes. `room`: the context has space for more.
    fn step(&mut self, tp: &TextProcessor, room: bool) -> anyhow::Result<Next> {
        let id = self.choose(tp)?;
        self.n += 1;
        self.usage.completion_tokens = self.n;
        metrics().token(self.req.id);
        self.progress();

        // the end of the reply, or the model starting another participant's turn
        let turn = matches!(id, tok::MESSAGE_USER | tok::MESSAGE_SYSTEM | tok::MESSAGE_TOOL | tok::ENDOFTEXT);
        let mut stop_now = tp.eos.contains(&id) || (turn && !self.req.raw);
        if stop_now {
            self.finish = if self.had_tool { FinishReason::ToolCalls } else { FinishReason::Stop };
        }
        let mut events = Vec::new();
        if self.req.raw {
            if !stop_now {
                self.raw_ids.push(id);
                let s = tp.decode(&self.raw_ids);
                let safe = s.trim_end_matches('\u{FFFD}').len();
                if safe > self.raw_emitted {
                    events.push(ParseEvent::Content(s[self.raw_emitted..safe].to_string()));
                    self.raw_emitted = safe;
                }
            }
        } else if stop_now {
            events = self.parser.finish(tp);
        } else {
            events = self.parser.push(tp, id);
            self.grammar_done |= self.in_text && !self.parser.in_text();
            self.in_text = self.parser.in_text();
        }
        let full = !stop_now && (self.n >= self.req.max_tokens || !room);
        if full {
            events.extend(self.parser.finish(tp));
        }
        for ev in events {
            let msg = match ev {
                ParseEvent::Reasoning(s) => {
                    self.usage.reasoning_tokens = self.n;
                    Some(GenEvent::Reasoning(s))
                }
                ParseEvent::ToolCall(name, arguments) => {
                    self.had_tool = true;
                    Some(GenEvent::ToolCall { name, arguments })
                }
                ParseEvent::Content(s) => self.add_text(&s, &mut stop_now),
            };
            if msg.is_some_and(|m| !self.req.send(m)) {
                tracing::info!("client went away; stopping generation");
                metrics().cancelled(self.req.id);
                return Ok(Next::Done);
            }
        }
        if !stop_now && !full {
            return Ok(Next::Go(id));
        }
        // text held back as the possible beginning of a stop string that did not come
        if !self.req.stop.iter().any(|s| self.content.contains(s.as_str())) {
            if let Some(m) = self.send_text(self.content.len()) {
                self.req.send(m);
            }
        }
        let decode_s = self.started.elapsed().as_secs_f64();
        let u = &self.usage;
        tracing::info!(
            "prompt {} tok ({} cached) in {:.2} s | generated {} tok in {:.2} s ({:.1} tok/s, {} of {} drafts used) | {}",
            u.prompt_tokens,
            u.cached_tokens,
            self.prefill_s,
            u.completion_tokens,
            decode_s,
            u.completion_tokens as f64 / decode_s.max(1e-9),
            self.accepted,
            self.drafted,
            self.finish.as_str()
        );
        metrics().finished(self.req.id, self.finish.as_str(), u);
        self.req.send(GenEvent::Done { finish: self.finish, usage: self.usage.clone() });
        Ok(Next::Done)
    }

    fn fail(&self, e: &anyhow::Error) {
        tracing::error!("generation failed: {e:#}");
        metrics().failed(self.req.id, format!("{e:#}"));
        self.req.send(GenEvent::Error(format!("{e:#}")));
    }
}

impl Engine {
    fn new(gpu: crate::gpu::Gpu, model: Model, tp: Arc<TextProcessor>) -> Self {
        let slots = (0..model.seqs).map(|_| Slot::default()).collect();
        Self { gpu, model, tp, slots, clock: 0 }
    }

    fn idle(&self) -> bool {
        self.slots.iter().all(|s| s.job.is_none())
    }

    fn has_room(&self) -> bool {
        self.slots.iter().any(|s| s.job.is_none())
    }

    fn prefilling(&self) -> bool {
        self.slots.iter().any(|s| s.job.as_ref().is_some_and(Job::prefilling))
    }

    /// Give a new request a free slot.
    fn admit(&mut self, req: GenRequest) {
        metrics().started(req.id);
        if req.events.is_closed() {
            metrics().cancelled(req.id);
            return metrics().close(req.id);
        }
        let (seq, cached) = self.place(&req.prompt);
        let job = Job::new(req, cached);
        if job.req.prompt.is_empty() || job.req.prompt.len() >= self.model.ctx {
            job.fail(&anyhow::anyhow!("the prompt has {} tokens; it needs at least one and fewer than {}", job.req.prompt.len(), self.model.ctx));
            return metrics().close(job.req.id);
        }
        self.slots[seq].job = Some(job);
    }

    /// Bring a free slot to `prompt[..n]` for the largest reusable `n < prompt.len()`; returns the
    /// slot and `n`.
    fn place(&mut self, prompt: &[u32]) -> (usize, usize) {
        self.clock += 1;
        let starts = |h: &[u32], n: usize| n > 0 && n < prompt.len() && n <= h.len() && h[..n] == prompt[..n];
        // tokens saved by going back to the snapshot of a slot
        let saved = |i: usize| {
            let h = &self.slots[i].history;
            self.model.snapshot_at(i, h.len()).filter(|&n| starts(h, n)).unwrap_or(0)
        };
        let free: Vec<usize> = (0..self.slots.len()).filter(|&i| self.slots[i].job.is_none()).collect();
        let whole = |i: usize| if starts(&self.slots[i].history, self.slots[i].history.len()) { self.slots[i].history.len() } else { 0 };
        let own = |i: usize| whole(i).max(saved(i));
        // the most reuse, else the oldest state
        let best = *free.iter().max_by_key(|&&i| (own(i), u64::MAX - self.slots[i].used)).expect("a free slot");
        let other = (0..self.slots.len()).filter(|&i| i != best).max_by_key(|&i| saved(i));
        let (seq, n) = match other {
            Some(o) if saved(o) > own(best) + MIN_COPY => {
                // `best` may hold a useful state of its own; replace the oldest one instead
                let to = *free.iter().filter(|&&i| i != o).min_by_key(|&&i| self.slots[i].used).unwrap_or(&best);
                let n = saved(o);
                self.model.restore(&self.gpu, o, to);
                self.slots[to].history = prompt[..n].to_vec();
                (to, n)
            }
            _ if whole(best) > 0 && whole(best) >= saved(best) => (best, whole(best)),
            _ if saved(best) > 0 => {
                let n = saved(best);
                self.model.restore(&self.gpu, best, best);
                (best, n)
            }
            _ => {
                self.model.reset(&self.gpu, best);
                (best, 0)
            }
        };
        self.slots[seq].history.truncate(n);
        self.slots[seq].used = self.clock;
        (seq, n)
    }

    /// Advance every request: process a chunk of a prompt, then generate tokens.
    fn step(&mut self) {
        if let Some(i) = (0..self.slots.len()).find(|&i| self.slots[i].job.as_ref().is_some_and(Job::prefilling)) {
            if let Err(e) = self.prefill(i) {
                self.end(i, Some(&e));
            }
        }
        if let Err(e) = self.generate() {
            for i in 0..self.slots.len() {
                self.end(i, Some(&e));
            }
        }
    }

    /// Release a slot, after a failure with its state cleared.
    fn end(&mut self, i: usize, error: Option<&anyhow::Error>) {
        let Some(job) = self.slots[i].job.take() else { return };
        if let Some(e) = error {
            job.fail(e);
            self.model.reset(&self.gpu, i);
            self.slots[i].history.clear();
        }
        metrics().close(job.req.id);
    }

    /// Process the next chunk of a prompt; a snapshot is taken one token before its end.
    fn prefill(&mut self, i: usize) -> anyhow::Result<()> {
        let alone = self.slots.iter().filter(|s| s.job.is_some()).count() == 1;
        let slot = &mut self.slots[i];
        let job = slot.job.as_mut().context("no request")?;
        let len = job.req.prompt.len();
        let left = len - 1 - job.pos;
        if left > 0 {
            let n = left.min(if alone { self.model.tm } else { self.model.tm.min(SHARED_CHUNK) });
            let tokens = &job.req.prompt[job.pos..job.pos + n];
            self.model.run(&mut self.gpu, &[Part { seq: i, pos: job.pos, tokens }], Want::Nothing)?;
            slot.history.extend_from_slice(tokens);
            job.pos += n;
            metrics().progress(job.req.id, job.pos - job.cached, len - job.cached);
            if n < left {
                return Ok(());
            }
        }
        self.model.snapshot(&self.gpu, i, job.pos);
        let tokens = vec![job.req.prompt[len - 1]];
        let out = self.model.run(&mut self.gpu, &[Part { seq: i, pos: len - 1, tokens: &tokens }], Want::Last)?.context("no logits")?;
        slot.history.extend(&tokens);
        job.pos = len;
        job.logits = out.logits.clone();
        job.batch = Batch { tokens, logits: out.logits, taps: out.taps, row: 0 };
        job.prefill_s = job.started.elapsed().as_secs_f64();
        job.started = Instant::now();
        metrics().prefilled(job.req.id, job.cached, len - job.cached);
        tracing::info!("prefill {} tokens ({} cached) in {:.2} s ({:.0} tok/s)", len - job.cached, job.cached, job.prefill_s, (len - job.cached) as f64 / job.prefill_s.max(1e-9));
        if !job.progress() {
            metrics().cancelled(job.req.id);
            self.end(i, None);
        }
        Ok(())
    }

    /// Choose tokens for all requests until each needs the model, then run it once for all of them,
    /// with drafted tokens in the rows that remain.
    fn generate(&mut self) -> anyhow::Result<()> {
        // (slot, token to evaluate, most tokens to draft after it)
        let mut next: Vec<(usize, u32, usize)> = Vec::new();
        for i in 0..self.slots.len() {
            loop {
                let slot = &mut self.slots[i];
                let Some(job) = slot.job.as_mut().filter(|j| !j.prefilling()) else { break };
                let room = slot.history.len() + 1 < self.model.ctx;
                let id = match job.step(&self.tp, room) {
                    Ok(Next::Go(id)) => id,
                    Ok(Next::Done) => {
                        self.end(i, None);
                        break;
                    }
                    Err(e) => {
                        self.end(i, Some(&e));
                        break;
                    }
                };
                let b = &mut job.batch;
                if b.tokens.get(b.row + 1) != Some(&id) {
                    next.push((i, id, (job.req.max_tokens - job.n - 1).min(self.model.ctx - slot.history.len() - 1)));
                    break;
                }
                // the token was drafted: its row has been evaluated already
                b.row += 1;
                job.accepted += 1;
                slot.history.push(id);
                job.logits.clear();
                job.logits.extend_from_slice(b.part(&b.logits));
            }
        }
        if next.is_empty() {
            return Ok(());
        }
        let share = (SHORT as usize - next.len()) / next.len();
        let least = min_confidence(self.gpu.is_discrete(), next.len());
        let mut rows: Vec<(usize, Vec<u32>)> = Vec::new();
        for (i, id, max) in next {
            let slot = &mut self.slots[i];
            let job = slot.job.as_mut().context("no request")?;
            let max = max.min(MAX_DRAFT).min(share);
            let mut tokens = vec![id];
            if self.model.draft.is_some() && max > 0 {
                let mut sure = 1.0;
                let mut n = 0;
                let steps = self.model.draft(&mut self.gpu, i, id, slot.history.len(), job.batch.part(&job.batch.taps), |s| {
                    sure *= s.confidence;
                    n += (sure >= least) as usize;
                    sure >= least && n < max
                })?;
                tokens.extend(steps[..n].iter().map(|s| s.token));
                job.drafted += n;
            }
            rows.push((i, tokens));
        }
        let parts: Vec<Part> = rows.iter().map(|(i, tokens)| Part { seq: *i, pos: self.slots[*i].history.len(), tokens }).collect();
        let out = self.model.run(&mut self.gpu, &parts, Want::All)?.context("no logits")?;
        let total: usize = rows.iter().map(|r| r.1.len()).sum();
        let (nl, nt) = (out.logits.len() / total, out.taps.len() / total);
        let mut first = 0;
        for (i, tokens) in rows {
            let slot = &mut self.slots[i];
            let job = slot.job.as_mut().context("no request")?;
            slot.history.push(tokens[0]);
            let end = first + tokens.len();
            job.batch = Batch { logits: out.logits[first * nl..end * nl].to_vec(), taps: out.taps[first * nt..end * nt].to_vec(), tokens, row: 0 };
            job.logits.clear();
            job.logits.extend_from_slice(job.batch.part(&job.batch.logits));
            first = end;
        }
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
