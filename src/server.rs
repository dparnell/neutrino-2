//! OpenAI-compatible HTTP API plus the built-in web UI and dashboard:
//! `POST /v1/chat/completions` (tools, reasoning), `POST /v1/completions`,
//! `GET /v1/models`, `GET /health`, `GET /` (chat UI), `GET /dashboard`, `GET /api/stats`.

use crate::engine::{EngineHandle, FinishReason, GenEvent, GenRequest, TokenLogprob, Usage};
use crate::metrics::metrics;
use crate::sampler::SamplingParams;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

pub struct ServerOptions {
    pub model_name: String,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub ui: bool,
    pub default_reasoning_effort: Option<String>,
}

struct AppState {
    engine: EngineHandle,
    opts: ServerOptions,
}

type St = Arc<AppState>;

/// Reply length when a request sets none (capped by the context window).
const DEFAULT_MAX_TOKENS: usize = 16384;
/// Most replies generated for one request.
const MAX_CHOICES: usize = 128;
/// Most alternatives reported per token.
const MAX_TOP_LOGPROBS: usize = 20;

pub struct ApiError(StatusCode, String);

#[derive(Clone)]
struct ErrorMessage(String);

async fn track(req: Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    let resp = next.run(req).await;
    let status = resp.status();
    if path.starts_with("/v1/") && status.is_client_error() {
        let msg = resp.extensions().get::<ErrorMessage>().map(|m| m.0.clone()).unwrap_or_else(|| status.canonical_reason().unwrap_or("").to_string());
        metrics().rejected(path.trim_start_matches("/v1/"), status.as_u16(), msg);
    }
    resp
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.0.is_client_error() { "invalid_request_error" } else { "server_error" };
        let mut resp = (self.0, Json(json!({"error": {"message": self.1, "type": kind, "param": null, "code": null}}))).into_response();
        resp.extensions_mut().insert(ErrorMessage(self.1));
        resp
    }
}

fn bad(msg: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, msg.into())
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

pub fn run(engine: EngineHandle, opts: ServerOptions) -> anyhow::Result<()> {
    let addr = format!("{}:{}", opts.host, opts.port);
    let state = Arc::new(AppState { engine, opts });
    let api = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model))
        .route("/api/stats", get(stats))
        .layer(middleware::from_fn_with_state(state.clone(), auth))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .route("/health", get(|| async { "ok" }));
    let app = if state.opts.ui {
        api.route("/", get(ui_page))
            .route("/dashboard", get(dashboard_page))
            .route("/favicon.svg", get(favicon))
            .route("/favicon.ico", get(favicon))
    } else {
        api
    };
    let app = app.layer(middleware::from_fn(track)).layer(tower_http::cors::CorsLayer::permissive()).with_state(state.clone());

    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let ui = state.opts.ui;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        let shown = addr.replace("0.0.0.0:", "127.0.0.1:").replace("[::]:", "[::1]:");
        tracing::info!("OpenAI API at http://{shown}/v1");
        if ui {
            tracing::info!("chat UI at http://{shown}/  |  dashboard at http://{shown}/dashboard");
        }
        metrics().set_info(|i| {
            i.addr = format!("http://{shown}");
            i.status = "serving".into();
        });
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = crate::metrics::SHUTDOWN_NOTIFY.notified() => {}
                }
                tracing::info!("shutting down");
            })
            .await?;
        Ok(())
    })
}

const UI_HTML: &str = include_str!("ui/index.html");
const DASH_HTML: &str = include_str!("ui/dashboard.html");
const FAVICON_SVG: &str = include_str!("ui/favicon.svg");

async fn favicon() -> Response {
    ([(header::CONTENT_TYPE, "image/svg+xml"), (header::CACHE_CONTROL, "max-age=86400")], FAVICON_SVG).into_response()
}

async fn ui_page() -> Response {
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8"), (header::CACHE_CONTROL, "no-cache")], UI_HTML).into_response()
}

async fn dashboard_page() -> Response {
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8"), (header::CACHE_CONTROL, "no-cache")], DASH_HTML).into_response()
}

async fn stats() -> Json<Value> {
    Json(crate::metrics::snapshot_json(300))
}

async fn auth(State(st): State<St>, req: Request, next: Next) -> Result<Response, ApiError> {
    if let Some(key) = &st.opts.api_key {
        let ok = req.headers().get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")).is_some_and(|v| v == key);
        if !ok {
            return Err(ApiError(StatusCode::UNAUTHORIZED, "invalid API key".into()));
        }
    }
    Ok(next.run(req).await)
}

fn model_obj(st: &AppState) -> Value {
    json!({
        "id": st.opts.model_name, "object": "model", "created": 0, "owned_by": "FermionResearch",
        "max_model_len": st.engine.max_ctx, "modalities": {"input": ["text"], "output": ["text"]},
        "capabilities": {"tools": true, "reasoning": true, "vision": false},
    })
}

async fn list_models(State(st): State<St>) -> Json<Value> {
    Json(json!({"object": "list", "data": [model_obj(&st)]}))
}

async fn get_model(State(st): State<St>, axum::extract::Path(id): axum::extract::Path<String>) -> Result<Json<Value>, ApiError> {
    if id == st.opts.model_name { Ok(Json(model_obj(&st))) } else { Err(ApiError(StatusCode::NOT_FOUND, format!("model `{id}` not found"))) }
}

// -------------------------------------------------------------------------------------------
// request parsing

struct Common {
    sampling: SamplingParams,
    max_tokens: Option<usize>,
    stop: Vec<String>,
    stream: bool,
    include_usage: bool,
    /// Replies per prompt.
    n: usize,
    /// Alternatives per token, if log probabilities are wanted.
    logprobs: Option<usize>,
    grammar: Option<llguidance::Matcher>,
}

fn f32_field(body: &Value, k: &str) -> Result<Option<f32>, ApiError> {
    match body.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().map(|x| Some(x as f32)).ok_or_else(|| bad(format!("`{k}` must be a number"))),
    }
}

fn usize_field(body: &Value, k: &str) -> Result<Option<usize>, ApiError> {
    match body.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().map(|x| Some(x as usize)).ok_or_else(|| bad(format!("`{k}` must be a non-negative integer"))),
    }
}

fn parse_common(body: &Value) -> Result<Common, ApiError> {
    let n = usize_field(body, "n")?.unwrap_or(1);
    if !(1..=MAX_CHOICES).contains(&n) {
        return Err(bad(format!("`n` must be between 1 and {MAX_CHOICES}")));
    }
    if usize_field(body, "best_of")?.is_some_and(|b| b != n) {
        return Err(bad("`best_of` is not supported"));
    }
    let mut s = SamplingParams::default();
    if let Some(t) = f32_field(body, "temperature")? {
        if !(0.0..=2.0).contains(&t) {
            return Err(bad("temperature must be between 0 and 2"));
        }
        s.temperature = t;
    }
    if let Some(v) = f32_field(body, "top_p")? {
        s.top_p = v;
    }
    if let Some(v) = usize_field(body, "top_k")? {
        s.top_k = v;
    }
    if let Some(v) = f32_field(body, "min_p")? {
        s.min_p = v;
    }
    if let Some(v) = f32_field(body, "repetition_penalty")? {
        s.repetition_penalty = v;
    }
    if let Some(v) = f32_field(body, "presence_penalty")? {
        s.presence_penalty = v;
    }
    if let Some(v) = f32_field(body, "frequency_penalty")? {
        s.frequency_penalty = v;
    }
    s.seed = body.get("seed").and_then(Value::as_u64);
    if let Some(lb) = body.get("logit_bias").and_then(Value::as_object) {
        let mut m = HashMap::new();
        for (k, v) in lb {
            let id: u32 = k.parse().map_err(|_| bad("logit_bias keys must be token ids"))?;
            m.insert(id, v.as_f64().unwrap_or(0.0) as f32);
        }
        s.logit_bias = m;
    }
    let max_tokens = match usize_field(body, "max_completion_tokens")? {
        Some(v) => Some(v),
        None => usize_field(body, "max_tokens")?,
    };
    let stop = match body.get("stop") {
        None | Some(Value::Null) => vec![],
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => return Err(bad("`stop` must be a string or an array of strings")),
    };
    Ok(Common {
        sampling: s,
        max_tokens,
        stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
        stream: body.get("stream").and_then(Value::as_bool).unwrap_or(false),
        include_usage: body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false),
        n,
        logprobs: None,
        grammar: None,
    })
}

fn top_logprobs(n: usize) -> Result<usize, ApiError> {
    if n > MAX_TOP_LOGPROBS { Err(bad(format!("at most {MAX_TOP_LOGPROBS} log probabilities per token are supported"))) } else { Ok(n) }
}

/// The matcher for `response_format`, and an instruction that tells the model about it: the matcher
/// alone gives valid JSON, but with field values that make little sense.
fn parse_format(st: &AppState, body: &Value) -> Result<Option<(llguidance::Matcher, String)>, ApiError> {
    let Some(f) = body.get("response_format").filter(|f| !f.is_null()) else { return Ok(None) };
    let mut tell = "Answer with a single JSON object and nothing else.".to_string();
    let schema = match f.get("type").and_then(Value::as_str) {
        Some("text") => return Ok(None),
        Some("json_object") => json!({"type": "object"}),
        Some("json_schema") => {
            let s = f.pointer("/json_schema/schema").cloned().ok_or_else(|| bad("`response_format.json_schema.schema` is missing"))?;
            tell = format!("Answer the user in JSON, and with nothing else. The JSON must match this schema:\n{s}");
            if let Some(d) = f.pointer("/json_schema/description").and_then(Value::as_str) {
                tell += &format!("\nPurpose of the answer: {d}");
            }
            s
        }
        _ => return Err(bad("`response_format.type` must be text, json_object or json_schema")),
    };
    st.engine.tp.json_matcher(schema).map(|m| Some((m, tell))).map_err(|e| bad(format!("unsupported JSON schema: {e:#}")))
}

/// Convert OpenAI messages to the template's shape.
fn normalize_messages(messages: &Value) -> Result<Vec<Value>, ApiError> {
    let arr = messages.as_array().ok_or_else(|| bad("`messages` must be an array"))?;
    if arr.is_empty() {
        return Err(bad("`messages` must not be empty"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for m in arr {
        let mut m = m.as_object().cloned().ok_or_else(|| bad("each message must be an object"))?;
        let role = m.get("role").and_then(Value::as_str).unwrap_or("").to_string();
        if !["system", "developer", "user", "assistant", "tool"].contains(&role.as_str()) {
            return Err(bad(format!("unsupported message role `{role}`")));
        }
        if role == "developer" {
            m.insert("role".into(), json!("system"));
        }
        // OpenAI-style reasoning field names
        if role == "assistant" && !m.contains_key("reasoning_content") {
            if let Some(r) = m.get("reasoning").cloned() {
                m.insert("reasoning_content".into(), r);
            }
        }
        match m.get("content").cloned() {
            Some(Value::Array(parts)) => {
                let mut new_parts = Vec::with_capacity(parts.len());
                for p in parts {
                    match p.get("type").and_then(Value::as_str) {
                        Some("text") | Some("input_text") | None => new_parts.push(json!({"type": "text", "text": p.get("text").and_then(Value::as_str).unwrap_or("")})),
                        Some("image_url") | Some("image") | Some("input_image") => {
                            return Err(bad("Neutrino-2 is a text model; images are not supported"));
                        }
                        Some(other) => return Err(bad(format!("content part type `{other}` is not supported"))),
                    }
                }
                m.insert("content".into(), Value::Array(new_parts));
            }
            Some(Value::Null) | None => {
                m.insert("content".into(), json!(""));
            }
            _ => {}
        }
        // the template wants tool-call arguments as objects; OpenAI sends JSON strings
        if let Some(Value::Array(calls)) = m.get_mut("tool_calls") {
            for c in calls.iter_mut() {
                if let Some(args) = c.pointer_mut("/function/arguments") {
                    if let Value::String(s) = args {
                        *args = if s.trim().is_empty() {
                            json!({})
                        } else {
                            serde_json::from_str(s).map_err(|_| bad("tool_calls[].function.arguments must be a JSON object"))?
                        };
                    }
                }
            }
        }
        out.push(Value::Object(m));
    }
    Ok(out)
}

/// Render the chat template and tokenize it.
fn build_prompt(st: &AppState, messages: &Value, tools: Option<&Value>, effort: Option<&Value>, thinking: Option<bool>) -> Result<Vec<u32>, ApiError> {
    let text = st.engine.tp.render(messages, tools, effort, thinking).map_err(|e| bad(format!("{e:#}")))?;
    st.engine.tp.encode(&text).map_err(|e| bad(format!("{e:#}")))
}

/// How a request is generated, beyond the common sampling options.
struct Mode {
    endpoint: &'static str,
    raw: bool,
    tools: bool,
    /// Reasoning budget given the reply's token limit.
    budget: Box<dyn Fn(usize) -> Option<usize> + Send>,
}

type Events = mpsc::UnboundedReceiver<(usize, GenEvent)>;

/// Queue `c.n` replies to each prompt. Their events arrive on one channel, tagged with the choice.
/// Replies to the same prompt follow each other, so that all but the first reuse its cache.
fn start(st: &AppState, prompts: Vec<Vec<u32>>, c: &Common, mode: Mode) -> Result<Events, ApiError> {
    for p in &prompts {
        if p.len() >= st.engine.max_ctx {
            return Err(bad(format!("prompt is {} tokens, exceeding the context window of {}", p.len(), st.engine.max_ctx)));
        }
    }
    let (tx, rx) = mpsc::unbounded_channel();
    for index in 0..prompts.len() * c.n {
        let prompt = prompts[index / c.n].clone();
        let id = metrics().queued(mode.endpoint, "text".into(), "text", c.stream, prompt.len());
        let max_tokens = c.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).min(st.engine.max_ctx - prompt.len());
        let mut sampling = c.sampling.clone();
        sampling.seed = sampling.seed.map(|s| s.wrapping_add((index % c.n) as u64));
        let req = GenRequest {
            id,
            index,
            prompt,
            thinking_budget: (mode.budget)(max_tokens),
            max_tokens,
            sampling,
            stop: c.stop.clone(),
            raw: mode.raw,
            tools: mode.tools,
            logprobs: c.logprobs,
            grammar: c.grammar.as_ref().map(|g| g.deep_clone()),
            events: tx.clone(),
        };
        st.engine.submit(req).map_err(|e| {
            metrics().failed(id, e.to_string());
            ApiError(StatusCode::SERVICE_UNAVAILABLE, e.to_string())
        })?;
    }
    Ok(rx)
}

/// Token counts of a request: a prompt counts once, however many replies it gets.
struct Total {
    n: usize,
    each: Vec<Usage>,
}

impl Total {
    fn new(prompts: usize, n: usize) -> Self {
        Self { n, each: vec![Usage::default(); prompts * n] }
    }
    fn json(&self) -> Value {
        let once = |f: fn(&Usage) -> usize| self.each.iter().step_by(self.n).map(f).sum::<usize>();
        let all = |f: fn(&Usage) -> usize| self.each.iter().map(f).sum::<usize>();
        let (prompt, completion) = (once(|u| u.prompt_tokens), all(|u| u.completion_tokens));
        json!({
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": once(|u| u.cached_tokens)},
            "completion_tokens_details": {"reasoning_tokens": all(|u| u.reasoning_tokens)},
        })
    }
}

/// `choices[].logprobs` of a chat completion.
fn chat_logprobs(st: &AppState, lps: &[TokenLogprob]) -> Value {
    let entry = |id: u32, lp: f32| {
        let b = st.engine.tp.token_bytes(id);
        json!({"token": String::from_utf8_lossy(&b), "logprob": lp, "bytes": b})
    };
    let content: Vec<Value> = lps
        .iter()
        .map(|l| {
            let mut e = entry(l.id, l.logprob);
            e["top_logprobs"] = l.top.iter().map(|&(id, lp)| entry(id, lp)).collect();
            e
        })
        .collect();
    json!({"content": content, "refusal": null})
}

/// `choices[].logprobs` of a text completion.
fn text_logprobs(st: &AppState, lps: &[TokenLogprob]) -> Value {
    let name = |id: u32| String::from_utf8_lossy(&st.engine.tp.token_bytes(id)).into_owned();
    let top = |l: &TokenLogprob| -> Value { l.top.iter().map(|&(id, lp)| (name(id), json!(lp))).collect::<serde_json::Map<_, _>>().into() };
    json!({
        "tokens": lps.iter().map(|l| name(l.id)).collect::<Vec<_>>(),
        "token_logprobs": lps.iter().map(|l| l.logprob).collect::<Vec<_>>(),
        "top_logprobs": lps.iter().map(top).collect::<Vec<_>>(),
        "text_offset": lps.iter().map(|l| l.offset).collect::<Vec<_>>(),
    })
}

/// One finished reply.
#[derive(Default)]
struct Reply {
    content: String,
    reasoning: String,
    calls: Vec<Value>,
    logprobs: Vec<TokenLogprob>,
    finish: Option<FinishReason>,
}

/// Wait for all replies of a request.
async fn collect(mut rx: Events, total: &mut Total) -> Result<Vec<Reply>, ApiError> {
    let mut replies: Vec<Reply> = total.each.iter().map(|_| Reply::default()).collect();
    while replies.iter().any(|r| r.finish.is_none()) {
        let Some((i, ev)) = rx.recv().await else {
            return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, "generation aborted".into()));
        };
        let r = &mut replies[i];
        match ev {
            GenEvent::Content(s, l) => {
                r.content.push_str(&s);
                r.logprobs.extend(l);
            }
            GenEvent::Reasoning(s) => r.reasoning.push_str(&s),
            GenEvent::ToolCall { name, arguments } => r.calls.push(tool_call_json(r.calls.len(), &name, &arguments)),
            GenEvent::Progress { .. } => {}
            GenEvent::Done { finish, usage } => {
                r.finish = Some(finish);
                total.each[i] = usage;
            }
            GenEvent::Error(e) => return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, e)),
        }
    }
    Ok(replies)
}

fn tool_call_json(i: usize, name: &str, arguments: &str) -> Value {
    json!({"index": i, "id": format!("call_{}", uuid::Uuid::new_v4().simple()), "type": "function",
           "function": {"name": name, "arguments": arguments}})
}

// -------------------------------------------------------------------------------------------
// /v1/chat/completions

async fn chat_completions(State(st): State<St>, Json(body): Json<Value>) -> Result<Response, ApiError> {
    let mut c = parse_common(&body)?;
    let with_logprobs = body.get("logprobs").and_then(Value::as_bool).unwrap_or(false);
    let top = usize_field(&body, "top_logprobs")?;
    if top.is_some() && !with_logprobs {
        return Err(bad("`top_logprobs` needs `logprobs: true`"));
    }
    if with_logprobs {
        c.logprobs = Some(top_logprobs(top.unwrap_or(0))?);
    }
    let mut messages = normalize_messages(body.get("messages").unwrap_or(&Value::Null))?;
    if let Some((grammar, tell)) = parse_format(&st, &body)? {
        c.grammar = Some(grammar);
        let at = messages.iter().take_while(|m| m["role"] == "system").count();
        messages.insert(at, json!({"role": "system", "content": tell}));
    }
    let tool_choice_none = body.get("tool_choice").and_then(Value::as_str) == Some("none");
    let tools = body.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty()) && !tool_choice_none).cloned();
    let effort = body
        .get("reasoning_effort")
        .or_else(|| body.pointer("/reasoning/effort"))
        .or_else(|| body.pointer("/chat_template_kwargs/reasoning_effort"))
        .filter(|v| !v.is_null())
        .cloned()
        .or_else(|| st.opts.default_reasoning_effort.clone().map(Value::String));
    let thinking = body.get("enable_thinking").or_else(|| body.pointer("/chat_template_kwargs/enable_thinking")).and_then(Value::as_bool);
    let prompt = build_prompt(&st, &Value::Array(messages), tools.as_ref(), effort.as_ref(), thinking)?;
    let given = usize_field(&body, "thinking_budget")?;
    let budget = move |max: usize| match (thinking, given) {
        (Some(false), _) => Some(0),
        (_, Some(b)) => Some(b),
        _ => crate::engine::default_thinking_budget(effort.as_ref(), max),
    };
    let mut rx = start(&st, vec![prompt], &c, Mode { endpoint: "chat", raw: false, tools: tools.is_some(), budget: Box::new(budget) })?;
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = now();
    let model = st.opts.model_name.clone();

    let mut total = Total::new(1, c.n);

    if !c.stream {
        let choices: Vec<Value> = collect(rx, &mut total)
            .await?
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                let mut message = json!({"role": "assistant", "content": r.content});
                if !r.reasoning.is_empty() {
                    message["reasoning_content"] = json!(r.reasoning);
                }
                let mut finish = r.finish;
                if !r.calls.is_empty() {
                    message["tool_calls"] = Value::Array(r.calls);
                    if r.content.is_empty() {
                        message["content"] = Value::Null;
                    }
                    finish = Some(FinishReason::ToolCalls);
                }
                let lp = if with_logprobs { chat_logprobs(&st, &r.logprobs) } else { Value::Null };
                json!({"index": i, "message": message, "finish_reason": finish.map(|f| f.as_str()), "logprobs": lp})
            })
            .collect();
        return Ok(Json(json!({"id": id, "object": "chat.completion", "created": created, "model": model, "choices": choices, "usage": total.json()})).into_response());
    }

    let (tx, out) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    // vLLM's `stream_options.continuous_usage_stats`: running usage on every chunk
    let continuous = c.include_usage && body.pointer("/stream_options/continuous_usage_stats").and_then(Value::as_bool).unwrap_or(false);
    let head = move |choices: Value| json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": choices});
    tokio::spawn(async move {
        let send = |j: Value| tx.send(Ok(Event::default().data(j.to_string()))).is_ok();
        let choice = |i: usize, delta: Value, finish: Option<&str>, lp: Value| head(json!([{"index": i, "delta": delta, "finish_reason": finish, "logprobs": lp}]));
        for i in 0..c.n {
            if !send(choice(i, json!({"role": "assistant", "content": ""}), None, Value::Null)) {
                return;
            }
        }
        let mut n_calls = vec![0; c.n];
        let mut left = c.n;
        let mut live = false;
        while let Some((i, ev)) = rx.recv().await {
            let mut chunk = match ev {
                GenEvent::Content(s, l) => choice(i, json!({"content": s}), None, if with_logprobs { chat_logprobs(&st, &l) } else { Value::Null }),
                GenEvent::Reasoning(s) => choice(i, json!({"reasoning_content": s}), None, Value::Null),
                GenEvent::ToolCall { name, arguments } => {
                    n_calls[i] += 1;
                    choice(i, json!({"tool_calls": [tool_call_json(n_calls[i] - 1, &name, &arguments)]}), None, Value::Null)
                }
                GenEvent::Progress { prompt_tokens, cached_tokens, completion_tokens } => {
                    total.each[i] = Usage { prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens: 0 };
                    // after prefill, report the prompt size before the first token arrives
                    if !continuous || std::mem::replace(&mut live, true) {
                        continue;
                    }
                    head(json!([]))
                }
                GenEvent::Done { finish, usage } => {
                    total.each[i] = usage;
                    left -= 1;
                    let fr = if n_calls[i] > 0 { FinishReason::ToolCalls } else { finish };
                    choice(i, json!({}), Some(fr.as_str()), Value::Null)
                }
                GenEvent::Error(e) => {
                    send(json!({"error": {"message": e, "type": "server_error"}}));
                    return;
                }
            };
            if continuous {
                chunk["usage"] = total.json();
            }
            if !send(chunk) {
                return;
            }
            if left == 0 {
                if c.include_usage {
                    let mut last = head(json!([]));
                    last["usage"] = total.json();
                    send(last);
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]")));
                return;
            }
        }
    });
    Ok(Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(out)).keep_alive(KeepAlive::default()).into_response())
}

// -------------------------------------------------------------------------------------------
// /v1/completions (raw text continuation)

async fn completions(State(st): State<St>, Json(body): Json<Value>) -> Result<Response, ApiError> {
    let mut c = parse_common(&body)?;
    c.max_tokens.get_or_insert(16);
    c.logprobs = usize_field(&body, "logprobs")?.map(top_logprobs).transpose()?;
    for k in ["echo", "suffix"] {
        if body.get(k).is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false))) {
            return Err(bad(format!("`{k}` is not supported")));
        }
    }
    let tp = &st.engine.tp;
    let ids = |v: &Value| v.as_array().filter(|a| a.iter().all(Value::is_u64)).map(|a| a.iter().map(|x| x.as_u64().unwrap() as u32).collect::<Vec<_>>());
    let one = |v: &Value| match v {
        Value::String(s) => tp.encode(s).map_err(|e| bad(e.to_string())),
        v => ids(v).ok_or_else(|| bad("`prompt` must be a string, an array of token ids, or an array of either")),
    };
    let prompts = match body.get("prompt") {
        Some(v @ Value::Array(a)) if ids(v).is_none() => a.iter().map(one).collect::<Result<Vec<_>, _>>()?,
        v => vec![one(v.unwrap_or(&Value::Null))?],
    };
    if prompts.iter().any(Vec::is_empty) {
        return Err(bad("`prompt` must not be empty"));
    }
    if prompts.len() * c.n > MAX_CHOICES {
        return Err(bad(format!("a request can have at most {MAX_CHOICES} replies")));
    }
    let vocab = tp.tokenizer.get_vocab_size(true) as u32;
    if prompts.iter().flatten().any(|&t| t >= vocab) {
        return Err(bad("`prompt` contains a token id outside the vocabulary"));
    }
    let mut total = Total::new(prompts.len(), c.n);
    let mut left = total.each.len();
    let mut rx = start(&st, prompts, &c, Mode { endpoint: "completions", raw: true, tools: false, budget: Box::new(|_| None) })?;
    let id = format!("cmpl-{}", uuid::Uuid::new_v4().simple());
    let created = now();
    let model = st.opts.model_name.clone();
    let head = move |choices: Value| json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": choices});
    let engine = st.clone();
    let choice = move |i: usize, text: &str, finish: Option<FinishReason>, l: &[TokenLogprob]| {
        let lp = if c.logprobs.is_some() { text_logprobs(&engine, l) } else { Value::Null };
        json!({"index": i, "text": text, "finish_reason": finish.map(|f| f.as_str()), "logprobs": lp})
    };
    if !c.stream {
        let replies = collect(rx, &mut total).await?;
        let mut j = head(replies.iter().enumerate().map(|(i, r)| choice(i, &r.content, r.finish, &r.logprobs)).collect());
        j["usage"] = total.json();
        return Ok(Json(j).into_response());
    }
    let (tx, out) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let send = |j: Value| tx.send(Ok(Event::default().data(j.to_string()))).is_ok();
        while let Some((i, ev)) = rx.recv().await {
            let c0 = match ev {
                GenEvent::Content(s, l) => choice(i, &s, None, &l),
                GenEvent::Reasoning(_) | GenEvent::ToolCall { .. } | GenEvent::Progress { .. } => continue,
                GenEvent::Done { finish, usage } => {
                    total.each[i] = usage;
                    left -= 1;
                    choice(i, "", Some(finish), &[])
                }
                GenEvent::Error(e) => {
                    send(json!({"error": {"message": e, "type": "server_error"}}));
                    return;
                }
            };
            if !send(head(json!([c0]))) {
                return;
            }
            if left == 0 {
                if c.include_usage {
                    let mut last = head(json!([]));
                    last["usage"] = total.json();
                    send(last);
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]")));
                return;
            }
        }
    });
    Ok(Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(out)).keep_alive(KeepAlive::default()).into_response())
}
