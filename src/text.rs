//! Tokenizer, chat-template rendering and the streaming response parser.

use anyhow::{Context, Result, anyhow};
use minijinja::value::{Kwargs, Value};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::Value as Json;
use std::path::Path;
use std::sync::OnceLock;

pub mod tok {
    /// Smaller ids are ordinary text, the others are special tokens.
    pub const FIRST_SPECIAL: u32 = 199998;
    pub const ENDOFTEXT: u32 = 199999;
    pub const MESSAGE_USER: u32 = 200000;
    pub const MESSAGE_MODEL: u32 = 200001;
    pub const MESSAGE_SYSTEM: u32 = 200002;
    pub const MESSAGE_TOOL: u32 = 200003;
    pub const CONTENT_TEXT: u32 = 200004;
    pub const CONTENT_IMAGE: u32 = 200005;
    pub const END_SAMPLING: u32 = 200006;
    pub const CONTENT_THINKING: u32 = 200008;
    pub const END_MESSAGE: u32 = 200010;
    pub const CONTENT_TOOL_ERROR: u32 = 200022;
    pub const BEGIN_OF_TEXT: u32 = 200028;
    pub const INVOKE_TOOL_JSON: u32 = 200049;
    pub const IMAGE_PLACEHOLDER: u32 = 200054;
    pub const INVOKE_TOOL_TEXT: u32 = 200057;
}

pub struct TextProcessor {
    pub tokenizer: tokenizers::Tokenizer,
    env: Environment<'static>,
    pub eos: Vec<u32>,
    /// Compiles JSON schemas to token masks; built on first use.
    grammars: OnceLock<std::result::Result<llguidance::ParserFactory, String>>,
}

impl TextProcessor {
    pub fn load(dir: &Path) -> Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("loading tokenizer.json: {e}"))?;
        let src = std::fs::read_to_string(dir.join("chat_template.jinja")).context("reading chat_template.jinja")?;
        Ok(Self { tokenizer, env: make_env(&src)?, eos: vec![tok::END_SAMPLING], grammars: OnceLock::new() })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tokenizer.encode(text, false).map_err(|e| anyhow!("tokenize: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids, false).unwrap_or_default()
    }

    /// The bytes a token stands for, which may be part of a UTF-8 character. Special tokens give
    /// their name.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let s = self.tokenizer.id_to_token(id).unwrap_or_default();
        if id >= tok::FIRST_SPECIAL {
            return s.into_bytes();
        }
        // the vocabulary spells bytes as printable characters: those of Latin-1 as themselves, the
        // other 68 as U+0100 and up
        let printable = |b: u32| matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
        static OTHER: OnceLock<Vec<u8>> = OnceLock::new();
        let other = OTHER.get_or_init(|| (0..256u32).filter(|&b| !printable(b)).map(|b| b as u8).collect());
        s.chars()
            .flat_map(|c| match c as u32 {
                b if printable(b) => vec![b as u8],
                b if (0x100..0x100 + other.len() as u32).contains(&b) => vec![other[b as usize - 0x100]],
                _ => c.to_string().into_bytes(),
            })
            .collect()
    }

    /// A matcher that allows only JSON text valid under `schema`, then the end of the message.
    pub fn json_matcher(&self, schema: Json) -> Result<llguidance::Matcher> {
        let factory = self
            .grammars
            .get_or_init(|| {
                let n = self.tokenizer.get_vocab_size(true) as u32;
                let words: Vec<Vec<u8>> = (0..n)
                    .map(|id| {
                        let b = self.token_bytes(id);
                        if id >= tok::FIRST_SPECIAL { [&[toktrie::TokTrie::SPECIAL_TOKEN_MARKER], &b[..]].concat() } else { b }
                    })
                    .collect();
                let trie = toktrie::TokTrie::from(&toktrie::TokRxInfo::new(n, tok::END_MESSAGE), &words);
                let env: toktrie::TokEnv = std::sync::Arc::new(toktrie::ApproximateTokEnv::new(trie));
                let mut f = llguidance::ParserFactory::new_simple(&env).map_err(|e| e.to_string())?;
                f.quiet();
                Ok(f)
            })
            .as_ref()
            .map_err(|e| anyhow!("{e}"))?;
        let m = llguidance::Matcher::new(factory.create_parser(llguidance::api::TopLevelGrammar::from_json_schema(schema)));
        match m.get_error() {
            Some(e) => Err(anyhow!("{e}")),
            None => Ok(m),
        }
    }

    /// Render the checkpoint's chat template.
    pub fn render(&self, messages: &Json, tools: Option<&Json>, reasoning_effort: Option<&Json>, enable_thinking: Option<bool>) -> Result<String> {
        let tmpl = self.env.get_template("chat")?;
        let ctx = minijinja::context! {
            messages => Value::from(minijinja::value::Serde(messages)),
            tools => tools.map(|t| Value::from(minijinja::value::Serde(t))),
            reasoning_effort => reasoning_effort.map(|t| Value::from(minijinja::value::Serde(t))),
            ..enable_thinking.map_or_else(Value::default, |e| minijinja::context! { enable_thinking => e }),
        };
        tmpl.render(ctx).map_err(|e| anyhow!("chat template: {e:#}"))
    }
}

/// The template uses the HF-only `{% generation %}` block; strip it (it only marks spans).
fn preprocess(src: &str) -> String {
    let mut s = src.to_string();
    for pat in ["{%- generation -%}", "{%- endgeneration -%}", "{% generation %}", "{% endgeneration %}"] {
        s = s.replace(pat, "");
    }
    s
}

fn make_env(src: &str) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    env.set_syntax(minijinja::syntax::SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter("tojson", tojson_filter);
    env.add_function("raise_exception", |msg: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
    env.add_template_owned("chat", preprocess(src))?;
    Ok(env)
}

/// `tojson` with Python `json.dumps` semantics as configured by transformers
/// (`ensure_ascii=False`, default separators `", "`/`": "`, optional `sort_keys`).
fn tojson_filter(v: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let sort_keys: bool = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let seps: Option<Value> = kwargs.get("separators")?;
    let _indent: Option<Value> = kwargs.get("indent")?;
    let _ensure: Option<bool> = kwargs.get("ensure_ascii")?;
    kwargs.assert_all_used()?;
    let (item, kv) = match seps {
        Some(s) => {
            let a: Vec<String> = s.try_iter()?.map(|x| x.as_str().unwrap_or("").to_string()).collect();
            (a.first().cloned().unwrap_or(", ".into()), a.get(1).cloned().unwrap_or(": ".into()))
        }
        None => (", ".into(), ": ".into()),
    };
    let j: Json = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let mut out = String::new();
    py_dumps(&j, sort_keys, &item, &kv, &mut out);
    Ok(Value::from_safe_string(out))
}

pub fn py_dumps(j: &Json, sort_keys: bool, item: &str, kv: &str, out: &mut String) {
    match j {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Number(n) => {
            if let Some(f) = n.as_f64().filter(|_| n.is_f64()) {
                out.push_str(&py_float(f));
            } else {
                out.push_str(&n.to_string());
            }
        }
        Json::String(s) => out.push_str(&serde_json::to_string(s).unwrap()),
        Json::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                py_dumps(x, sort_keys, item, kv, out);
            }
            out.push(']');
        }
        Json::Object(m) => {
            out.push('{');
            let mut keys: Vec<&String> = m.keys().collect();
            if sort_keys {
                keys.sort();
            }
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(kv);
                py_dumps(&m[k.as_str()], sort_keys, item, kv, out);
            }
            out.push('}');
        }
    }
}

fn py_float(f: f64) -> String {
    if f.is_finite() && f == f.trunc() && f.abs() < 1e16 {
        format!("{f:.1}")
    } else {
        format!("{f}")
    }
}

/// Events produced while parsing generated tokens.
#[derive(Debug, Clone, PartialEq)]
pub enum ParseEvent {
    Reasoning(String),
    Content(String),
    /// A complete tool call: (name, arguments JSON string).
    ToolCall(String, String),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Section {
    None,
    Header,
    Thinking,
    Text,
    ToolJson,
}

/// Token-level state machine over the model's output format:
/// `<|message_model|>[name]<|content_X|>...<|end_message|>` repeated, then
/// `<|content_model_end_sampling|>`.
pub struct ResponseParser {
    section: Section,
    pending: Vec<u32>,
    tool_buf: Vec<u32>,
    emitted_len: usize,
}

impl Default for ResponseParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ResponseParser {
    pub fn new() -> Self {
        Self { section: Section::None, pending: vec![], tool_buf: vec![], emitted_len: 0 }
    }

    pub fn in_reasoning(&self) -> bool {
        self.section == Section::Thinking
    }

    pub fn in_text(&self) -> bool {
        self.section == Section::Text
    }

    /// Between messages.
    pub fn is_idle(&self) -> bool {
        self.section == Section::None
    }

    fn flush_text(&mut self, tp: &TextProcessor, final_: bool, out: &mut Vec<ParseEvent>) {
        if self.pending.is_empty() {
            return;
        }
        let s = tp.decode(&self.pending);
        // Hold back an incomplete UTF-8 sequence (decoder emits U+FFFD) until more tokens arrive.
        let safe = if final_ { s.len() } else { s.trim_end_matches('\u{FFFD}').len() };
        if safe > self.emitted_len {
            let piece = s[self.emitted_len..safe].to_string();
            self.emitted_len = safe;
            match self.section {
                Section::Thinking => out.push(ParseEvent::Reasoning(piece)),
                _ => out.push(ParseEvent::Content(piece)),
            }
        }
        if final_ {
            self.pending.clear();
            self.emitted_len = 0;
        }
    }

    pub fn push(&mut self, tp: &TextProcessor, id: u32) -> Vec<ParseEvent> {
        use tok::*;
        let mut out = vec![];
        match id {
            MESSAGE_MODEL | MESSAGE_USER | MESSAGE_SYSTEM | MESSAGE_TOOL => {
                self.finish_section(tp, &mut out);
                self.section = Section::Header;
            }
            CONTENT_THINKING => {
                self.finish_section(tp, &mut out);
                self.section = Section::Thinking;
            }
            CONTENT_TEXT | CONTENT_TOOL_ERROR | INVOKE_TOOL_TEXT => {
                self.finish_section(tp, &mut out);
                self.section = Section::Text;
            }
            INVOKE_TOOL_JSON => {
                self.finish_section(tp, &mut out);
                self.section = Section::ToolJson;
                self.tool_buf.clear();
            }
            END_MESSAGE | END_SAMPLING => {
                self.finish_section(tp, &mut out);
                self.section = Section::None;
            }
            _ => match self.section {
                Section::Thinking | Section::Text => {
                    self.pending.push(id);
                    self.flush_text(tp, false, &mut out);
                }
                Section::ToolJson => self.tool_buf.push(id),
                Section::Header => {}
                // Text outside any section (model skipped the header): treat as content.
                Section::None => {
                    self.section = Section::Text;
                    self.pending.push(id);
                    self.flush_text(tp, false, &mut out);
                }
            },
        }
        out
    }

    fn finish_section(&mut self, tp: &TextProcessor, out: &mut Vec<ParseEvent>) {
        match self.section {
            Section::Thinking | Section::Text => self.flush_text(tp, true, out),
            Section::ToolJson => {
                let s = tp.decode(&self.tool_buf);
                self.tool_buf.clear();
                match serde_json::from_str::<Json>(&s) {
                    Ok(j) => {
                        let name = j.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
                        let args = j.get("args").cloned().unwrap_or(Json::Object(Default::default()));
                        out.push(ParseEvent::ToolCall(name, serde_json::to_string(&args).unwrap()));
                    }
                    Err(_) => out.push(ParseEvent::Content(s)),
                }
            }
            _ => {}
        }
    }

    /// Call at end of generation (e.g. max_tokens hit) to flush anything pending.
    pub fn finish(&mut self, tp: &TextProcessor) -> Vec<ParseEvent> {
        let mut out = vec![];
        self.finish_section(tp, &mut out);
        self.section = Section::None;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The checkpoint's files are not part of the repository; without them these tests do nothing.
    fn load() -> Option<TextProcessor> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/Neutrino-2");
        dir.join("tokenizer.json").exists().then(|| TextProcessor::load(&dir).unwrap())
    }

    const IDENTITY: &str = "<|message_system|><|content_text|>You are Neutrino-2, an AI assistant by Fermion Research.<|end_message|>";
    const EFFORT: &str = "<|message_system|><|content_text|>Thinking effort level: ";

    #[test]
    fn chat_template_plain() {
        let Some(tp) = load() else { return };
        let msgs = json!([{"role": "user", "content": "Hi <b> & 'é'"}]);
        let user = "<|message_user|><|content_text|>Hi <b> & 'é'<|end_message|>";
        assert_eq!(tp.render(&msgs, None, None, None).unwrap(), format!("{IDENTITY}{EFFORT}0.45<|end_message|>{user}"));
        assert_eq!(tp.render(&msgs, None, Some(&json!("High")), None).unwrap(), format!("{IDENTITY}{EFFORT}0.8<|end_message|>{user}"));
        let off = format!("{IDENTITY}{EFFORT}0<|end_message|>{user}<|message_model|><|content_text|>");
        assert_eq!(tp.render(&msgs, None, Some(&json!("none")), None).unwrap(), off);
        assert_eq!(tp.render(&msgs, None, None, Some(false)).unwrap(), off);
        assert!(tp.render(&msgs, None, Some(&json!("huge")), None).is_err());
        assert!(tp.render(&msgs, None, Some(&json!(1.5)), None).is_err());
    }

    #[test]
    fn chat_template_tools() {
        let Some(tp) = load() else { return };
        let tools = json!([{"type": "function", "function": {"name": "f", "description": "é <x>", "parameters": {"type": "object", "properties": {"b": {}, "a": {}}}}}]);
        let msgs = json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "reasoning_content": "hm", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": {"z": [1, 2.0, true], "a": "x"}}}]},
            {"role": "tool", "tool_call_id": "1", "content": "42"},
        ]);
        let want = [
            r#"<|message_system|>tool_declare<|content_xml|>[{"description":"é <x>","name":"f","parameters":{"properties":{"a":{},"b":{}},"type":"object"},"type":"function"}]<|end_message|>"#,
            IDENTITY,
            EFFORT,
            "0.45<|end_message|><|message_user|><|content_text|>q<|end_message|>",
            "<|message_model|><|content_thinking|>hm<|end_message|>",
            r#"<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"a":"x","z":[1,2.0,true]}}<|end_message|>"#,
            "<|content_model_end_sampling|>",
            "<|message_tool|>f<|content_text|>42<|end_message|>",
        ];
        assert_eq!(tp.render(&msgs, Some(&tools), None, None).unwrap(), want.concat());
    }

    #[test]
    fn token_bytes_spell_the_text() {
        let Some(tp) = load() else { return };
        let text = "a\tb\n é 🦀 \u{a0}\u{ad}中文\r\n  x";
        let bytes: Vec<u8> = tp.encode(text).unwrap().into_iter().flat_map(|t| tp.token_bytes(t)).collect();
        assert_eq!(String::from_utf8(bytes).unwrap(), text);
    }

    #[test]
    fn json_schema_masks() {
        let Some(tp) = load() else { return };
        let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": false});
        let mut m = tp.json_matcher(schema).unwrap();
        for t in tp.encode("{\"a\": 12}").unwrap() {
            let mask = m.compute_mask().unwrap();
            assert!(mask.is_allowed(t) && !mask.is_allowed(tok::END_MESSAGE));
            m.consume_token(t).unwrap();
        }
        assert!(m.compute_mask_or_eos().unwrap().is_allowed(tok::END_MESSAGE));
        assert!(tp.json_matcher(json!({"type": "nonsense"})).is_err());
    }

    #[test]
    fn special_tokens_and_response_parser() {
        let Some(tp) = load() else { return };
        let ids = tp.encode("<|message_model|><|content_thinking|>a 🦀<|end_message|><|message_model|><|content_text|>né 🎄!<|end_message|><|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"x\":1}}<|end_message|><|content_model_end_sampling|>").unwrap();
        assert_eq!(ids[..2], [tok::MESSAGE_MODEL, tok::CONTENT_THINKING]);
        assert_eq!(*ids.last().unwrap(), tok::END_SAMPLING);
        let mut parser = ResponseParser::new();
        let (mut think, mut text, mut calls) = (String::new(), String::new(), vec![]);
        for e in ids.iter().flat_map(|&t| parser.push(&tp, t)) {
            match e {
                ParseEvent::Reasoning(s) => think += &s,
                ParseEvent::Content(s) => text += &s,
                ParseEvent::ToolCall(n, a) => calls.push((n, a)),
            }
        }
        assert_eq!((think.as_str(), text.as_str()), ("a 🦀", "né 🎄!"));
        assert_eq!(calls, [("f".to_string(), r#"{"x":1}"#.to_string())]);
    }
}
