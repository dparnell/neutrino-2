"""End-to-end checks of a running server (standard library only).

    neutrino serve --port 8080
    python scripts/test_api.py http://127.0.0.1:8080
"""
import json
import sys
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080").rstrip("/")
failed = 0


def call(path, body=None):
    req = urllib.request.Request(BASE + path, None if body is None else json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def stream(path, body):
    req = urllib.request.Request(BASE + path, json.dumps({**body, "stream": True}).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = [line[5:].strip() for line in r.read().decode().splitlines() if line.startswith("data:")]
    assert data[-1] == "[DONE]", data[-1]
    return [json.loads(d) for d in data[:-1]]


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {str(detail)[:200]!r}")


def chat(content, **kw):
    msgs = content if isinstance(content, list) else [{"role": "user", "content": content}]
    return {"messages": msgs, "temperature": 0, "max_tokens": 600, **kw}


CHAT = "/v1/chat/completions"
s, j = call("/v1/models")
check("models", s == 200 and j["data"][0]["max_model_len"] > 0, j["data"][0]["id"])

s, j = call(CHAT, chat("What is the capital of France? One word.", reasoning_effort="none"))
m = j["choices"][0]
check("chat, thinking off", "Paris" in m["message"]["content"] and "reasoning_content" not in m["message"] and m["finish_reason"] == "stop", m)

s, j = call(CHAT, chat("What is 17 * 23? Give just the number.", reasoning_effort="medium"))
m = j["choices"][0]
check("chat, thinking on", "391" in m["message"]["content"] and m["message"].get("reasoning_content"), m)

s, j = call(CHAT, chat("Prove that there are infinitely many primes.", reasoning_effort="high", thinking_budget=20))
r = j["usage"]["completion_tokens_details"]["reasoning_tokens"]
check("thinking budget", 20 <= r < 60 and j["choices"][0]["message"]["content"], f"{r} reasoning tokens")

ev = stream(CHAT, chat("Count from 1 to 5, separated by spaces.", reasoning_effort="none", stream_options={"include_usage": True}))
text = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev if e["choices"])
check("streaming", "1 2 3 4 5" in text and ev[-1]["usage"]["completion_tokens"] > 0, text)

tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
q = [{"role": "user", "content": "What's the weather in Oslo right now?"}]
s, j = call(CHAT, chat(q, tools=tools))
m = j["choices"][0]
calls = m["message"].get("tool_calls") or []
ok = len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and "Oslo" in json.loads(calls[0]["function"]["arguments"])["city"]
check("tool call", ok and m["finish_reason"] == "tool_calls", m)
if ok:
    s, j = call(CHAT, chat(q + [m["message"], {"role": "tool", "tool_call_id": calls[0]["id"], "content": '{"temp_c": -7, "sky": "snow"}'}], tools=tools))
    t = j["choices"][0]["message"]["content"] or ""
    check("tool result", "7" in t and "snow" in t.lower(), t)
    check("prefix cache", j["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, j["usage"])
    ev = stream(CHAT, chat(q, tools=tools))
    d = [e["choices"][0] for e in ev if e["choices"]]
    check("streamed tool call", any(c["delta"].get("tool_calls") for c in d) and d[-1]["finish_reason"] == "tool_calls")

s, j = call("/v1/completions", {"prompt": "The capital of Italy is", "max_tokens": 4, "temperature": 0})
check("completions", "Rome" in j["choices"][0]["text"] and j["choices"][0]["finish_reason"] == "length", j["choices"][0])

s, j = call(CHAT, chat("Count from 1 to 9, separated by spaces.", reasoning_effort="none", stop=["6"]))
t = j["choices"][0]["message"]["content"]
check("stop string", "5" in t and "6" not in t, t)

s, j = call(CHAT, chat("What is the capital of France? One word.", reasoning_effort="none", logprobs=True, top_logprobs=3, n=2))
c = j["choices"]
lp = [x["logprobs"]["content"] for x in c]
same = all(b"".join(bytes(t["bytes"]) for t in x["logprobs"]["content"]).decode() == x["message"]["content"] for x in c)
best = all(len(t["top_logprobs"]) == 3 and abs(t["top_logprobs"][0]["logprob"] - t["logprob"]) < 1e-6 and t["logprob"] <= 0 for l in lp for t in l)
check("logprobs and n", len(c) == 2 and [x["index"] for x in c] == [0, 1] and same and best and lp[0], lp[0][:1])
check("n counts the prompt once", j["usage"]["completion_tokens"] >= 2 * len(lp[0]) and j["usage"]["prompt_tokens"] < 100, j["usage"])

ev = stream(CHAT, chat("Name a colour.", reasoning_effort="none", temperature=1, seed=1, n=3, logprobs=True))
text = ["", "", ""]
toks = [0, 0, 0]
for e in ev:
    for x in e["choices"]:
        text[x["index"]] += x["delta"].get("content") or ""
        toks[x["index"]] += len((x["logprobs"] or {}).get("content", []))
done = [x["finish_reason"] for e in ev for x in e["choices"] if x["finish_reason"]]
check("streamed n", all(text) and all(toks) and done == ["stop"] * 3, text)

s, j = call("/v1/completions", {"prompt": ["The capital of Italy is", "The capital of Japan is"], "max_tokens": 1, "temperature": 0, "logprobs": 2})
c = j["choices"]
check("batched prompts", "Rome" in c[0]["text"] and "Tokyo" in c[1]["text"] and len(c[0]["logprobs"]["top_logprobs"][0]) == 2, c)

schema = {"type": "object", "additionalProperties": False, "required": ["name", "population", "tags", "size"], "properties": {
    "name": {"type": "string"}, "population": {"type": "integer"}, "size": {"enum": ["small", "large"]},
    "tags": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2}}}
for effort in "none", "low":
    s, j = call(CHAT, chat("Tell me about Oslo.", reasoning_effort=effort, max_tokens=3000, response_format={"type": "json_schema", "json_schema": {"name": "city", "schema": schema}}))
    m = j["choices"][0]
    try:
        o = json.loads(m["message"]["content"])
        ok = set(o) == set(schema["required"]) and type(o["population"]) is int and o["size"] in ("small", "large") and len(o["tags"]) == 2 and o["name"] == "Oslo"
    except ValueError:
        ok = False
    check(f"JSON schema, effort {effort}", ok and m["finish_reason"] == "stop" and ("reasoning_content" in m["message"]) == (effort != "none"), m)
s, j = call(CHAT, chat("Describe a cat with three properties.", reasoning_effort="none", temperature=1, seed=3, response_format={"type": "json_object"}))
check("JSON object", j["choices"][0]["finish_reason"] == "stop" and isinstance(json.loads(j["choices"][0]["message"]["content"]), dict), j["choices"][0])

s, j = call(CHAT, chat("x", response_format={"type": "json_schema", "json_schema": {"schema": {"type": "nonsense"}}}))
check("rejects bad schema", s == 400 and "schema" in j["error"]["message"], j)

img = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]
for name, body in {"images": chat(img), "no messages": {}, "bad temperature": chat("x", temperature=9), "bad effort": chat("x", reasoning_effort="huge")}.items():
    s, j = call(CHAT, body)
    check(f"rejects {name}", s == 400 and j["error"]["message"], j)

print("all passed" if not failed else f"{failed} FAILED")
sys.exit(bool(failed))
