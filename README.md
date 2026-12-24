# neutrino

An inference engine for [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2), written in
Rust on [wgpu](https://wgpu.rs). It has a terminal chat, a web UI and an OpenAI-compatible API, and
needs no Python or CUDA.

**Powered by Neutrino, Fermion Research.**

Neutrino-2 is a text-only looped mixture-of-experts model derived from Inkling-2-Mini: 24 weight
layers, 12 of which run three times, compressed to 4.84 GB. The engine reads Fermion's weights file
directly and decodes it inside the shaders. See [docs/FORMAT.md](docs/FORMAT.md) for the format.

## Quick start

```sh
cargo build --release
target/release/neutrino download     # 5.0 GB into models/Neutrino-2
target/release/neutrino chat         # terminal chat
target/release/neutrino serve        # web UI and API on http://127.0.0.1:8080
```

`serve --download` and `chat --download` fetch missing weights first. The default 32K context takes
about 7 GB of GPU memory; `--ctx` changes it.

| Command | Purpose |
| --- | --- |
| `chat` | terminal chat (`/reset`, `/effort <level>`, `/quit`) |
| `serve` | API, web UI at `/`, performance dashboard at `/dashboard`; `--tui` adds a terminal dashboard |
| `bench` | prefill and decode speed (`--profile` times each kernel) |
| `devices` | list GPU adapters, to choose one with `--adapter N` |
| `logits`, `reference`, `compare`, `check-batches`, `perplexity`, `template` | validation tools |

`WGPU_BACKEND` (`vulkan`, `dx12`, `metal`) selects the backend. `--kv int8` halves the KV cache, and
`--parallel N` serves up to 8 requests at once (see [Performance](#performance)).

## API

`POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /health`.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "content-type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "reasoning_effort": "low"}'
```

- Streaming, tool calls, stop strings, seeds, `logit_bias` and the usual sampling options.
- Reasoning is returned as `reasoning_content`. `reasoning_effort` is `none`, `minimal`, `low`,
  `medium` (the default), `high` or `xhigh`; `thinking_budget` caps the reasoning tokens. When the
  budget is spent the engine closes the reasoning and lets the model answer.
- Structured output: `response_format` with `json_schema` or `json_object`. The reply is constrained
  while it is generated, and the schema is added to the prompt as a system message. A reply that hits
  its token limit is cut off, so check `finish_reason`.
- `logprobs` with up to 20 `top_logprobs`, and `n` replies per request. Log probabilities are the
  model's own, before temperature, penalties and constraints, and cover the answer, not the reasoning.
- `/v1/completions` also takes several prompts at once. `echo`, `suffix` and `best_of` are not
  supported.
- A conversation that extends an earlier request reuses its cached prefix.
- `--api-key` (or `NEUTRINO_API_KEY`) requires a bearer token. The server listens on localhost
  unless `--host` says otherwise.

Requests are served one at a time unless `--parallel` is given.

## Performance

Neutrino-2 (Fermion Research) on an RTX 5080 (16 GB), Vulkan, Windows 11, from `neutrino bench`:

| Prompt | Prefill | Decode |
| ---: | ---: | ---: |
| 1,024 | 654 tok/s | 75 tok/s |
| 4,096 | 566 tok/s | 77 tok/s |
| 16,384 | 447 tok/s | 72 tok/s |

### Speculative decoding

Replies are generated with Fermion's speculative decoding head
([Neutrino-2-Draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft)), which `download` puts
in `models/Neutrino-2/draft`. It proposes up to 5 tokens that the model then checks in one pass, and
stops early when it is unsure. `--no-draft` turns it off; `bench` always measures plain decoding.

Greedy chat replies of up to 500 tokens, same machine:

| Prompt | Plain | Speculative |
| --- | ---: | ---: |
| JSON list | 76 tok/s | 133 tok/s |
| Arithmetic word problem | 76 tok/s | 121 tok/s |
| Python class | 75 tok/s | 119 tok/s |
| Technical explanation | 76 tok/s | 93 tok/s |
| Short story | 79 tok/s | 84 tok/s |

With a 14,000-token prompt the gain was smaller: 70 tok/s became 74 to 86.

It is off on integrated GPUs, where a longer pass costs almost as much as separate ones. Drafts are
single chains. A tree of alternatives would not pay here: over 1,436 drafted positions the head's
second choice was right 7% of the time, and an extra row costs 0.4 of a token.

The output does not change, whatever the sampling settings: every token is sampled from the model's
own logits, and a pass over a few tokens gives bit-identical logits to separate steps. `neutrino
check-batches <text file>` verifies the latter on your GPU.

### Memory: `--kv int8`

Keys and values are stored in 16 bits by default. `--kv int8` stores 8, with a scale per head and
token. At the default 32K context the GPU buffers shrink from 6.7 to 5.9 GB; speed is the same.

| Perplexity over 1,000 tokens | f16 | int8 |
| --- | ---: | ---: |
| from the start of a text | 3.742 | 3.757 |
| after 9,000 tokens of context | 1.369 | 1.367 |

### Several requests at once: `--parallel`

`--parallel 4` generates up to four replies in the same passes. Eight explanations took 9.7 s instead
of 15.2 s, or 139 instead of 89 tok/s in total, both with drafting. Each request still gets exactly the reply
it would get alone. Prompts are processed one at a time, between the passes of running replies.

Every parallel request has its own cache of `--ctx` tokens: four take 11.9 GB in 16 bits and 8.6 GB
with `--kv int8`. If that exceeds the free GPU memory, everything becomes much slower.

### Other GPUs

An AMD Radeon integrated GPU (Vulkan) manages 9 tok/s prefill and 2.4 tok/s decode.

## Validation

`src/reference.rs` is a separate CPU implementation that shares only the weight reader and decoders
with the GPU path. On a 19-token prompt, next-token logits compare as follows:

| GPU path | KL to the CPU reference | Top 5 |
| --- | ---: | --- |
| Vulkan, whole prompt | 2.7e-6 | same |
| Vulkan, token by token | 1.1e-7 | same |
| DX12, whole prompt | 2.9e-5 | same |
| DX12, token by token | 3.2e-6 | same |
| AMD integrated GPU, Vulkan and DX12, whole prompt | 3.0e-5 | same |
| Linux, Mesa's software Vulkan driver, whole prompt | 2.7e-6 | same |
| Vulkan, 8-bit KV cache, whole prompt | 5.7e-5 | same |

On a 9,100-token prompt, past the 1,024-token window, the GPU gives identical logits with two
cache sizes, and KL 1.6e-6 when the last 100 tokens are decoded singly. These compare the GPU paths
with each other; the CPU reference is too slow for that length. The engine has not been compared
with Fermion's own runtime.

The draft head has its own CPU reference (`reference --draft N`); over 6 drafted tokens the GPU
stays within KL 2.4e-5 on Vulkan and 7.0e-5 on DX12, with the same top 5. Replies with and without
the head were identical in 15 comparisons: greedy, seeded sampling, penalties, stop strings, a
thinking budget, regenerated turns and a 14,000-token prompt. Sixteen requests of similar variety
gave identical replies one by one and four at a time.

```sh
cargo test --release
python scripts/test_api.py http://127.0.0.1:8080    # against a running server
```

## Limitations

- Tested with the model on Windows (NVIDIA and AMD, Vulkan and DX12) and on Linux with a software
  Vulkan driver only. macOS/Metal and Intel GPUs have not been run with the model; CI builds the
  engine and compiles its kernels on Linux, macOS and Windows.
- Text only, like the model.

## Licence

The model is under the Fermion Community License 1.1, downloaded with the weights as `LICENSE.md`
and `NOTICE`; the same licence covers the speculative decoding head. Read it before using the model at work: larger organisations need a commercial
licence, eligible ones must register commercial use, and products must display "Powered by
Neutrino, Fermion Research". The weights are not part of this repository.
