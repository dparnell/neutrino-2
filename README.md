# neutrino

An inference engine for [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2), written in
Rust on [wgpu](https://wgpu.rs). It has a terminal chat, a web UI and an OpenAI-compatible API, and
needs no Python or CUDA.

**Powered by Neutrino, Fermion Research.**

Neutrino-2 is a text-only looped mixture-of-experts model derived from Inkling-2-Mini: 24 weight
layers, 13 of which run three times, compressed to 4.84 GB. The engine reads Fermion's weights file
directly and decodes it inside the shaders. See [docs/FORMAT.md](docs/FORMAT.md) for the format.

## Quick start

```sh
cargo build --release
target/release/neutrino download     # 4.9 GB into models/Neutrino-2
target/release/neutrino chat         # terminal chat
target/release/neutrino serve        # web UI and API on http://127.0.0.1:8080
```

`serve --download` and `chat --download` fetch missing weights first. The default 32K context takes
about 6.7 GB of GPU memory; `--ctx` changes it.

| Command | Purpose |
| --- | --- |
| `chat` | terminal chat (`/reset`, `/effort <level>`, `/quit`) |
| `serve` | API, web UI at `/`, performance dashboard at `/dashboard`; `--tui` adds a terminal dashboard |
| `bench` | prefill and decode speed (`--profile` times each kernel) |
| `devices` | list GPU adapters, to choose one with `--adapter N` |
| `logits`, `reference`, `compare`, `template` | validation tools |

`WGPU_BACKEND` (`vulkan`, `dx12`, `metal`) selects the backend.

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
- A conversation that extends the previous request reuses its cached prefix.
- `--api-key` (or `NEUTRINO_API_KEY`) requires a bearer token. The server listens on localhost
  unless `--host` says otherwise.

Requests are served one at a time. `n > 1`, `logprobs` and structured output are not supported.

## Performance

Neutrino-2 (Fermion Research) on an RTX 5080, Vulkan, Windows 11, from `neutrino bench`:

| Prompt | Prefill | Decode |
| ---: | ---: | ---: |
| 1,024 | 654 tok/s | 75 tok/s |
| 4,096 | 566 tok/s | 77 tok/s |
| 16,384 | 447 tok/s | 72 tok/s |

## Validation

`src/reference.rs` is a separate CPU implementation that shares only the weight reader and decoders
with the GPU path. On a 19-token prompt, next-token logits compare as follows:

| GPU path | KL to the CPU reference | Top 5 |
| --- | ---: | --- |
| Vulkan, whole prompt | 2.7e-6 | same |
| Vulkan, token by token | 1.1e-7 | same |
| DX12, whole prompt | 2.9e-5 | same |
| DX12, token by token | 3.2e-6 | same |

On a 9,100-token prompt, past the 1,024-token window, the GPU gives identical logits with two
cache sizes, and KL 1.6e-6 when the last 100 tokens are decoded singly. These compare the GPU paths
with each other; the CPU reference is too slow for that length. The engine has not been compared
with Fermion's own runtime.

```sh
cargo test --release
python scripts/test_api.py http://127.0.0.1:8080    # against a running server
```

## Limitations

- Tested on Windows with an NVIDIA GPU (Vulkan and DX12). Linux, macOS/Metal and other GPUs should
  work through wgpu but are untested.
- The checkpoint's speculative decoding head and a quantised KV cache are not implemented.

## Licence

The model is under the Fermion Community License 1.1, downloaded with the weights as `LICENSE.md`
and `NOTICE`. Read it before using the model at work: larger organisations need a commercial
licence, eligible ones must register commercial use, and products must display "Powered by
Neutrino, Fermion Research". The weights are not part of this repository.
