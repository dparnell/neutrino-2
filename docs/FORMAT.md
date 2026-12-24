# The `neutrino-2-mac.weights` format

This describes the container that Fermion Research publishes as `neutrino-2-mac.weights`
(`fermion_v51_mac_v1`), as read by `src/weights.rs`, `src/codec.rs` (CPU) and `src/qmat.rs` (GPU).

It was worked out from the file itself and from the Metal kernels in the Apache-2.0 licensed
`fermion-research` Python package, and checked by decoding every kind of tensor and comparing it with
the original Inkling-2-Mini weights. It is not official documentation.

## Container

| Bytes | Contents |
| --- | --- |
| 0..8 | `FV51MAC1` |
| 8..16 | header length, u64 little endian |
| 16.. | JSON header, then the tensors |

The header holds `config` (the full model configuration; the repository's `config.json` is a stub),
`attn_bits`, `head_meta`, `embed_meta` and `entries`. An entry has a `name`, an absolute `offset`,
`nbytes`, a NumPy `dtype` and a `shape`. Everything is little endian.

## Rotated inputs

Quantised matrices are stored in a rotated input basis, which spreads outliers. A matrix `W` is stored
as `W R^T`, so its input has to be rotated first:

    R x = (Q kron H_n / sqrt(n)) (sg * x)

`sg` is a sign (or scale) vector, `x` is split into `k` blocks of `n`, `Q` is a `k x k` orthogonal
matrix that mixes the blocks, and `H_n` is the Walsh-Hadamard matrix (fast transform, natural order).

| Input width | k x n | Tensors |
| --- | --- | --- |
| 2304 (hidden) | 9 x 256 | `Lxx.{sg,Q}.attn_in`, `Lxx.{sg,Q}.gu`, `head.{sg,Q}`, `embed.{sg,Q}` |
| 3072 (attention output) | 3 x 1024 | `Lxx.{sg,Q}.o_in` |
| 1152 (expert activations) | 9 x 128 | `Lxx.{sg,Q}.dn` |

`attn_in` serves the q, k, v, output-gate (`og`) and relative-position (`rel`) projections. The router,
sink projection, message gates and dynamic conv taps are not quantised and take the unrotated input.

## Row blocks

Matrices are cut into blocks of 32 rows whose data is interleaved, so that 32 lanes read adjacent words.

### NF4, groups of 128 columns

Payload order: row block, group, 32-column quarter, row, four u32. Each u32 holds eight 4-bit codes, low
nibble first. A weight is `NF4[code] * sc[(block * groups + group) * 32 + row]`, scales in f16. Used for
most attention matrices and head tier 1.

### NF5, groups of 64 columns

1280 bytes per block and group: low nibbles of columns 0..31 (32 rows x 16 bytes), low nibbles of columns
32..63, then a plane of high bits (32 rows x 8 bytes, bit `i` for column `i`). Used for k and v in the
looped layers 6 to 17.

### NF3, groups of 128 columns

1536 bytes per block and group: the low two bits of columns 0..63 (32 rows x 16 bytes), of columns
64..127, then the high bits (32 rows x 16 bytes). Used for head tier 2.

The code tables are in `src/codec.rs`.

### Trellis code

Four weights take `r` bits, `r` from 4 to 8, so 1 to 2 bits per weight. A row is cut into tiles of 576
columns (144 steps). The state at a step is the 16-bit window of the tile's MSB-first bit stream that ends
with that step's bits; the stream is circular, so the first windows wrap around to the tile's last bits.

A state is hashed to a codebook entry (all in 16-bit arithmetic):

    s ^= s >> 8;  s *= 0x88B5;  s ^= s >> 7;  s *= 0xDB2D;  t = s ^ (s >> 9)

There are two equivalent codebooks. The large one (`*_cb128k`, 16384 x 4 f16) is indexed with
`(t & 0xfff) | (t >> 14) << 12`, and then bits 12 and 13 of `s` negate the third and fourth value. The small
one (`*_lut_i8`, 1024 x 4 i8, in units of 1/32) is indexed with `t & 1023`; the four values are rotated
left by `t >> 14` places and bits 10 to 13 of `s` negate them. The engine uses the small one on the GPU
and the large one in the CPU reference. A row is finally scaled by `8/9 * al[row]`.

In row-block matrices a tile is stored as nine chunks of 16 steps, `64 r` bytes each. A chunk holds the
row's `16 r` bits as words, most significant bit first, in planes over the 32 rows:

| r | Planes |
| --- | --- |
| 4 | 2 x u32 |
| 5 | 2 x u32, then u16 |
| 6 | 2 x u32, then u32 |
| 7 | 2 x u32, then u32, then u16 |
| 8 | 4 x u32 |

## Tensors

**Attention**, `Lxx.attn.{q,k,v,o,og,rel}`: `pay` and `sc`. The q and o matrices of layers 6 to 17 also have
a low-rank correction `eora_A` `[rows, 32]`, `eora_B` `[32, cols]`; `A (B x)` is added, with `x` unrotated.

**Experts**, `Lxx.moe`: `gu_pay` (2304 rows: 1152 gate, then 1152 up) and `dn_pay` (2304 rows of 1152
columns), trellis coded with a rate per expert. `meta` is `[128, 4]` u32: gu rate, dn rate, gu byte offset, dn
byte offset. `gu_al` and `dn_al` are the row scales. Codebook `exp_*`. `router_bias` `[24, 128]` is added to
the sigmoid scores for ranking only.

**Head**: rows are sorted by token frequency into four tiers of 32768 (NF4), 65536 (NF3), 101696 (trellis,
r = 8, `vocab_*`) and 58 rows (f16, unrotated input). `head.inv_perm[token]` is the token's row.

**Embedding**: `embed.tier_of_tok` and `embed.row_of_tok` locate a token. Tier 0 is NF4 (nibbles low first),
tier 1 NF3 (3-bit codes, least significant bit first), both with one scale per 128 columns; tier 2 is trellis
coded with r = 7, byte-packed, 4 x 126 bytes per row; tier 3 is raw f32. Tiers 0 to 2 are stored rotated by
`embed.{sg,Q}` and need the inverse.

**Everything else** is stored plain under `side.*`: norms, routers, short convolutions, sinks, message gates,
and the attention-residual queries (`side.message_input.query` is `[loop layer][q, k, v, mlp][2304]`).

## The draft head: `neutrino-2-draft-mac-v4.weights`

A three-layer transformer (hidden 2304, 24 heads, 8 KV heads of 128, MLP 9216) that proposes tokens from
hidden states of the main model. The container is the same, with magic `FEAG3M01`. All matrices are NF4 with
groups of 128 as above, **without** input rotation. Below, `rms(x) w` is `x / sqrt(mean(x^2) + 1e-6) * w`.

**Taps.** Four hidden states per position: the output of layer applications 17, 29 and 41 (the ends of the three
loop passes) and the final normalised state. `fuse_ch_weight` `[set][tap][2304]` mixes them per channel:

    fused(set) = rms( sum_j rms(tap_j) tap_norm.j * fuse_ch_weight[set][j] ) norm

Sets 0 to 2 with `E{l}.dflare_norm` feed the context keys and values of layer `l`; set 3 with
`input_dflare_norm` feeds the first input.

**Input.** To propose the token after `anchor`, which is at position `L` and not yet run by the main model
(`emb` is the main model's normalised embedding):

    step 0:  h = emb(anchor)     + step_bias + gate_tgt * fused(3) at position L - 1
    step k:  h = emb(last draft) + step_bias + gate_rec * rms(h_out of step k - 1) rec_norm

**Layer.** Pre-norm attention and SwiGLU (`up * silu(gate)`), with `in_norm` and `post_norm`. Queries and keys
are RMS-normalised per head (`q_norm`, `k_norm`, 128 values shared by the heads), then rotated by position with
theta 1e6, pairing channel `i` with `i + 64`. Step `k` is at position `L + k`. It attends to

- context positions `max(0, L - window) .. L`, window 1024, 8192 and 1024 by layer, with keys and values from
  `k_proj_ctx`, `v_proj_ctx` and `k_norm_ctx` applied to `fused(l)`;
- its own positions `L .. L + k`, from `k_proj`, `v_proj` and `k_norm`.

**Output.** `rms(h_out) norm.weight` goes through rows 0 to 32767 and the last 58 rows of the main model's head
(its first and last tier) and the same soft cap. `vocab_ids` maps these 32826 rows to token ids.

**Confidence**, the estimated chance that the main model agrees: with `x` the normalised output followed by the
top probability, the entropy in nats and the gap between the top two probabilities,
`sigmoid(conf.w2 . silu(conf.w0 x + conf.b0) + conf.b2)`.
