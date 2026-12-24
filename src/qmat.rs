//! WGSL generator for the quantised matrix products.
//!
//! All formats store 32 rows interleaved ("row block"). A workgroup handles one row block with
//! 128 threads: 32 rows x 4 column partitions. Each thread decodes its row 64 columns (one
//! "unit") at a time and multiplies it with either one input vector (decode and short chunks) or
//! up to `BATCH` vectors (prefill), so a weight is decoded once per batch. The two sum in a
//! different order, so their results differ by rounding; decoding always uses the first.
//!
//! `x` must already be rotated into the basis the matrix is stored in (`shaders/rot.wgsl`).

use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fmt {
    Nf4,
    Nf3,
    /// A layer's q, gate, rel, k and v projections back to back: NF4, with k and v optionally NF5.
    AttnIn,
    /// Trellis-coded output head, 2 bits per weight.
    Head,
    /// Trellis-coded experts, 1 to 2 bits per weight, chosen per expert.
    Expert,
}

/// Input vectors per workgroup in the batched kernels.
pub const BATCH: u32 = 16;
/// Rows of the `AttnIn` matrices and where each one starts in the output row.
pub const ATTN_IN_ROWS: u32 = 8576;
pub const GATE_OFF: u32 = 3072;
pub const REL_OFF: u32 = 6144;
pub const KV_OFF: u32 = 6528;
/// Width of the per-token row of small dense products (see `shaders/attn_in.wgsl`).
pub const SMALL: u32 = 120;
/// Row blocks of an expert matrix (gate+up and down both have 2304 rows).
pub const EXPERT_BLOCKS: u32 = 72;

/// The state of step `s` (16-bit window ending at bit `(s + 1) * r`) from `prev` and `w0..w3`.
fn window(r: u32, s: u32) -> String {
    let e = (s + 1) * r;
    if e < 16 {
        return format!("(prev << {e}u) | (w0 >> {}u)", 32 - e);
    }
    let (w, o) = ((e - 16) / 32, (e - 16) % 32);
    if o <= 16 { format!("w{w} >> {}u", 16 - o) } else { format!("(w{w} << {}u) | (w{} >> {}u)", o - 16, w + 1, 48 - o) }
}

/// Statements that load the words of one row of a trellis chunk at word offset `b`.
fn chunk_words(r: u32) -> &'static str {
    match r {
        4 => "w0 = pay[b + 2u * lane]; w1 = pay[b + 2u * lane + 1u];",
        5 => "w0 = pay[b + 2u * lane]; w1 = pay[b + 2u * lane + 1u]; w2 = half_at(b + 64u) << 16u;",
        6 => "w0 = pay[b + 2u * lane]; w1 = pay[b + 2u * lane + 1u]; w2 = pay[b + 64u + lane];",
        7 => "w0 = pay[b + 2u * lane]; w1 = pay[b + 2u * lane + 1u]; w2 = pay[b + 64u + lane]; w3 = half_at(b + 96u) << 16u;",
        _ => "w0 = pay[b + 4u * lane]; w1 = pay[b + 4u * lane + 1u]; w2 = pay[b + 4u * lane + 2u]; w3 = pay[b + 4u * lane + 3u];",
    }
}

/// The last 16 bits of the chunk at word offset `b`.
fn chunk_tail(r: u32) -> &'static str {
    match r {
        4 => "pay[b + 2u * lane + 1u] & 0xffffu",
        5 => "half_at(b + 64u)",
        6 => "pay[b + 64u + lane] & 0xffffu",
        7 => "half_at(b + 96u)",
        _ => "pay[b + 4u * lane + 3u] & 0xffffu",
    }
}

fn trellis_unit(rates: &[u32]) -> String {
    let mut s = String::from("let tile = base + (rb * tiles + u / 9u) * 144u * rate;\nlet c = u % 9u;\nvar b = tile + c * 16u * rate;\nvar w0 = 0u; var w1 = 0u; var w2 = 0u; var w3 = 0u;\n");
    s += "if (c == 0u || u == u0) {\n  b = tile + ((c + 8u) % 9u) * 16u * rate;\n  switch (rate) {\n";
    let label = |i: usize, r: u32| if i + 1 == rates.len() { "default".to_string() } else { format!("case {r}u") };
    for (i, &r) in rates.iter().enumerate() {
        writeln!(s, "    {}: {{ prev = {}; }}", label(i, r), chunk_tail(r)).unwrap();
    }
    s += "  }\n  b = tile + c * 16u * rate;\n}\nswitch (rate) {\n";
    for (i, &r) in rates.iter().enumerate() {
        writeln!(s, "  {}: {{\n    {}", label(i, r), chunk_words(r)).unwrap();
        for st in 0..16 {
            writeln!(s, "    w[{st}] = trellis(({}) & 0xffffu);", window(r, st)).unwrap();
        }
        writeln!(s, "    prev = {};\n  }}", chunk_tail(r)).unwrap();
    }
    s + "}\n"
}

const TRELLIS_FN: &str = "
// Hash the 16-bit state and look up four f16 weights. `lut` is the 1024-entry codebook expanded by
// its four cyclic permutations (`codec::trellis_lut`); bits 10..13 of the hash flip the signs.
fn trellis(st: u32) -> vec4<f32> {
    var s = (((st >> 8u) ^ st) * 0x88B5u) & 0xffffu;
    s = ((s >> 7u) ^ s) * 0xDB2Du;
    let t = ((s & 0xffffu) >> 9u) ^ s;
    let l = lut[(t & 1023u) | ((t >> 4u) & 0xC00u)];
    return vec4<f32>(unpack2x16float(l.x ^ (((s << 5u) & 0x8000u) | ((s << 20u) & 0x80000000u))),
                     unpack2x16float(l.y ^ (((s << 3u) & 0x8000u) | ((s << 18u) & 0x80000000u))));
}
fn half_at(b: u32) -> u32 { return (pay[b + lane / 2u] >> (16u * (lane & 1u))) & 0xffffu; }
";

/// One unit of a normal-float format with `bits` per weight. `rb` indexes row blocks from word
/// `pay0` of the payload and entry `sc0` of the scales.
fn nf_unit(bits: u32, rb: &str, pay0: &str, sc0: &str) -> String {
    let mut s = format!("let n = {rb};\n");
    match bits {
        4 => {
            s += &format!("let b = {pay0} + (n * units + u) * 256u + lane * 4u;\nsc = f16_at({sc0} + (n * (units / 2u) + u / 2u) * 32u + lane);\n");
            for i in 0..16 {
                if i % 2 == 0 {
                    writeln!(s, "let v{} = pay[b + {}u];", i / 2, i / 8 * 128 + i / 2 % 4).unwrap();
                }
                writeln!(s, "w[{i}] = vec4<f32>(nf4[(v{0} >> {1}u) & 0xffu], nf4[(v{0} >> {2}u) & 0xffu]) * sc;", i / 2, i % 2 * 16, i % 2 * 16 + 8).unwrap();
            }
        }
        _ => {
            let nf5 = bits == 5;
            s += &if nf5 {
                format!("let b = {pay0} + (n * units + u) * 320u; let h = b + 256u + lane * 2u; let lo = b + lane * 4u;\nsc = f16_at({sc0} + (n * units + u) * 32u + lane);\n")
            } else {
                format!("let b = {pay0} + (n * (units / 2u) + u / 2u) * 384u; let h = b + 256u + lane * 4u + (u & 1u) * 2u; let lo = b + (u & 1u) * 128u + lane * 4u;\nsc = f16_at({sc0} + (n * (units / 2u) + u / 2u) * 32u + lane);\n")
            };
            s += "let h0 = pay[h]; let h1 = pay[h + 1u];\n";
            let (per, bits) = if nf5 { (2, 4) } else { (4, 2) };
            for i in 0..16 {
                if i % per == 0 {
                    let off = if nf5 { i / 8 * 128 + i / 2 % 4 } else { i / 4 };
                    writeln!(s, "let v{} = pay[lo + {off}u];", i / per).unwrap();
                }
                let code = |j: u32| {
                    let sh = i % per * 4 * bits + j * bits;
                    format!("lut[((v{} >> {sh}u) & {}u) | (((h{} >> {}u) & 1u) << {bits}u)]", i / per, (1 << bits) - 1, i / 8, i % 8 * 4 + j)
                };
                writeln!(s, "w[{i}] = vec4<f32>({}, {}, {}, {}) * sc;", code(0), code(1), code(2), code(3)).unwrap();
            }
        }
    }
    s
}

/// WGSL source of one kernel; `batched` multiplies up to `BATCH` input rows per workgroup.
pub fn shader(fmt: Fmt, batched: bool) -> String {
    let expert = fmt == Fmt::Expert;
    let trellis = matches!(fmt, Fmt::Expert | Fmt::Head);
    let lora = matches!(fmt, Fmt::Nf4 | Fmt::AttnIn);
    let mut s = String::from(
        "// cols: input width; blocks: row blocks; t: input rows; strides in floats.
// Experts: `side` 0 = gate+up (inputs shared by a token's experts), 1 = down; `per_tok` experts per token.
// AttnIn: `side` 1 = k and v are NF5; `per_tok` inputs per token (1 shared, or q, k, v).
struct Params { cols: u32, blocks: u32, t: u32, x_stride: u32, y_stride: u32, y_off: u32, lora: u32, side: u32, per_tok: u32, z_stride: u32, z_off: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pay: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<u32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
",
    );
    s += if lora {
        "@group(0) @binding(4) var<storage, read> nf4: array<vec2<f32>>;\n"
    } else if trellis {
        "@group(0) @binding(4) var<storage, read> lut: array<vec2<u32>>;\n"
    } else {
        "@group(0) @binding(4) var<storage, read> lut: array<f32>;\n"
    };
    if lora {
        s += "@group(0) @binding(6) var<storage, read> la: array<u32>;\n@group(0) @binding(7) var<storage, read> lz: array<f32>;\n";
    }
    if fmt == Fmt::AttnIn {
        s += "@group(0) @binding(8) var<storage, read> lut: array<f32>;\n";
    }
    if expert {
        s += "@group(0) @binding(6) var<storage, read> layout_of: array<vec4<u32>>;\n";
        s += if batched {
            "@group(0) @binding(7) var<storage, read> jobs: array<vec4<u32>>;\n@group(0) @binding(8) var<storage, read> sorted: array<u32>;\n"
        } else {
            "@group(0) @binding(7) var<storage, read> route: array<vec2<u32>>;\n"
        };
    }
    // column partitions: more threads per row when each does little work
    let parts = if batched { 4 } else { 8 };
    let threads = 32 * parts;
    let m = if batched { BATCH } else { 1 };
    writeln!(s, "const M: u32 = {m}u;\nvar<workgroup> red: array<f32, {}>;", threads * m).unwrap();
    if batched {
        s += "var<workgroup> rows: array<u32, 16>;\n";
    }
    s += "var<private> lane: u32;\nfn f16_at(i: u32) -> f32 { let v = unpack2x16float(scales[i >> 1u]); return select(v.x, v.y, (i & 1u) != 0u); }\n";
    if trellis {
        s += TRELLIS_FN;
    }
    write!(s, "
@compute @workgroup_size({threads})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{
    let wg = linear_wg(wid, nwg);
    lane = lid & 31u;
    let part = lid >> 5u;
").unwrap();
    // which rows to multiply: `rb`, `cnt`, and per batch slot the input / output row
    s += match (expert, batched) {
        (false, false) => "    let rb = wg % p.blocks; let y_row = wg / p.blocks; let x_row = y_row;\n    if (y_row >= p.t) { return; }\n",
        (false, true) => {
            "    let rb = wg % p.blocks; let first = wg / p.blocks * M;\n    if (first >= p.t) { return; }\n    let cnt = min(M, p.t - first);\n    if (lid < M) { rows[lid] = first + lid; }\n    workgroupBarrier();\n"
        }
        (true, false) => {
            "    let rb = wg % p.blocks; let job = wg / p.blocks;\n    if (job >= p.t * p.per_tok) { return; }\n    let e = route[job].x;\n    let y_row = job; let x_row = select(job, job / p.per_tok, p.side == 0u);\n"
        }
        (true, true) => {
            "    let rb = wg % p.blocks; let job = jobs[wg / p.blocks];\n    let e = job.x; let cnt = job.z;\n    if (lid < M) { rows[lid] = 0u; if (lid < cnt) { rows[lid] = sorted[job.y + lid]; } }\n    workgroupBarrier();\n"
        }
    };
    writeln!(s, "    let units = p.cols / 64u;\n    let u0 = part * units / {parts}u;\n    let u1 = (part + 1u) * units / {parts}u;").unwrap();
    if fmt == Fmt::AttnIn {
        s += "    let role = select(select(0u, 1u, rb >= 204u), 2u, rb >= 236u) * (p.per_tok / 3u);\n";
        if !batched {
            s = s.replace("let x_row = y_row;", "");
            s += "    let x_row = y_row * p.per_tok + role;\n";
        }
    }
    if trellis {
        s += "    let tiles = units / 9u;\n    var prev = 0u;\n";
        s += if expert {
            "    let lay = layout_of[e];\n    let rate = select(lay.y, lay.x, p.side == 0u);\n    let base = select(lay.w, lay.z, p.side == 0u) / 4u;\n    let gain = f16_at(e * p.blocks * 32u + rb * 32u + lane) * (8.0 / 9.0);\n"
        } else {
            "    let rate = 8u;\n    let base = 0u;\n    let gain = f16_at(rb * 32u + lane) * (8.0 / 9.0);\n"
        };
    } else {
        s += "    var sc = 0.0;\n    let gain = 1.0;\n";
    }
    s += if batched {
        "    for (var m = 0u; m < M; m++) { red[m * 128u + lid] = 0.0; }\n"
    } else {
        "    var acc = 0.0;\n    let xb = x_row * p.x_stride / 4u;\n"
    };
    s += "    for (var u = u0; u < u1; u++) {\n        var w: array<vec4<f32>, 16>;\n";
    s += &match fmt {
        Fmt::Expert => trellis_unit(&[4, 5, 6, 7, 8]),
        Fmt::Head => trellis_unit(&[8]),
        Fmt::Nf4 => nf_unit(4, "rb", "0u", "0u"),
        Fmt::Nf3 => nf_unit(3, "rb", "0u", "0u"),
        Fmt::AttnIn => format!(
            "if (p.side != 0u && rb >= 204u) {{\n{}}} else {{\n{}}}\n",
            nf_unit(5, "rb - 204u", "1880064u", "117504u"),
            nf_unit(4, "rb", "0u", "0u")
        ),
    };
    if batched {
        s += "        for (var m = 0u; m < cnt; m++) {\n";
        s += if expert {
            "            let xb = select(rows[m], rows[m] / p.per_tok, p.side == 0u) * p.x_stride / 4u + u * 16u;\n"
        } else if fmt == Fmt::AttnIn {
            "            let xb = (rows[m] * p.per_tok + role) * p.x_stride / 4u + u * 16u;\n"
        } else {
            "            let xb = rows[m] * p.x_stride / 4u + u * 16u;\n"
        };
        let dots: Vec<String> = (0..16).map(|i| format!("dot(w[{i}], x[xb + {i}u])")).collect();
        writeln!(s, "            red[m * 128u + lid] += {};\n        }}", dots.join(" + ")).unwrap();
    } else {
        for i in 0..16 {
            writeln!(s, "        acc += dot(w[{i}], x[xb + u * 16u + {i}u]);").unwrap();
        }
    }
    s += "    }\n";
    if !batched {
        s += "    red[lid] = acc;\n";
    }
    let (open, close, slot, yrow) = if batched { ("    for (var m = 0u; m < cnt; m++) {\n", "    }\n", "m * 128u + ", "rows[m]") } else { ("", "", "", "y_row") };
    if lora {
        // low-rank correction: row . A[row, 8 * part ..] z, added to this thread's partial sum
        write!(
            s,
            "    if (p.lora != 0u{}) {{\n{open}        var a = 0.0;\n        for (var j = 0u; j < {lp}u; j++) {{\n            let v = unpack2x16float(la[(rb * 32u + lane) * 16u + part * {lp}u + j]);\n            let zb = {yrow} * p.z_stride + p.z_off + (part * {lp}u + j) * 2u;\n            a += v.x * lz[zb] + v.y * lz[zb + 1u];\n        }}\n        red[{slot}lid] += a;\n{close}    }}\n",
            if fmt == Fmt::AttnIn { " && rb < 96u" } else { "" },
            lp = 16 / parts
        )
        .unwrap();
    }
    write!(
        s,
        "    workgroupBarrier();\n    if (part == 0u) {{\n{open}        let i = {slot}lane;\n        y[{yrow} * p.y_stride + p.y_off + rb * 32u + lane] = ({sum}) * gain;\n{close}    }}\n}}\n",
        sum = (0..parts).map(|k| format!("red[i + {}u]", 32 * k)).collect::<Vec<_>>().join(" + ")
    )
    .unwrap();
    s
}
