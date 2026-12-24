//! The Neutrino-2 looped text model on the GPU.
//!
//! * 24 weight layers; layers [core_start, core_end) run `num_passes` times. Later passes restart
//!   from the pre-loop state and receive "messages" from the previous pass through gated mixing.
//! * Every layer: block attention-residual input, attention (sliding or full), post-attention
//!   short conv, residual (or block start), block attention-residual MLP input, top-8 sigmoid MoE,
//!   post-MLP short conv, residual.
//! * Each layer *application* (48 of them) has its own KV cache and conv states, for every sequence.
//! * Quantised matrices are stored in a rotated basis, so their inputs go through `rot` first.
//! * Everything, including expert routing, stays on the GPU; the host only reads logits.

use crate::codec::{self, Embedding};
use crate::config::TextConfig;
use crate::draft::DraftHead;
use crate::gpu::{Buf, Gpu, HIST, K, Recorder, SHORT, Slice, Wg, grid};
use crate::qmat::{ATTN_IN_ROWS, BATCH, EXPERT_BLOCKS, Fmt, GATE_OFF, KV_OFF, REL_OFF, SMALL};
use crate::weights::Weights;
use anyhow::{Context, Result, bail};
use std::sync::Arc;

pub fn f32_bytes(v: &[f32]) -> &[u8] {
    bytemuck::cast_slice(v)
}

/// A dense f16 matrix [n, k].
pub struct Matrix {
    pub buf: Buf,
    pub n: u32,
    pub k: u32,
}

/// Rotation of the inputs of quantised matrices: `k` blocks of `n`.
pub struct Rot {
    pub sg: Buf,
    pub q: Buf,
}

/// A quantised matrix (inputs in the rotated basis) with an optional low-rank correction.
pub struct QMatrix {
    pub fmt: Fmt,
    pub pay: Buf,
    pub scales: Buf,
    pub cols: u32,
    pub rows: u32,
    /// Floats between output rows.
    pub y_stride: u32,
    pub lora: Option<Buf>, // A [rows, 32]; B is applied by the kernel that prepares the input
}

/// Consecutive tokens of one sequence in a forward pass.
#[derive(Clone, Copy)]
pub struct Part<'a> {
    pub seq: usize,
    pub pos: usize,
    pub tokens: &'a [u32],
}

/// Placement of a chunk. The kernels for short chunks look rows up in the row table; those for
/// long ones, which hold a single sequence, use `seq` and `pos0`.
#[derive(Clone, Copy)]
struct At {
    seq: u32,
    pos0: u32,
    /// Largest position + 1.
    end: u32,
}

/// Which rows of a forward pass to compute logits for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Want {
    Nothing,
    Last,
    /// Every row; at most `SHORT`.
    All,
}

/// Results of a forward pass for each wanted row.
pub struct Output {
    /// [rows][n_vocab], soft-capped.
    pub logits: Vec<f32>,
    /// [rows][4][D]: hidden states for the draft head (empty without one).
    pub taps: Vec<f32>,
}

struct Loader<'a> {
    w: &'a Weights,
    gpu: &'a Gpu,
}

impl Loader<'_> {
    fn raw(&self, name: &str) -> Result<Buf> {
        Ok(self.gpu.storage_init(name, self.w.get(name)?.data))
    }
    fn mat(&self, name: &str) -> Result<Matrix> {
        let t = self.w.get(name)?;
        Ok(Matrix { buf: self.gpu.storage_init(name, &t.to_f16_bytes()?), n: t.shape[0] as u32, k: t.shape[1] as u32 })
    }
    /// The rows of several tensors with equal width, as one f16 buffer. `None` inserts 32 zero rows.
    fn stack(&self, label: &str, names: &[Option<String>], width: usize) -> Result<Buf> {
        let mut bytes = Vec::new();
        for name in names {
            match name {
                Some(n) => bytes.extend(self.w.get(n)?.to_f16_bytes()?),
                None => bytes.resize(bytes.len() + 32 * width * 2, 0),
            }
        }
        Ok(self.gpu.storage_init(label, &bytes))
    }
    /// The raw bytes of several tensors back to back.
    fn join(&self, names: &[String]) -> Result<Buf> {
        let parts = names.iter().map(|n| Ok(self.w.get(n)?.data)).collect::<Result<Vec<_>>>()?;
        Ok(self.gpu.storage_init(&names[0], &parts.concat()))
    }
    /// Short-convolution taps as [channel][lag 0..4].
    fn taps(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.w.get(name)?;
        let v = t.to_f32()?;
        Ok(match t.shape {
            // conv1d layout: oldest input first
            [_, 1, 4] => v.chunks(4).flat_map(|c| [c[3], c[2], c[1], c[0]]).collect(),
            [4, c] => (0..c * 4).map(|i| v[i % 4 * c + i / 4]).collect(),
            s => bail!("{name}: unexpected shape {s:?}"),
        })
    }
    fn vec(&self, name: &str) -> Result<Buf> {
        Ok(self.gpu.storage_init(name, f32_bytes(&self.w.f32s(name)?)))
    }
    fn rot(&self, prefix: &str, suffix: &str) -> Result<Rot> {
        let (sg, q) = (format!("{prefix}sg{suffix}"), format!("{prefix}Q{suffix}"));
        // the kernels are compiled for these shapes (`gpu::row_shape`)
        let shape = (self.w.get(&q)?.shape[0], self.w.get(&sg)?.shape[0]);
        if ![(9, 2304), (3, 3072), (9, 1152)].contains(&shape) {
            bail!("{sg}: unsupported rotation shape {shape:?}");
        }
        Ok(Rot { sg: self.vec(&sg)?, q: self.vec(&q)? })
    }
}

/// One side (gate+up or down) of a layer's experts.
struct ExpertSide {
    pay: Buf,
    alpha: Buf,
    rot: Rot,
}

struct LayerW {
    full: bool,
    /// Distinct q, k, v input norms of full layers, else one repeated.
    in_norm: Buf,
    in_rot: Rot,
    in_dense: Buf, // sinks 24 | q low-rank B 32 | k taps 32 | v taps 32, rows of D
    proj: QMatrix, // q | gate | rel | k | v
    kv_bits: u64,
    clip_scales: Buf, // q 3072 | rel 384
    kv_taps: Buf,
    rel_profile: Buf,
    rel_extent: u32,
    window: u32,
    o_rot: Rot,
    o_dense: Buf,
    wo: QMatrix,
    attn_taps: Buf,
    mlp_norm: Buf,
    router_bias: Buf,
    router: Buf,
    gu: ExpertSide,
    dn: ExpertSide,
    expert_layout: Buf,
    mlp_taps: Buf,
    attn_q: Option<Buf>,
    n_attn_q: u32,
    mlp_q: Buf,
    /// Message gates of looped layers, stacked in the order q, k, v, mlp.
    gate_down: Option<Buf>, // [4][64][2D]
    gate_fg: Option<Buf>,   // [4][2D][64]
}

/// Per layer-application state: KV cache and the conv histories.
struct AppState {
    k: Buf,
    v: Buf,
    cap: u32,
    hkv: Buf,
    ha: Buf,
    hm: Buf,
}

/// Activation buffers for up to `tm` tokens.
struct Acts {
    cur: Buf,
    embedded: Buf,
    blocks: Buf, // [4][tm][D]
    prev: Buf,   // [2][tm][D]: previous pass block (layer core_end - block input) and output
    ares: Buf,   // [3][tm][D] sources of q, k, v
    msg: Buf,    // [4][tm][D]
    gate_z: Buf, // [t][4][64]
    gated: Buf,  // [4][tm][D]
    xr: Buf,     // [t][roles][D] normalised and rotated
    small: Buf,  // [t][SMALL]
    proj: Buf,   // [t][ATTN_IN_ROWS]
    ao: Buf,
    part: Buf,
    gor: Buf,
    lora: Buf,
    o: Buf,
    resid: Buf,
    m: Buf,
    xmr: Buf,
    rlog: Buf,
    route: Buf, // [t][k] (expert, weight)
    sorted: Buf,
    jobs: Buf,
    args: Buf,
    h: Buf,    // [assignment][2 I] gate and up activations
    actr: Buf, // [assignment][I] rotated activations
    y2: Buf,   // [assignment][D]
    mo: Buf,
    fin: Buf,
    finn: Buf,
    finr: Buf,
    rows: Buf,
    logits: Buf,
    logit_stage: Buf,
    dbg_stage: Buf,
}

/// The output head: four tiers of rows in frequency order.
pub struct Head {
    pub rot: Rot,
    pub t1: QMatrix,
    t2: QMatrix,
    t3: QMatrix,
    pub t0: Matrix,
    row_of: Buf,
}

/// Decode tables bound by the quantised kernels.
pub struct Tables {
    pub nf4: Buf, // byte -> two weights
    nf5: Buf,
    nf3: Buf,
    experts: Buf,
    vocab: Buf,
}

pub struct Model {
    pub cfg: TextConfig,
    w: Arc<Weights>,
    embedding: Embedding,
    layers: Vec<LayerW>,
    embed_norm: Buf,
    embed_norm_host: Vec<f32>,
    final_norm: Buf,
    final_q: Buf,
    msg_q: Buf, // [loop layers][4][D] (q, k, v, mlp)
    pub head: Head,
    pub tables: Tables,
    zeros: Buf,
    /// The speculative decoding head, if loaded.
    pub draft: Option<DraftHead>,
    apps: Vec<AppState>,
    acts: Acts,
    pub tm: usize,
    pub ctx: usize,
    pub n_vocab: usize,
    /// Debug: capture each layer application's output.
    pub dump: Option<Vec<Vec<f32>>>,
    /// Sequences whose state is kept.
    pub seqs: usize,
    /// (position, sequence, first row of the sequence, 0) of each row of the current pass.
    rows: Buf,
    /// For copies between sequences: large enough for one sequence's part of any cache.
    copy: Option<Buf>,
    /// Conv histories copied at `snap_pos` (KV caches are position-addressed and need no copy).
    snap: Buf,
    /// Hidden states read by the draft head: [3][tm][D].
    taps: Buf,
    pub snap_pos: Vec<Option<usize>>,
    rewind_window: usize,
}

pub struct ModelOptions {
    /// Sequences to keep state for.
    pub seqs: usize,
    pub ctx: usize,
    pub chunk: usize,
    pub rewind_slack: usize,
}

pub const D: usize = 2304;
/// Workgroups per head in single-token attention (`gate_rot.wgsl` merges at most 16).
const MAX_SPLITS: u32 = 16;
/// Largest prefill chunk: keeps the expert dispatch below 65535 workgroups.
pub const MAX_CHUNK: usize = 1024;
/// Layer applications per submission while prefilling (OS watchdogs reset long submissions).
const APPS_PER_SUBMIT: usize = 6;

/// y[y_off..] = W x[x_off..] for one row (dense f16 weights).
pub fn gemv(gpu: &mut Gpu, rec: &mut Recorder, w: &Matrix, x: &Buf, x_off: u32, y: &Buf, y_off: u32) {
    gpu.dispatch(rec, K::Gemv, &[w.k, w.n, x_off, y_off], &[x.all(), w.buf.all(), y.all()], grid(w.n.div_ceil(4)));
}

impl Model {
    pub fn app_count(cfg: &TextConfig) -> usize {
        let lc = &cfg.loop_config;
        cfg.num_hidden_layers + (lc.num_passes - 1) * (lc.core_end - lc.core_start)
    }

    fn app_index(&self, layer: usize, pass: usize) -> usize {
        let lc = &self.cfg.loop_config;
        if pass == 0 { layer } else { self.cfg.num_hidden_layers + (pass - 1) * (lc.core_end - lc.core_start) + layer - lc.core_start }
    }

    pub fn load(gpu: &Gpu, w: Arc<Weights>, cfg: &TextConfig, opts: &ModelOptions) -> Result<Self> {
        if cfg.hidden_size != D || cfg.head_dim != 128 || cfg.swa_head_dim() != 128 || cfg.d_rel != 16 || cfg.sconv_kernel_size != 4 {
            bail!("unsupported model geometry (expects hidden 2304, head_dim 128, d_rel 16, sconv 4)");
        }
        if cfg.intermediate_size != 1152 || cfg.n_routed_experts != 128 || cfg.num_attention_heads != 24 || cfg.num_key_value_heads != 8 {
            bail!("unsupported model geometry (expects 24 heads, 8 KV heads and 128 experts of width 1152)");
        }
        if opts.chunk == 0 || opts.chunk > MAX_CHUNK {
            bail!("the prefill chunk must be between 1 and {MAX_CHUNK} tokens");
        }
        let ld = Loader { w: &w, gpu };
        let biggest = (0..cfg.num_hidden_layers).map(|l| w.get(&format!("L{l:02}.moe.gu_pay")).map(|t| t.data.len() as u64)).collect::<Result<Vec<_>>>()?;
        let need = biggest.into_iter().max().unwrap_or(0);
        if need > gpu.max_binding() {
            bail!("this GPU binds at most {} MB per buffer; the experts need {} MB", gpu.max_binding() >> 20, need.div_ceil(1 << 20));
        }
        let lc = &cfg.loop_config;
        let bias = w.f32s("router_bias")?;
        let ne = cfg.n_routed_experts;
        let mut layers = Vec::new();
        let t0 = std::time::Instant::now();
        for l in 0..cfg.num_hidden_layers {
            let p = format!("side.layers.{l}.");
            let full = !cfg.is_local(l);
            let a = format!("{p}self_attn.");
            let conv = if full { "static_weight" } else { "conv1d.weight" };
            let kv_taps = [ld.taps(&format!("{a}k_proj.sconv.{conv}"))?, ld.taps(&format!("{a}v_proj.sconv.{conv}"))?].concat();
            let norms = ["q_", "k_", "v_"].map(|n| w.f32s(&format!("{p}{}input_layernorm.weight", if full { n } else { "" })));
            let in_norm = norms.into_iter().collect::<Result<Vec<_>>>()?.concat();
            let (attn_q, n_attn_q) = if l > 0 {
                let v = w.f32s(&format!("{p}attention_input.query"))?;
                (Some(gpu.storage_init("attention_input", f32_bytes(&v))), (v.len() / D) as u32)
            } else {
                (None, 0)
            };
            let in_loop = l >= lc.core_start && l < lc.core_end;
            let gates = |parts: &[&str]| -> Result<Vec<Option<String>>> {
                Ok(["q", "k", "v", "mlp"].iter().flat_map(|g| parts.iter().map(move |s| Some(format!("side.layers.{l}.{g}_message_gate.{s}.weight")))).collect())
            };
            let (gate_down, gate_fg) = if in_loop {
                (Some(ld.stack("gate_down", &gates(&["down_proj"])?, 2 * D)?), Some(ld.stack("gate_fg", &gates(&["forget_gate_proj", "message_gate_proj"])?, 64)?))
            } else {
                (None, None)
            };
            let am = |m: &str, s: &str| format!("L{l:02}.attn.{m}.{s}");
            let kv_bits = w.get(&am("k", "pay"))?.data.len() as u64 * 8 / (1024 * D as u64);
            if w.get(&am("v", "pay"))?.data.len() != w.get(&am("k", "pay"))?.data.len() || !(4..=5).contains(&kv_bits) {
                bail!("layer {l}: unsupported k/v projection format");
            }
            let order = ["q", "og", "rel", "k", "v"];
            let a_of = |m: &str| -> Result<Option<Buf>> { if w.has(&am(m, "eora_A")) { Ok(Some(ld.raw(&am(m, "eora_A"))?)) } else { Ok(None) } };
            let b_of = |m: &str| w.has(&am(m, "eora_B")).then(|| am(m, "eora_B"));
            let dyn_taps = |m: &str| full.then(|| format!("{a}{m}_proj.sconv.weight_proj.weight"));
            let side = |s: &str| -> Result<ExpertSide> {
                Ok(ExpertSide { pay: ld.raw(&format!("L{l:02}.moe.{s}_pay"))?, alpha: ld.raw(&format!("L{l:02}.moe.{s}_al"))?, rot: ld.rot(&format!("L{l:02}."), &format!(".{s}"))? })
            };
            let rel_extent = if full { cfg.rel_extent } else { cfg.sliding_window_size } as u32;
            layers.push(LayerW {
                full,
                in_norm: gpu.storage_init("in_norm", f32_bytes(&in_norm)),
                in_rot: ld.rot(&format!("L{l:02}."), ".attn_in")?,
                in_dense: ld.stack("in_dense", &[Some(format!("{a}sink_proj.weight")), b_of("q"), dyn_taps("k"), dyn_taps("v")], D)?,
                proj: QMatrix {
                    fmt: Fmt::AttnIn,
                    pay: ld.join(&order.map(|m| am(m, "pay")))?,
                    scales: ld.join(&order.map(|m| am(m, "sc")))?,
                    cols: D as u32,
                    rows: ATTN_IN_ROWS,
                    y_stride: ATTN_IN_ROWS,
                    lora: a_of("q")?,
                },
                kv_bits,
                clip_scales: ld.join(&[format!("{a}q_proj.norm.scale"), format!("{a}relative_position_bias.norm.scale")])?,
                kv_taps: gpu.storage_init("kv_taps", f32_bytes(&kv_taps)),
                rel_profile: ld.vec(&format!("{a}relative_position_bias.proj"))?,
                rel_extent,
                window: if full { 0 } else { cfg.sliding_window_size as u32 },
                o_rot: ld.rot(&format!("L{l:02}."), ".o_in")?,
                o_dense: ld.stack("o_dense", &[b_of("o")], 3072)?,
                wo: QMatrix { fmt: Fmt::Nf4, pay: ld.raw(&am("o", "pay"))?, scales: ld.raw(&am("o", "sc"))?, cols: 3072, rows: D as u32, y_stride: D as u32, lora: a_of("o")? },
                attn_taps: gpu.storage_init("attn_taps", f32_bytes(&ld.taps(&format!("{p}post_attention_convolution.conv1d.weight"))?)),
                mlp_norm: gpu.storage_init("mlp_norm", f32_bytes(&w.f32s(&format!("{p}post_attention_layernorm.weight"))?)),
                router_bias: gpu.storage_init("router_bias", f32_bytes(&bias[l * ne..(l + 1) * ne])),
                router: ld.stack("router", &[Some(format!("{p}mlp.gate.weight"))], D)?,
                gu: side("gu")?,
                dn: side("dn")?,
                expert_layout: ld.raw(&format!("L{l:02}.moe.meta"))?,
                mlp_taps: gpu.storage_init("mlp_taps", f32_bytes(&ld.taps(&format!("{p}post_mlp_convolution.conv1d.weight"))?)),
                attn_q,
                n_attn_q,
                mlp_q: ld.vec(&format!("{p}mlp_input.query"))?,
                gate_down,
                gate_fg,
            });
        }
        let n_loop = lc.core_end - lc.core_start;
        let n_vocab = cfg.unpadded_vocab_size;
        let hm = w.head;
        let t = |fmt, name: &str, sc: &str, rows: usize| -> Result<QMatrix> {
            Ok(QMatrix { fmt, pay: ld.raw(&format!("head.{name}_pay"))?, scales: ld.raw(&format!("head.{name}_{sc}"))?, cols: D as u32, rows: rows as u32, y_stride: n_vocab as u32, lora: None })
        };
        let head = Head {
            rot: ld.rot("head.", "")?,
            t1: t(Fmt::Nf4, "t1", "sc", hm.n4)?,
            t2: t(Fmt::Nf3, "t2", "sc", hm.n3)?,
            t3: t(Fmt::Head, "t3", "al", hm.nt)?,
            t0: ld.mat("head.t0_w")?,
            row_of: ld.raw("head.inv_perm")?,
        };
        if hm.n4 + hm.n3 + hm.nt + hm.n0 != n_vocab {
            bail!("the output head has an unexpected number of rows");
        }
        let nf4 = codec::table(&codec::NF4_BITS);
        let pairs: Vec<f32> = (0..256).flat_map(|b| [nf4[b & 15], nf4[b >> 4]]).collect();
        let lut = |n: &str| -> Result<Buf> { Ok(gpu.storage_init(n, &codec::trellis_lut(w.get(n)?.data))) };
        let tables = Tables {
            nf4: gpu.storage_init("nf4", f32_bytes(&pairs)),
            nf5: gpu.storage_init("nf5", f32_bytes(&codec::table(&codec::NF5_BITS))),
            nf3: gpu.storage_init("nf3", f32_bytes(&codec::table(&codec::NF3_BITS))),
            experts: lut("exp_lut_i8")?,
            vocab: lut("vocab_lut_i8")?,
        };
        tracing::info!("weights uploaded in {:.1} s", t0.elapsed().as_secs_f64());

        // per-application state
        let seqs = opts.seqs;
        let n_apps = Self::app_count(cfg);
        let mut apps = Vec::new();
        for app in 0..n_apps {
            let layer = if app < cfg.num_hidden_layers { app } else { lc.core_start + (app - cfg.num_hidden_layers) % n_loop };
            let full = !cfg.is_local(layer);
            let cap = if full { opts.ctx } else { (cfg.sliding_window_size + opts.chunk + opts.rewind_slack).min(opts.ctx) } as u32;
            let kv_bytes = seqs as u64 * cfg.num_key_value_heads as u64 * cap as u64 * if gpu.kv8 { 128 + 4 } else { 128 * 2 };
            apps.push(AppState {
                k: gpu.storage("kcache", kv_bytes),
                v: gpu.storage("vcache", kv_bytes),
                cap,
                hkv: gpu.storage("hist", (seqs * HIST as usize * 2048 * 4) as u64),
                ha: gpu.storage("hist", (seqs * HIST as usize * D * 4) as u64),
                hm: gpu.storage("hist", (seqs * HIST as usize * D * 4) as u64),
            });
        }
        let tm = opts.chunk;
        let f = |n: usize| gpu.storage("act", (n * 4) as u64);
        let topk = cfg.num_experts_per_tok;
        let a = tm * topk;
        let inter = cfg.intermediate_size;
        let acts = Acts {
            cur: f(tm * D),
            embedded: f(tm * D),
            blocks: f(4 * tm * D),
            prev: f(2 * tm * D),
            ares: f(3 * tm * D),
            msg: f(4 * tm * D),
            gate_z: f(tm * 256),
            gated: f(4 * tm * D),
            xr: f(tm * 3 * D),
            small: f(tm * SMALL as usize),
            proj: f(tm * ATTN_IN_ROWS as usize),
            ao: f(tm * 3072),
            part: f(SHORT as usize * 24 * MAX_SPLITS as usize * 130),
            gor: f(tm * 3072),
            lora: f(tm * 32),
            o: f(tm * D),
            resid: f(tm * D),
            m: f(tm * D),
            xmr: f(tm * D),
            rlog: f(tm * ne),
            route: f(a * 2),
            sorted: f(a),
            jobs: f((a / BATCH as usize + ne) * 4),
            args: f(4),
            h: f(a * 2 * inter),
            actr: f(a * inter),
            y2: f(a * D),
            mo: f(tm * D),
            fin: f(tm * D),
            finn: f(tm * D),
            finr: f(SHORT as usize * D),
            rows: f(SHORT as usize * n_vocab),
            logits: f(SHORT as usize * n_vocab),
            logit_stage: gpu.readback_buffer((SHORT as usize * (n_vocab + 4 * D) * 4) as u64),
            dbg_stage: gpu.readback_buffer((tm * D * 4) as u64),
        };
        let snap_bytes: u64 = apps.iter().map(|a| a.hkv.size + a.ha.size + a.hm.size).sum();
        let snap = gpu.storage("snapshot", snap_bytes);
        let zeros = gpu.storage("zeros", 64 * 4);
        let copy = (seqs > 1).then(|| gpu.storage("copy", apps.iter().map(|a| a.k.size / seqs as u64).max().unwrap()));
        tracing::info!("model GPU buffers: {:.2} GB", crate::metrics::GPU_BYTES.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9);
        Ok(Self {
            cfg: cfg.clone(),
            layers,
            embed_norm: ld.vec("side.embed_tokens.embed_norm.weight")?,
            embed_norm_host: w.f32s("side.embed_tokens.embed_norm.weight")?,
            final_norm: ld.vec("side.norm.weight")?,
            final_q: ld.vec("side.final_input.query")?,
            msg_q: ld.vec("side.message_input.query")?,
            head,
            tables,
            zeros,
            embedding: Embedding::load(&w)?,
            apps,
            acts,
            tm,
            ctx: opts.ctx,
            n_vocab,
            w,
            dump: None,
            taps: f(3 * tm * D),
            draft: None,
            snap,
            snap_pos: vec![None; seqs],
            seqs,
            rows: f(tm * 4),
            copy,
            rewind_window: opts.chunk + opts.rewind_slack,
        })
    }

    fn hist_bufs(&self) -> impl Iterator<Item = &Buf> {
        self.apps.iter().flat_map(|a| [&a.hkv, &a.ha, &a.hm])
    }

    /// Copy conv histories: sequence `from` of the live ones or the snapshot to `to` of the other.
    fn copy_hist(&self, gpu: &Gpu, to_snapshot: bool, from: usize, to: usize) {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let mut off = 0;
        for b in self.hist_bufs() {
            let n = b.size / self.seqs as u64;
            if to_snapshot {
                enc.copy_buffer_to_buffer(&b.raw, from as u64 * n, &self.snap.raw, off + to as u64 * n, n);
            } else {
                enc.copy_buffer_to_buffer(&self.snap.raw, off + from as u64 * n, &b.raw, to as u64 * n, n);
            }
            off += b.size;
        }
        gpu.queue.submit([enc.finish()]);
    }

    /// Remember the conv state of `seq` at position `pos` (call when it has consumed `pos` rows).
    pub fn snapshot(&mut self, gpu: &Gpu, seq: usize, pos: usize) {
        self.copy_hist(gpu, true, seq, seq);
        self.snap_pos[seq] = Some(pos);
    }

    /// Position of the snapshot of `seq`, if the sliding-window rings still hold its keys; `cur`
    /// is the number of rows consumed so far.
    pub fn snapshot_at(&self, seq: usize, cur: usize) -> Option<usize> {
        self.snap_pos[seq].filter(|&sp| sp <= cur && cur - sp <= self.rewind_window)
    }

    /// Set `to` to the state at the snapshot of `from`, which may be the same sequence or one that
    /// is still generating.
    pub fn restore(&mut self, gpu: &Gpu, from: usize, to: usize) {
        self.copy_hist(gpu, false, from, to);
        if from != to {
            let copy = self.copy.as_ref().expect("several sequences");
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let mut part = |b: &Buf, base: u64, n: u64| {
                enc.copy_buffer_to_buffer(&b.raw, base + from as u64 * n, &copy.raw, 0, n);
                enc.copy_buffer_to_buffer(&copy.raw, 0, &b.raw, base + to as u64 * n, n);
            };
            for a in &self.apps {
                let heads = self.cfg.num_key_value_heads as u64 * a.cap as u64;
                for b in [&a.k, &a.v] {
                    if gpu.kv8 {
                        part(b, 0, heads * 128);
                        part(b, self.seqs as u64 * heads * 128, heads * 4);
                    } else {
                        part(b, 0, heads * 256);
                    }
                }
            }
            for b in self.draft.iter().flat_map(|d| d.caches()) {
                // these are f16 and may be larger than the copy buffer
                let n = b.size / self.seqs as u64;
                let mut off = 0;
                while off < n {
                    let m = copy.size.min(n - off);
                    enc.copy_buffer_to_buffer(&b.raw, from as u64 * n + off, &copy.raw, 0, m);
                    enc.copy_buffer_to_buffer(&copy.raw, 0, &b.raw, to as u64 * n + off, m);
                    off += m;
                }
            }
            gpu.queue.submit([enc.finish()]);
            self.snap_pos[to] = self.snap_pos[from];
            self.copy_hist(gpu, true, to, to);
        }
    }

    /// Forget the state of `seq` (conv histories are zeroed; KV caches are masked by position).
    pub fn reset(&mut self, gpu: &Gpu, seq: usize) {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for b in self.hist_bufs() {
            let n = b.size / self.seqs as u64;
            enc.clear_buffer(&b.raw, seq as u64 * n, Some(n));
        }
        gpu.queue.submit([enc.finish()]);
        self.snap_pos[seq] = None;
    }

    // ---------------------------------------------------------------- dispatch helpers

    /// y[t, y_off..] = W x for rotated inputs `x`; `z` holds the low-rank products (stride, offset).
    #[allow(clippy::too_many_arguments)]
    fn qmatmul(&self, gpu: &mut Gpu, rec: &mut Recorder, w: &QMatrix, x: &Buf, y: &Buf, t: u32, y_off: u32, z: Option<(&Buf, u32, u32)>, attn: Option<(u32, u32)>) {
        let blocks = w.rows / 32;
        let lut = match w.fmt {
            Fmt::Nf4 | Fmt::AttnIn => &self.tables.nf4,
            Fmt::Nf3 => &self.tables.nf3,
            Fmt::Head => &self.tables.vocab,
            Fmt::Expert => &self.tables.experts,
        };
        let mut bufs = vec![x.all(), w.pay.all(), w.scales.all(), lut.all(), y.all()];
        if matches!(w.fmt, Fmt::Nf4 | Fmt::AttnIn) {
            bufs.push(w.lora.as_ref().unwrap_or(&self.zeros).all());
            bufs.push(z.map_or(&self.zeros, |z| z.0).all());
        }
        if w.fmt == Fmt::AttnIn {
            bufs.push(self.tables.nf5.all());
        }
        let (nf5, roles) = attn.unwrap_or((0, 1));
        let (zs, zo) = z.map_or((0, 0), |z| (z.1, z.2));
        let params = [w.cols, blocks, t, w.cols, w.y_stride, y_off, w.lora.is_some() as u32, nf5, roles, zs, zo];
        let batched = t > SHORT;
        gpu.dispatch(rec, K::Q(w.fmt, batched), &params, &bufs, grid(blocks * if batched { t.div_ceil(BATCH) } else { t }));
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm(&self, gpu: &mut Gpu, rec: &mut Recorder, x: &Buf, w: &Buf, y: &Buf, t: u32, y_stride: u32, y_off: u32) {
        let eps = self.cfg.rms_norm_eps as f32;
        let ws = 0u32;
        gpu.dispatch(rec, K::RmsNorm, &[t, D as u32, D as u32, y_stride, 0, y_off, eps.to_bits(), ws], &[x.all(), w.all(), y.all()], grid(t));
    }

    /// Attention residual over block `slots` and `cur`; query `i` writes to `out[i * tm]`.
    #[allow(clippy::too_many_arguments)]
    fn attn_res(&self, gpu: &mut Gpu, rec: &mut Recorder, blocks: &Buf, slots: u32, cur: &Buf, cur_off: u32, queries: &Buf, q_off: u32, nq: u32, out: &Buf, t: u32) {
        let packed = (0..slots).fold(0u32, |acc, s| acc | (s << (4 * s)));
        let stride = (self.tm * D) as u32;
        let params = [t, D as u32, slots, nq, packed, q_off, stride, stride, 1e-6f32.to_bits(), cur_off, 0];
        gpu.dispatch(rec, K::AttnRes, &params, &[blocks.all(), cur.all(), queries.all(), out.all()], grid(t));
    }

    /// Mix messages `first..first + n` into the rows of `h` (`h_stride` floats apart per gate).
    #[allow(clippy::too_many_arguments)]
    fn msg_gate(&self, gpu: &mut Gpu, rec: &mut Recorder, lw: &LayerW, h: &Buf, h_stride: u32, first: u32, n: u32, t: u32) -> Result<()> {
        let (down, fg) = lw.gate_down.as_ref().zip(lw.gate_fg.as_ref()).context("loop layer without message gates")?;
        let a = &self.acts;
        let eps = (self.cfg.rms_norm_eps as f32).to_bits();
        let so = (self.tm * D) as u32;
        gpu.dispatch(rec, K::GateDown, &[t, first, n, h_stride, so, eps], &[h.all(), a.msg.all(), down.all(), a.gate_z.all()], grid(t * n * 16));
        gpu.dispatch(rec, K::GateMix, &[t, first, n, h_stride, so], &[h.all(), a.msg.all(), fg.all(), a.gate_z.all(), a.gated.all()], grid(t * n * 18));
        Ok(())
    }

    /// Store a chunk's last conv inputs (short chunks are stored by the conv kernels themselves).
    #[allow(clippy::too_many_arguments)]
    fn conv_hist(&self, gpu: &mut Gpu, rec: &mut Recorder, x: &Buf, hist: &Buf, c: u32, stride: u32, off: u32, t: u32, at: At) {
        if t > SHORT {
            gpu.dispatch(rec, K::ConvHist, &[t, c, at.pos0, stride, off, at.seq], &[x.all(), hist.all()], grid((t.min(HIST) * c).div_ceil(256)));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scaled_clip(&self, gpu: &mut Gpu, rec: &mut Recorder, off: u32, scale: Slice, t: u32, dh: u32, thr: f64, log_scale: bool, pos0: u32) {
        let c = &self.cfg;
        let nh = c.num_attention_heads as u32;
        gpu.dispatch(
            rec,
            K::ScaledClip,
            &[t, nh, dh, ATTN_IN_ROWS, off, 1, (thr as f32).to_bits(), log_scale as u32, (c.log_scaling_alpha as f32).to_bits(), (c.log_scaling_n_floor as f32).to_bits(), pos0],
            &[scale, self.acts.proj.all()],
            grid(t * nh),
        );
    }

    // ---------------------------------------------------------------- forward

    /// Run `t` new rows (embeddings already normed/injected, in `acts.cur`).
    fn run_stack(&mut self, gpu: &mut Gpu, mut rec: Recorder, t: u32, at: At, want: Want) -> Result<Option<Output>> {
        let lc = self.cfg.loop_config.clone();
        let n_layers = self.cfg.num_hidden_layers;
        let mut n_apps = 0;
        for l in 0..lc.core_start {
            rec = self.layer(gpu, rec, l, 0, t, at)?;
            self.pace(gpu, &mut rec, &mut n_apps, t);
        }
        for pass in 0..lc.num_passes {
            if pass > 0 {
                let n = t * D as u32;
                let so = (self.tm * D) as u32;
                // previous pass block (slot 2) -> slot 4, previous output -> slot 5, restart from slot 1
                let bytes = (n * 4) as u64;
                let sb = (so * 4) as u64;
                gpu.copy_inline(&mut rec, &self.acts.blocks, 2 * sb, &self.acts.prev, 0, bytes);
                gpu.copy_inline(&mut rec, &self.acts.cur, 0, &self.acts.prev, sb, bytes);
                gpu.copy_inline(&mut rec, &self.acts.blocks, sb, &self.acts.cur, 0, bytes);
            }
            for l in lc.core_start..lc.core_end {
                rec = self.layer(gpu, rec, l, pass, t, at)?;
                self.pace(gpu, &mut rec, &mut n_apps, t);
            }
            if self.draft.is_some() {
                let stride = (self.tm * D * 4) as u64;
                gpu.copy_inline(&mut rec, &self.acts.cur, 0, &self.taps, pass as u64 * stride, (t as usize * D * 4) as u64);
            }
        }
        for l in lc.core_end..n_layers {
            rec = self.layer(gpu, rec, l, 0, t, at)?;
            self.pace(gpu, &mut rec, &mut n_apps, t);
        }
        if want == Want::Nothing && self.draft.is_none() {
            gpu.submit(rec);
            return Ok(None);
        }
        // final: attention residual over the 4 blocks + cur, norm. The draft head reads all rows,
        // the output head only the wanted ones.
        let n = if want == Want::All { t } else { 1 };
        let (rows, first) = if self.draft.is_some() || want == Want::All { (t, 0) } else { (1, t - 1) };
        let a = &self.acts;
        let packed = (0u32..4).fold(0u32, |acc, s| acc | (s << (4 * s)));
        gpu.dispatch(
            &mut rec,
            K::AttnRes,
            &[rows, D as u32, 4, 1, packed, 0, (self.tm * D) as u32, 0, 1e-6f32.to_bits(), 0, first],
            &[a.blocks.all(), a.cur.all(), self.final_q.all(), a.fin.all()],
            grid(rows),
        );
        self.rmsnorm(gpu, &mut rec, &a.fin, &self.final_norm, &a.finn, rows, D as u32, 0);
        if let Some(d) = &self.draft {
            d.append_context(gpu, &mut rec, &self.tables.nf4, &self.taps, &a.finn, &self.rows, self.tm as u32, t);
        }
        if want == Want::Nothing {
            gpu.submit(rec);
            return Ok(None);
        }
        let h = &self.head;
        let row0 = rows - n;
        gpu.dispatch(&mut rec, K::Rot, &[n, row0], &[a.finn.all(), h.rot.sg.all(), h.rot.q.all(), a.finr.all()], grid(n));
        self.qmatmul(gpu, &mut rec, &h.t1, &a.finr, &a.rows, n, 0, None, None);
        self.qmatmul(gpu, &mut rec, &h.t2, &a.finr, &a.rows, n, h.t1.rows, None, None);
        self.qmatmul(gpu, &mut rec, &h.t3, &a.finr, &a.rows, n, h.t1.rows + h.t2.rows, None, None);
        let nv = self.n_vocab as u32;
        for r in 0..n {
            gemv(gpu, &mut rec, &h.t0, &a.finn, (row0 + r) * D as u32, &a.rows, r * nv + h.t1.rows + h.t2.rows + h.t3.rows);
        }
        let cap = (self.cfg.final_logit_softcapping as f32).to_bits();
        gpu.dispatch(&mut rec, K::Head, &[nv, cap, n], &[a.rows.all(), h.row_of.all(), a.logits.all()], grid((n * nv).div_ceil(256)));
        let mut bytes = (n * nv) as u64 * 4;
        gpu.copy_at_end(&mut rec, &a.logits, 0, &a.logit_stage, 0, bytes);
        if self.draft.is_some() {
            let row = (D * 4) as u64;
            for r in (row0..rows).map(|r| r as u64) {
                for j in 0..4 {
                    let (src, off) = if j < 3 { (&self.taps, j * self.tm as u64 * row) } else { (&a.finn, 0) };
                    gpu.copy_at_end(&mut rec, src, off + r * row, &a.logit_stage, bytes, row);
                    bytes += row;
                }
            }
        }
        gpu.submit(rec);
        let raw = gpu.read(&a.logit_stage, bytes)?;
        let (logits, taps) = raw.split_at((n * nv) as usize * 4);
        Ok(Some(Output { logits: bytemuck::pod_collect_to_vec(logits), taps: bytemuck::pod_collect_to_vec(taps) }))
    }

    /// While prefilling, submit every few layer applications to keep submissions short.
    fn pace(&self, gpu: &Gpu, rec: &mut Recorder, n_apps: &mut usize, t: u32) {
        *n_apps += 1;
        if t > SHORT && *n_apps % APPS_PER_SUBMIT == 0 {
            gpu.flush(rec);
        }
    }

    fn layer(&mut self, gpu: &mut Gpu, mut rec: Recorder, l: usize, pass: usize, t: u32, at: At) -> Result<Recorder> {
        let pos0 = at.pos0;
        let app = self.app_index(l, pass);
        let lc = &self.cfg.loop_config;
        let block = self.cfg.n_layers_per_attn_res_block;
        let d = D as u32;
        let so = (self.tm * D) as u32;
        let lw = &self.layers[l];
        let a = &self.acts;
        let st = &self.apps[app];
        let boundary = l % block == 0;
        let looped = pass > 0;
        let c = &self.cfg;
        let eps = (c.rms_norm_eps as f32).to_bits();
        let nh = c.num_attention_heads as u32;

        // ---- attention inputs: one row per token, or different ones for q, k and v
        if looped {
            let qoff = (l - lc.core_start) as u32 * 4 * d;
            self.attn_res(gpu, &mut rec, &a.prev, 1, &a.prev, so, &self.msg_q, qoff, 4, &a.msg, t);
        }
        let (mut src, mut stride) = (&a.cur, 0);
        if let Some(qb) = &lw.attn_q {
            self.attn_res(gpu, &mut rec, &a.blocks, l.div_ceil(block) as u32, &a.cur, 0, qb, 0, lw.n_attn_q, &a.ares, t);
            (src, stride) = (&a.ares, if lw.n_attn_q == 3 { so } else { 0 });
        }
        if looped {
            self.msg_gate(gpu, &mut rec, lw, src, stride, 0, 3, t)?;
            (src, stride) = (&a.gated, so);
        }
        let roles = if lw.full || looped { 3 } else { 1 };
        // dense slices of 8 rows: sinks and low-rank input for q, conv taps for k and v
        let dq = if lw.proj.lora.is_some() { 7 } else { 3 };
        let dkv = if lw.full { 4 } else { 0 };
        gpu.dispatch(
            &mut rec,
            K::AttnIn,
            &[t, roles, stride, eps, dq, dkv],
            &[src.all(), lw.in_norm.all(), lw.in_rot.sg.all(), lw.in_rot.q.all(), lw.in_dense.all(), a.xr.all(), a.small.all()],
            grid(t * (roles + dq + 2 * dkv)),
        );
        self.qmatmul(gpu, &mut rec, &lw.proj, &a.xr, &a.proj, t, 0, Some((&a.small, SMALL, nh)), Some(((lw.kv_bits == 5) as u32, roles)));

        // ---- attention
        let q_thr = c.qk_l2_clip_threshold;
        let kv = [t, self.seqs as u32, st.cap, lw.full as u32, ATTN_IN_ROWS, KV_OFF, (q_thr as f32).to_bits(), eps];
        gpu.dispatch(&mut rec, K::KvStore, &kv, &[a.proj.all(), lw.kv_taps.all(), a.small.all(), st.hkv.all(), st.k.all(), st.v.all(), self.rows.all()], grid(t * 16));
        self.conv_hist(gpu, &mut rec, &a.proj, &st.hkv, 2048, ATTN_IN_ROWS, KV_OFF, t, at);
        let scale = (1.0f32 / 128f32.sqrt()).to_bits();
        let mut splits = 0;
        if t <= SHORT {
            // spread the key range over workgroups of at least 256 keys
            let span = if lw.window > 0 { at.end.min(lw.window + 127) } else { at.end };
            splits = span.div_ceil(256).min(MAX_SPLITS);
            let alpha = if lw.full { c.log_scaling_alpha } else { 0.0 };
            let f = |x: f64| (x as f32).to_bits();
            gpu.dispatch(
                &mut rec,
                K::Attention1,
                &[self.seqs as u32, st.cap, lw.window, lw.rel_extent, MAX_SPLITS, splits, scale, f(q_thr), f(c.rel_l2_clip_threshold), f(alpha), f(c.log_scaling_n_floor), t, ATTN_IN_ROWS],
                &[a.proj.all(), lw.clip_scales.all(), st.k.all(), st.v.all(), lw.rel_profile.all(), a.part.all(), self.rows.all()],
                grid(t * nh * splits),
            );
        } else {
            let part = |buf, offset, size| Slice { buf, offset, size };
            self.scaled_clip(gpu, &mut rec, 0, part(&lw.clip_scales, 0, 3072 * 4), t, 128, q_thr, lw.full, pos0);
            self.scaled_clip(gpu, &mut rec, REL_OFF, part(&lw.clip_scales, 3072 * 4, 384 * 4), t, 16, c.rel_l2_clip_threshold, lw.full, pos0);
            let qblocks = t.div_ceil(8);
            let rel = part(&a.proj, REL_OFF as u64 * 4, a.proj.size - REL_OFF as u64 * 4);
            gpu.dispatch(
                &mut rec,
                K::Attention,
                &[t, nh, c.num_key_value_heads as u32, pos0, st.cap, lw.window, lw.rel_extent, scale, ATTN_IN_ROWS, ATTN_IN_ROWS, SMALL, qblocks, at.seq, self.seqs as u32],
                &[a.proj.all(), st.k.all(), st.v.all(), rel, lw.rel_profile.all(), a.small.all(), a.ao.all()],
                grid(nh * qblocks),
            );
        }
        let att = if t <= SHORT { &a.part } else { &a.ao };
        let slices = if lw.wo.lora.is_some() { 4 } else { 0 };
        gpu.dispatch(
            &mut rec,
            K::GateRot,
            &[t, splits, ATTN_IN_ROWS, GATE_OFF, SMALL, slices],
            &[att.all(), a.proj.all(), lw.o_rot.sg.all(), lw.o_rot.q.all(), lw.o_dense.all(), a.small.all(), a.gor.all(), a.lora.all()],
            grid(t * (1 + slices)),
        );
        self.qmatmul(gpu, &mut rec, &lw.wo, &a.gor, &a.o, t, 0, Some((&a.lora, 32, 0)), None);
        gpu.dispatch(
            &mut rec,
            K::AttnOut,
            &[t, boundary as u32, (l / block) as u32 * so],
            &[a.o.all(), lw.attn_taps.all(), a.cur.all(), st.ha.all(), a.blocks.all(), a.resid.all(), self.rows.all()],
            grid((t * d).div_ceil(256)),
        );
        self.conv_hist(gpu, &mut rec, &a.o, &st.ha, d, d, 0, t, at);

        // ---- mixture of experts
        self.attn_res(gpu, &mut rec, &a.blocks, (l / block + 1) as u32, &a.resid, 0, &lw.mlp_q, 0, 1, &a.m, t);
        let mut msrc = a.m.all();
        if looped {
            self.msg_gate(gpu, &mut rec, lw, &a.m, 0, 3, 1, t)?;
            msrc = Slice { buf: &a.gated, offset: 3 * so as u64 * 4, size: so as u64 * 4 };
        }
        self.moe(gpu, &mut rec, lw, st, msrc, t, at);

        if self.dump.is_some() {
            let bytes = (t * d * 4) as u64;
            gpu.copy_at_end(&mut rec, &a.cur, 0, &a.dbg_stage, 0, bytes);
            gpu.submit(rec);
            let b = gpu.read(&self.acts.dbg_stage, bytes)?;
            self.dump.as_mut().unwrap().push(bytemuck::cast_slice::<u8, f32>(&b).to_vec());
            rec = gpu.recorder();
        }
        Ok(rec)
    }

    /// Route `x`, run the selected experts and add the result to the residual, giving `cur`. A
    /// short chunk runs its experts directly; a longer one is grouped by expert on the GPU, which
    /// also sizes the dispatches.
    #[allow(clippy::too_many_arguments)]
    fn moe(&self, gpu: &mut Gpu, rec: &mut Recorder, lw: &LayerW, st: &AppState, x: Slice, t: u32, at: At) {
        let c = &self.cfg;
        let a = &self.acts;
        let d = D as u32;
        let (topk, inter) = (c.num_experts_per_tok as u32, c.intermediate_size as u32);
        let na = t * topk;
        let f = |x: f64| (x as f32).to_bits();
        gpu.dispatch(
            rec,
            K::MlpIn,
            &[t, f(c.rms_norm_eps)],
            &[x, lw.mlp_norm.all(), lw.gu.rot.sg.all(), lw.gu.rot.q.all(), lw.router.all(), a.xmr.all(), a.rlog.all()],
            grid(t * 17),
        );
        gpu.dispatch(rec, K::TopK, &[t, topk, f(c.route_scale)], &[a.rlog.all(), lw.router_bias.all(), a.route.all()], grid(t));
        let batched = t > SHORT;
        if batched {
            gpu.dispatch(rec, K::MoeGroup, &[na, BATCH, EXPERT_BLOCKS], &[a.route.all(), a.sorted.all(), a.jobs.all(), a.args.all()], grid(1));
        }
        let side = |gpu: &mut Gpu, rec: &mut Recorder, side: u32, s: &ExpertSide, x: &Buf, cols: u32, y: &Buf| {
            let params = [cols, EXPERT_BLOCKS, t, cols, d, 0, 0, side, topk];
            let mut bufs = vec![x.all(), s.pay.all(), s.alpha.all(), self.tables.experts.all(), y.all(), lw.expert_layout.all()];
            let wg = if batched {
                bufs.extend([a.jobs.all(), a.sorted.all()]);
                Wg::Indirect(a.args.raw.clone())
            } else {
                bufs.push(a.route.all());
                grid(na * EXPERT_BLOCKS).into()
            };
            gpu.dispatch(rec, K::Q(Fmt::Expert, batched), &params, &bufs, wg);
        };
        side(gpu, rec, 0, &lw.gu, &a.xmr, d, &a.h);
        let rot = &lw.dn.rot;
        gpu.dispatch(rec, K::Swiglu, &[na, f(c.mlp_gate_softcap), f(c.mlp_up_softcap)], &[a.h.all(), rot.sg.all(), rot.q.all(), a.actr.all()], grid(na));
        side(gpu, rec, 1, &lw.dn, &a.actr, inter, &a.y2);
        gpu.dispatch(
            rec,
            K::MoeOut,
            &[t, topk],
            &[a.y2.all(), a.route.all(), lw.mlp_taps.all(), a.resid.all(), st.hm.all(), a.mo.all(), a.cur.all(), self.rows.all()],
            grid((t * d).div_ceil(256)),
        );
        self.conv_hist(gpu, rec, &a.mo, &st.hm, d, d, 0, t, at);
    }

    /// Run `tokens` of sequence 0 at positions pos0..; returns the soft-capped logits of the last.
    pub fn forward(&mut self, gpu: &mut Gpu, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<Option<Vec<f32>>> {
        Ok(self.run(gpu, &[Part { seq: 0, pos: pos0, tokens }], if want_logits { Want::Last } else { Want::Nothing })?.map(|o| o.logits))
    }

    /// Load the speculative decoding head.
    pub fn load_draft(&mut self, gpu: &Gpu, w: &crate::draft::DraftWeights) -> Result<()> {
        self.draft = Some(DraftHead::load(gpu, w, self.tm, self.ctx, self.rewind_window - self.tm, self.seqs)?);
        Ok(())
    }

    /// Draft tokens after `anchor`, the next token of `seq` at position `ctx`; `taps` are the last
    /// row's.
    pub fn draft(&self, gpu: &mut Gpu, seq: usize, anchor: u32, ctx: usize, taps: &[f32], go_on: impl FnMut(&crate::draft::Step) -> bool) -> Result<Vec<crate::draft::Step>> {
        let d = self.draft.as_ref().context("no draft head loaded")?;
        d.draft(gpu, &self.tables.nf4, &self.head, &self.rows, seq, anchor, ctx, taps, |id| self.embed(id), go_on)
    }

    /// The embedding of `id` as it enters the first layer.
    pub fn embed(&self, id: u32) -> Result<Vec<f32>> {
        let mut x = self.embedding.row(&self.w, id)?;
        crate::draft::rms_scale(&mut x, &self.embed_norm_host, self.cfg.rms_norm_eps as f32);
        Ok(x)
    }

    /// Run tokens of one or several sequences and return the results of the wanted rows. Rows past
    /// the ones that turn out to be right may simply be run again: no state needs undoing as long as
    /// the pass has at most `SHORT` rows. Such rows do not influence each other's results, not even
    /// their rounding, except through the caches of their own sequence. Longer passes take one part.
    pub fn run(&mut self, gpu: &mut Gpu, parts: &[Part], want: Want) -> Result<Option<Output>> {
        let t: usize = parts.iter().map(|p| p.tokens.len()).sum();
        assert!((want != Want::All && parts.len() == 1) || t <= SHORT as usize);
        assert!(t >= 1 && t <= self.tm, "chunk of {t} rows exceeds the prefill chunk size {}", self.tm);
        let end = parts.iter().map(|p| p.pos + p.tokens.len()).max().unwrap();
        if end > self.ctx {
            bail!("context length {} exceeded", self.ctx);
        }
        let mut rows = Vec::with_capacity(t * D);
        let mut places: Vec<[u32; 4]> = Vec::with_capacity(t);
        for p in parts {
            let first = places.len() as u32;
            for (i, &id) in p.tokens.iter().enumerate() {
                rows.extend(self.embedding.row(&self.w, id)?);
                places.push([(p.pos + i) as u32, p.seq as u32, first, 0]);
            }
        }
        let at = At { seq: parts[0].seq as u32, pos0: parts[0].pos as u32, end: end as u32 };
        gpu.queue.write_buffer(&self.rows.raw, 0, bytemuck::cast_slice(&places));
        gpu.queue.write_buffer(&self.acts.embedded.raw, 0, f32_bytes(&rows));
        let mut rec = gpu.recorder();
        self.rmsnorm(gpu, &mut rec, &self.acts.embedded, &self.embed_norm, &self.acts.cur, t as u32, D as u32, 0);
        self.run_stack(gpu, rec, t as u32, at, want)
    }
}
