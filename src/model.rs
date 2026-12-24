//! The Neutrino-2 looped text model on the GPU.
//!
//! * 24 weight layers; layers [core_start, core_end) run `num_passes` times. Later passes restart
//!   from the pre-loop state and receive "messages" from the previous pass through gated mixing.
//! * Every layer: block attention-residual input, attention (sliding or full), post-attention
//!   short conv, residual (or block start), block attention-residual MLP input, top-8 sigmoid MoE,
//!   post-MLP short conv, residual.
//! * Each layer *application* (48 of them) has its own KV cache and conv states.
//! * Quantised matrices are stored in a rotated basis, so their inputs go through `rot` first.
//! * Everything, including expert routing, stays on the GPU; the host only reads logits.

use crate::codec::{self, Embedding};
use crate::config::TextConfig;
use crate::gpu::{Buf, Gpu, K, Recorder, Wg, grid};
use crate::qmat::{BATCH, EXPERT_BLOCKS, Fmt};
use crate::weights::Weights;
use anyhow::{Context, Result, bail};
use std::sync::Arc;

pub fn f32_bytes(v: &[f32]) -> &[u8] {
    bytemuck::cast_slice(v)
}

/// A dense f16 matrix [n, k].
struct Matrix {
    buf: Buf,
    n: u32,
    k: u32,
}

/// Rotation of the inputs of quantised matrices: `k` blocks of `n`.
struct Rot {
    sg: Buf,
    q: Buf,
    k: u32,
    n: u32,
}

/// A quantised matrix (inputs in the rotated basis) with an optional low-rank correction.
struct QMatrix {
    fmt: Fmt,
    pay: Buf,
    scales: Buf,
    cols: u32,
    rows: u32,
    lora: Option<(Matrix, Buf)>, // B [32, cols] (unrotated inputs), A [rows, 32]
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
        self.mat_cat(&[name])
    }
    /// Row-concatenation of several [*, k] tensors.
    fn mat_cat(&self, names: &[&str]) -> Result<Matrix> {
        let mut bytes = Vec::new();
        let (mut n, mut k) = (0, 0);
        for name in names {
            let t = self.w.get(name)?;
            k = t.shape[1] as u32;
            n += t.shape[0] as u32;
            bytes.extend_from_slice(&t.to_f16_bytes()?);
        }
        Ok(Matrix { buf: self.gpu.storage_init(names[0], &bytes), n, k })
    }
    fn vec(&self, name: &str) -> Result<Buf> {
        Ok(self.gpu.storage_init(name, f32_bytes(&self.w.f32s(name)?)))
    }
    fn rot(&self, prefix: &str, suffix: &str) -> Result<Rot> {
        let (sg, q) = (format!("{prefix}sg{suffix}"), format!("{prefix}Q{suffix}"));
        let k = self.w.get(&q)?.shape[0] as u32;
        let width = self.w.get(&sg)?.shape[0] as u32;
        Ok(Rot { sg: self.vec(&sg)?, q: self.vec(&q)?, k, n: width / k })
    }
    fn attn(&self, l: usize, m: &str, rows: u32, cols: u32) -> Result<QMatrix> {
        let p = format!("L{l:02}.attn.{m}.");
        let bytes = self.w.get(&format!("{p}pay"))?.data.len() as u64;
        let fmt = match bytes * 8 / (rows as u64 * cols as u64) {
            4 => Fmt::Nf4,
            5 => Fmt::Nf5,
            b => bail!("{p}pay: unsupported width of {b} bits"),
        };
        let (a, b) = (format!("{p}eora_A"), format!("{p}eora_B"));
        let lora = if self.w.has(&a) { Some((self.mat(&b)?, self.raw(&a)?)) } else { None };
        if lora.is_some() && fmt != Fmt::Nf4 {
            bail!("{p}: low-rank correction on an unexpected format");
        }
        Ok(QMatrix { fmt, pay: self.raw(&format!("{p}pay"))?, scales: self.raw(&format!("{p}sc"))?, cols, rows, lora })
    }
}

/// One side (gate+up or down) of a layer's experts.
struct ExpertSide {
    pay: Buf,
    alpha: Buf,
    rot: Rot,
}

struct Ctrl {
    down: Matrix, // [64, 2D]
    fg: Matrix,   // [2D, 64]: forget rows then gain rows
}

struct LayerW {
    full: bool,
    rot_in: Rot,
    rot_o: Rot,
    wq: QMatrix,
    wk: QMatrix,
    wv: QMatrix,
    wr: QMatrix,
    wgate: QMatrix,
    wo: QMatrix,
    wsink: Matrix,
    router: Matrix,
    router_bias: Buf,
    gu: ExpertSide,
    dn: ExpertSide,
    expert_layout: Buf,
    k_dyn: Option<Matrix>,
    v_dyn: Option<Matrix>,
    k_conv: Buf,
    v_conv: Buf,
    q_scale: Buf,
    rel_scale: Buf,
    rel_proj: Buf,
    rel_extent: u32,
    window: u32,
    norm_q: Buf,
    norm_k: Buf,
    norm_v: Buf,
    mlp_norm: Buf,
    attn_conv: Buf,
    mlp_conv: Buf,
    attn_q: Option<Buf>,
    n_attn_q: u32,
    mlp_q: Buf,
    ctrl: Option<[Ctrl; 4]>,
}

/// Per layer-application state: KV cache and the four conv histories.
struct AppState {
    k: Buf,
    v: Buf,
    cap: u32,
    hk: Buf,
    hv: Buf,
    ha: Buf,
    hm: Buf,
}

/// Activation buffers for up to `tm` tokens.
struct Acts {
    cur: Buf,
    embedded: Buf,
    blocks: Buf, // [4][tm][D]
    prev: Buf,   // [2][tm][D]: previous pass block (layer core_end - block input) and output
    ares: [Buf; 3],
    msg: [Buf; 4],
    gated: [Buf; 4],
    x: [Buf; 3],  // normalised q, k, v inputs
    xr: [Buf; 3], // the same, rotated
    cat: [Buf; 4],
    g64: [Buf; 4],
    fg: [Buf; 4],
    lora: Buf,
    q: Buf,
    klin: Buf,
    vlin: Buf,
    kc: Buf,
    vc: Buf,
    dk: Buf,
    dv: Buf,
    rs: Buf,
    sinks: Buf,
    gate: Buf,
    ao: Buf,
    part: Buf,
    go: Buf,  // gated attention output
    gor: Buf, // rotated
    o: Buf,
    c: Buf,
    resid: Buf,
    m: Buf,
    xm: Buf,
    xmr: Buf,
    rlog: Buf,
    ids: Buf,
    wts: Buf,
    sorted: Buf,
    jobs: Buf,
    args: Buf,
    h: Buf,    // [assignment][2 I] gate and up activations
    act: Buf,  // [assignment][I]
    actr: Buf, // rotated
    y2: Buf,   // [assignment][D]
    mo: Buf,
    mc: Buf,
    fin: Buf,
    finn: Buf,
    finr: Buf,
    rows: Buf,
    logits: Buf,
    logit_stage: Buf,
    dbg_stage: Buf,
}

/// The output head: four tiers of rows in frequency order.
struct Head {
    rot: Rot,
    t1: QMatrix,
    t2: QMatrix,
    t3: QMatrix,
    t0: Matrix,
    row_of: Buf,
}

/// Decode tables bound by the quantised kernels.
struct Tables {
    nf4: Buf, // byte -> two weights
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
    final_norm: Buf,
    final_q: Buf,
    msg_q: Buf, // [loop layers][4][D] (q, k, v, mlp)
    head: Head,
    tables: Tables,
    ones: Buf,
    zeros: Buf,
    apps: Vec<AppState>,
    acts: Acts,
    pub tm: usize,
    pub ctx: usize,
    pub n_vocab: usize,
    /// Debug: capture each layer application's output.
    pub dump: Option<Vec<Vec<f32>>>,
    /// Conv histories copied at `snap_pos` (KV caches are position-addressed and need no copy).
    snap: Buf,
    pub snap_pos: Option<usize>,
    rewind_window: usize,
}

pub struct ModelOptions {
    pub ctx: usize,
    pub chunk: usize,
    pub rewind_slack: usize,
}

const D: usize = 2304;
const MAX_SPLITS: usize = 64;
/// Largest prefill chunk: keeps the expert dispatch below 65535 workgroups.
pub const MAX_CHUNK: usize = 1024;
/// Layer applications per submission while prefilling (OS watchdogs reset long submissions).
const APPS_PER_SUBMIT: usize = 6;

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
            let k_conv = ld.vec(&format!("{a}k_proj.sconv.{conv}"))?;
            let v_conv = ld.vec(&format!("{a}v_proj.sconv.{conv}"))?;
            let (k_dyn, v_dyn) = if full {
                (Some(ld.mat(&format!("{a}k_proj.sconv.weight_proj.weight"))?), Some(ld.mat(&format!("{a}v_proj.sconv.weight_proj.weight"))?))
            } else {
                (None, None)
            };
            let norm = |n: &str| ld.vec(&format!("{p}{}input_layernorm.weight", if full { n } else { "" }));
            let (norm_q, norm_k, norm_v) = (norm("q_")?, norm("k_")?, norm("v_")?);
            let (attn_q, n_attn_q) = if l > 0 {
                let v = w.f32s(&format!("{p}attention_input.query"))?;
                (Some(gpu.storage_init("attention_input", f32_bytes(&v))), (v.len() / D) as u32)
            } else {
                (None, 0)
            };
            let in_loop = l >= lc.core_start && l < lc.core_end;
            let ctrl = if in_loop {
                let c = |n: &str| -> Result<Ctrl> {
                    let b = format!("{p}{n}_message_gate.");
                    Ok(Ctrl { down: ld.mat(&format!("{b}down_proj.weight"))?, fg: ld.mat_cat(&[&format!("{b}forget_gate_proj.weight"), &format!("{b}message_gate_proj.weight")])? })
                };
                Some([c("q")?, c("k")?, c("v")?, c("mlp")?])
            } else {
                None
            };
            let side = |s: &str| -> Result<ExpertSide> {
                Ok(ExpertSide { pay: ld.raw(&format!("L{l:02}.moe.{s}_pay"))?, alpha: ld.raw(&format!("L{l:02}.moe.{s}_al"))?, rot: ld.rot(&format!("L{l:02}."), &format!(".{s}"))? })
            };
            let rel_extent = if full { cfg.rel_extent } else { cfg.sliding_window_size } as u32;
            layers.push(LayerW {
                full,
                rot_in: ld.rot(&format!("L{l:02}."), ".attn_in")?,
                rot_o: ld.rot(&format!("L{l:02}."), ".o_in")?,
                wq: ld.attn(l, "q", 3072, 2304)?,
                wk: ld.attn(l, "k", 1024, 2304)?,
                wv: ld.attn(l, "v", 1024, 2304)?,
                wr: ld.attn(l, "rel", 384, 2304)?,
                wgate: ld.attn(l, "og", 3072, 2304)?,
                wo: ld.attn(l, "o", 2304, 3072)?,
                wsink: ld.mat(&format!("{a}sink_proj.weight"))?,
                router: ld.mat(&format!("{p}mlp.gate.weight"))?,
                router_bias: gpu.storage_init("router_bias", f32_bytes(&bias[l * ne..(l + 1) * ne])),
                gu: side("gu")?,
                dn: side("dn")?,
                expert_layout: ld.raw(&format!("L{l:02}.moe.meta"))?,
                k_dyn,
                v_dyn,
                k_conv,
                v_conv,
                q_scale: ld.vec(&format!("{a}q_proj.norm.scale"))?,
                rel_scale: ld.vec(&format!("{a}relative_position_bias.norm.scale"))?,
                rel_proj: ld.vec(&format!("{a}relative_position_bias.proj"))?,
                rel_extent,
                window: if full { 0 } else { cfg.sliding_window_size as u32 },
                norm_q,
                norm_k,
                norm_v,
                mlp_norm: ld.vec(&format!("{p}post_attention_layernorm.weight"))?,
                attn_conv: ld.vec(&format!("{p}post_attention_convolution.conv1d.weight"))?,
                mlp_conv: ld.vec(&format!("{p}post_mlp_convolution.conv1d.weight"))?,
                attn_q,
                n_attn_q,
                mlp_q: ld.vec(&format!("{p}mlp_input.query"))?,
                ctrl,
            });
        }
        let n_loop = lc.core_end - lc.core_start;
        let n_vocab = cfg.unpadded_vocab_size;
        let hm = w.head;
        let t = |fmt, name: &str, sc: &str, rows: usize| -> Result<QMatrix> {
            Ok(QMatrix { fmt, pay: ld.raw(&format!("head.{name}_pay"))?, scales: ld.raw(&format!("head.{name}_{sc}"))?, cols: D as u32, rows: rows as u32, lora: None })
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
        let tables = Tables {
            nf4: gpu.storage_init("nf4", f32_bytes(&pairs)),
            nf5: gpu.storage_init("nf5", f32_bytes(&codec::table(&codec::NF5_BITS))),
            nf3: gpu.storage_init("nf3", f32_bytes(&codec::table(&codec::NF3_BITS))),
            experts: ld.raw("exp_lut_i8")?,
            vocab: ld.raw("vocab_lut_i8")?,
        };
        tracing::info!("weights uploaded in {:.1} s", t0.elapsed().as_secs_f64());

        // per-application state
        let n_apps = Self::app_count(cfg);
        let mut apps = Vec::new();
        for app in 0..n_apps {
            let layer = if app < cfg.num_hidden_layers { app } else { lc.core_start + (app - cfg.num_hidden_layers) % n_loop };
            let full = !cfg.is_local(layer);
            let cap = if full { opts.ctx } else { (cfg.sliding_window_size + opts.chunk + opts.rewind_slack).min(opts.ctx) } as u32;
            let kv_bytes = cfg.num_key_value_heads as u64 * cap as u64 * 128 * 2;
            let kvh = cfg.num_key_value_heads * 128;
            apps.push(AppState {
                k: gpu.storage("kcache", kv_bytes),
                v: gpu.storage("vcache", kv_bytes),
                cap,
                hk: gpu.storage("hist", (4 * kvh * 4) as u64),
                hv: gpu.storage("hist", (4 * kvh * 4) as u64),
                ha: gpu.storage("hist", (4 * D * 4) as u64),
                hm: gpu.storage("hist", (4 * D * 4) as u64),
            });
        }
        let tm = opts.chunk;
        let f = |n: usize| gpu.storage("act", (n * 4) as u64);
        let topk = cfg.num_experts_per_tok;
        let a = tm * topk;
        let inter = cfg.intermediate_size;
        let quad = |n: usize| [f(n), f(n), f(n), f(n)];
        let trip = |n: usize| [f(n), f(n), f(n)];
        let acts = Acts {
            cur: f(tm * D),
            embedded: f(tm * D),
            blocks: f(4 * tm * D),
            prev: f(2 * tm * D),
            ares: trip(tm * D),
            msg: quad(tm * D),
            gated: quad(tm * D),
            x: trip(tm * D),
            xr: trip(tm * D),
            cat: quad(tm * 2 * D),
            g64: quad(tm * 64),
            fg: quad(tm * 2 * D),
            lora: f(tm * 32),
            q: f(tm * 3072),
            klin: f(tm * 1024),
            vlin: f(tm * 1024),
            kc: f(tm * 1024),
            vc: f(tm * 1024),
            dk: f(tm * 32),
            dv: f(tm * 32),
            rs: f(tm * 384),
            sinks: f(tm * 32),
            gate: f(tm * 3072),
            ao: f(tm * 3072),
            part: f(24 * 8 * MAX_SPLITS * 130),
            go: f(tm * 3072),
            gor: f(tm * 3072),
            o: f(tm * D),
            c: f(tm * D),
            resid: f(tm * D),
            m: f(tm * D),
            xm: f(tm * D),
            xmr: f(tm * D),
            rlog: f(tm * ne),
            ids: f(a),
            wts: f(a),
            sorted: f(a),
            jobs: f((a / BATCH as usize + ne) * 4),
            args: f(4),
            h: f(a * 2 * inter),
            act: f(a * inter),
            actr: f(a * inter),
            y2: f(a * D),
            mo: f(tm * D),
            mc: f(tm * D),
            fin: f(D),
            finn: f(D),
            finr: f(D),
            rows: f(n_vocab),
            logits: f(n_vocab),
            logit_stage: gpu.readback_buffer((n_vocab * 4) as u64),
            dbg_stage: gpu.readback_buffer((tm * D * 4) as u64),
        };
        let snap_bytes: u64 = apps.iter().map(|a| a.hk.size + a.hv.size + a.ha.size + a.hm.size).sum();
        let snap = gpu.storage("snapshot", snap_bytes);
        let ones = gpu.storage_init("ones", f32_bytes(&vec![1.0f32; 2 * D]));
        let zeros = gpu.storage("zeros", 64 * 4);
        tracing::info!("model GPU buffers: {:.2} GB", crate::metrics::GPU_BYTES.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9);
        Ok(Self {
            cfg: cfg.clone(),
            layers,
            embed_norm: ld.vec("side.embed_tokens.embed_norm.weight")?,
            final_norm: ld.vec("side.norm.weight")?,
            final_q: ld.vec("side.final_input.query")?,
            msg_q: ld.vec("side.message_input.query")?,
            head,
            tables,
            ones,
            zeros,
            embedding: Embedding::load(&w)?,
            apps,
            acts,
            tm,
            ctx: opts.ctx,
            n_vocab,
            w,
            dump: None,
            snap,
            snap_pos: None,
            rewind_window: opts.chunk + opts.rewind_slack,
        })
    }

    fn hist_bufs(&self) -> impl Iterator<Item = &Buf> {
        self.apps.iter().flat_map(|a| [&a.hk, &a.hv, &a.ha, &a.hm])
    }

    /// Remember the conv state at position `pos` (call when the model has consumed `pos` rows).
    pub fn snapshot(&mut self, gpu: &Gpu, pos: usize) {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let mut off = 0;
        for b in self.hist_bufs() {
            enc.copy_buffer_to_buffer(&b.raw, 0, &self.snap.raw, off, b.size);
            off += b.size;
        }
        gpu.queue.submit([enc.finish()]);
        self.snap_pos = Some(pos);
    }

    /// Rewind to the snapshot if the sliding-window rings still hold its keys; `cur` is the
    /// number of rows consumed so far.
    pub fn restore(&mut self, gpu: &Gpu, cur: usize) -> Option<usize> {
        let sp = self.snap_pos?;
        if sp > cur || cur - sp > self.rewind_window {
            return None;
        }
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let mut off = 0;
        for b in self.hist_bufs() {
            enc.copy_buffer_to_buffer(&self.snap.raw, off, &b.raw, 0, b.size);
            off += b.size;
        }
        gpu.queue.submit([enc.finish()]);
        Some(sp)
    }

    /// Forget all sequence state (conv histories are zeroed; KV caches are masked by position).
    pub fn reset(&mut self, gpu: &Gpu) {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for b in self.hist_bufs() {
            enc.clear_buffer(&b.raw, 0, None);
        }
        gpu.queue.submit([enc.finish()]);
        self.snap_pos = None;
    }

    // ---------------------------------------------------------------- dispatch helpers

    fn matmul(&self, gpu: &mut Gpu, rec: &mut Recorder, w: &Matrix, x: &Buf, y: &Buf, t: u32) {
        self.matmul_at(gpu, rec, w, x, y, t, 0);
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_at(&self, gpu: &mut Gpu, rec: &mut Recorder, w: &Matrix, x: &Buf, y: &Buf, t: u32, y_off: u32) {
        let (n, k) = (w.n, w.k);
        if t == 1 {
            gpu.dispatch(rec, K::Gemv, &[k, n, 0, y_off], &[x.all(), w.buf.all(), y.all()], grid(n.div_ceil(4)));
        } else {
            let (tn, tm) = (n.div_ceil(64), t.div_ceil(64));
            gpu.dispatch(rec, K::Gemm, &[t, k, n, k, n, y_off, tn], &[x.all(), w.buf.all(), y.all()], grid(tn * tm));
        }
    }

    fn rotate(&self, gpu: &mut Gpu, rec: &mut Recorder, r: &Rot, x: &Buf, y: &Buf, t: u32) {
        gpu.dispatch(rec, K::Rot, &[t, r.k, r.n], &[x.all(), r.sg.all(), r.q.all(), y.all()], grid(t * r.k));
    }

    /// Low-rank part `z = B x` of matrices that carry a correction (`x` unrotated).
    fn lora_in(&self, gpu: &mut Gpu, rec: &mut Recorder, w: &QMatrix, x: &Buf, t: u32) {
        if let Some((b, _)) = &w.lora {
            self.matmul(gpu, rec, b, x, &self.acts.lora, t);
        }
    }

    /// y[t, y_off..] = W x for rotated inputs `x`; `lora_in` must have run if `w` is corrected.
    #[allow(clippy::too_many_arguments)]
    fn qmatmul(&self, gpu: &mut Gpu, rec: &mut Recorder, w: &QMatrix, x: &Buf, y: &Buf, t: u32, y_off: u32) {
        let blocks = w.rows / 32;
        let lut = match w.fmt {
            Fmt::Nf4 => &self.tables.nf4,
            Fmt::Nf5 => &self.tables.nf5,
            Fmt::Nf3 => &self.tables.nf3,
            Fmt::Head => &self.tables.vocab,
            Fmt::Expert => &self.tables.experts,
        };
        let mut bufs = vec![x.all(), w.pay.all(), w.scales.all(), lut.all(), y.all()];
        if w.fmt == Fmt::Nf4 {
            bufs.push(w.lora.as_ref().map_or(&self.zeros, |l| &l.1).all());
            bufs.push(self.acts.lora.all());
        }
        let params = [w.cols, blocks, t, w.cols, w.rows, y_off, w.lora.is_some() as u32];
        gpu.dispatch(rec, K::Q(w.fmt, t > 1), &params, &bufs, grid(blocks * t.div_ceil(BATCH)));
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm(&self, gpu: &mut Gpu, rec: &mut Recorder, x: &Buf, w: &Buf, y: &Buf, t: u32, y_stride: u32, y_off: u32) {
        let eps = self.cfg.rms_norm_eps as f32;
        let ws = 0u32;
        gpu.dispatch(rec, K::RmsNorm, &[t, D as u32, D as u32, y_stride, 0, y_off, eps.to_bits(), ws], &[x.all(), w.all(), y.all()], grid(t));
    }

    #[allow(clippy::too_many_arguments)]
    fn ew(&self, gpu: &mut Gpu, rec: &mut Recorder, mode: u32, n: u32, a: &Buf, b: &Buf, c: &Buf, y: &Buf) {
        gpu.dispatch(rec, K::Ew, &[n, mode, D as u32, 0, 0, 0], &[a.all(), b.all(), c.all(), y.all()], grid(n.div_ceil(256)));
    }


    /// Attention residual over block slots (`nb` slots 0..nb or an explicit list) and `cur`.
    #[allow(clippy::too_many_arguments)]
    fn attn_res(&self, gpu: &mut Gpu, rec: &mut Recorder, blocks: &Buf, slots: &[u32], cur: &Buf, cur_off: u32, queries: &Buf, q_off: u32, nq: u32, out: &[&Buf], t: u32) {
        let packed = slots.iter().enumerate().fold(0u32, |acc, (i, &s)| acc | (s << (4 * i)));
        let slot_stride = (self.tm * D) as u32;
        // outputs are separate buffers; write them via one dispatch per query
        for qi in 0..nq as usize {
            gpu.dispatch(
                rec,
                K::AttnRes,
                &[t, D as u32, slots.len() as u32, 1, packed, q_off + (qi * D) as u32, slot_stride, 0, 1e-6f32.to_bits(), cur_off, 0],
                &[blocks.all(), cur.all(), queries.all(), out[qi].all()],
                grid(t),
            );
        }
    }

    /// Message gates `(slot, h)`: y = (1 - tanh(f)) h + tanh(g) m, [f | g] = fg(down([rms(h), rms(m)])).
    /// Stages of independent gates are interleaved so that they can overlap on the GPU.
    fn msg_gates(&self, gpu: &mut Gpu, rec: &mut Recorder, ctrl: &[Ctrl; 4], jobs: &[(usize, &Buf)], t: u32) {
        let a = &self.acts;
        let d = D as u32;
        for &(i, h) in jobs {
            self.rmsnorm(gpu, rec, h, &self.ones, &a.cat[i], t, 2 * d, 0);
        }
        for &(i, _) in jobs {
            self.rmsnorm(gpu, rec, &a.msg[i], &self.ones, &a.cat[i], t, 2 * d, d);
        }
        for &(i, _) in jobs {
            self.matmul(gpu, rec, &ctrl[i].down, &a.cat[i], &a.g64[i], t);
        }
        for &(i, _) in jobs {
            self.matmul(gpu, rec, &ctrl[i].fg, &a.g64[i], &a.fg[i], t);
        }
        for &(i, h) in jobs {
            self.ew(gpu, rec, 2, t * d, h, &a.msg[i], &a.fg[i], &a.gated[i]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, gpu: &mut Gpu, rec: &mut Recorder, x: &Buf, hist: &Buf, w: &Buf, dw: Option<&Buf>, y: &Buf, c: u32, t: u32, pos0: u32) {
        let dynamic = dw.is_some() as u32;
        let dwb = dw.unwrap_or(&self.zeros);
        gpu.dispatch(rec, K::Conv, &[t, c, pos0, dynamic, 128, 32, c, 0], &[x.all(), hist.all(), w.all(), dwb.all(), y.all()], grid((t * c).div_ceil(256)));
        gpu.dispatch(rec, K::ConvHist, &[t, c, pos0, c, 0], &[x.all(), hist.all()], grid((t.min(4) * c).div_ceil(256)));
    }

    #[allow(clippy::too_many_arguments)]
    fn scaled_clip(&self, gpu: &mut Gpu, rec: &mut Recorder, x: &Buf, scale: &Buf, t: u32, h: u32, dh: u32, thr: f64, log_scale: bool, pos0: u32) {
        let c = &self.cfg;
        gpu.dispatch(
            rec,
            K::ScaledClip,
            &[t, h, dh, h * dh, 0, 1, (thr as f32).to_bits(), log_scale as u32, (c.log_scaling_alpha as f32).to_bits(), (c.log_scaling_n_floor as f32).to_bits(), pos0],
            &[scale.all(), x.all()],
            grid(t * h),
        );
    }

    // ---------------------------------------------------------------- forward

    /// Run `t` new rows (embeddings already normed/injected, in `acts.cur`) at positions pos0..
    /// Returns the logits of the last row if `logits`.
    fn run_stack(&mut self, gpu: &mut Gpu, mut rec: Recorder, t: u32, pos0: u32, logits: bool) -> Result<Option<Vec<f32>>> {
        let lc = self.cfg.loop_config.clone();
        let n_layers = self.cfg.num_hidden_layers;
        let mut n_apps = 0;
        for l in 0..lc.core_start {
            rec = self.layer(gpu, rec, l, 0, t, pos0)?;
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
                rec = self.layer(gpu, rec, l, pass, t, pos0)?;
                self.pace(gpu, &mut rec, &mut n_apps, t);
            }
        }
        for l in lc.core_end..n_layers {
            rec = self.layer(gpu, rec, l, 0, t, pos0)?;
            self.pace(gpu, &mut rec, &mut n_apps, t);
        }
        if !logits {
            gpu.submit(rec);
            return Ok(None);
        }
        // final: attention residual over the 4 blocks + cur (last row only), norm, unembed
        let a = &self.acts;
        let packed = (0u32..4).fold(0u32, |acc, s| acc | (s << (4 * s)));
        gpu.dispatch(
            &mut rec,
            K::AttnRes,
            &[1, D as u32, 4, 1, packed, 0, (self.tm * D) as u32, 0, 1e-6f32.to_bits(), 0, t - 1],
            &[a.blocks.all(), a.cur.all(), self.final_q.all(), a.fin.all()],
            grid(1),
        );
        let eps = self.cfg.rms_norm_eps as f32;
        gpu.dispatch(&mut rec, K::RmsNorm, &[1, D as u32, D as u32, D as u32, 0, 0, eps.to_bits(), 0], &[a.fin.all(), self.final_norm.all(), a.finn.all()], grid(1));
        let h = &self.head;
        self.rotate(gpu, &mut rec, &h.rot, &a.finn, &a.finr, 1);
        self.qmatmul(gpu, &mut rec, &h.t1, &a.finr, &a.rows, 1, 0);
        self.qmatmul(gpu, &mut rec, &h.t2, &a.finr, &a.rows, 1, h.t1.rows);
        self.qmatmul(gpu, &mut rec, &h.t3, &a.finr, &a.rows, 1, h.t1.rows + h.t2.rows);
        self.matmul_at(gpu, &mut rec, &h.t0, &a.finn, &a.rows, 1, h.t1.rows + h.t2.rows + h.t3.rows);
        let n = self.n_vocab as u32;
        let cap = (self.cfg.final_logit_softcapping as f32).to_bits();
        gpu.dispatch(&mut rec, K::Head, &[n, cap], &[a.rows.all(), h.row_of.all(), a.logits.all()], grid(n.div_ceil(256)));
        let bytes = n as u64 * 4;
        gpu.copy_at_end(&mut rec, &a.logits, 0, &a.logit_stage, 0, bytes);
        gpu.submit(rec);
        Ok(Some(bytemuck::cast_slice(&gpu.read(&a.logit_stage, bytes)?).to_vec()))
    }

    /// While prefilling, submit every few layer applications to keep submissions short.
    fn pace(&self, gpu: &Gpu, rec: &mut Recorder, n_apps: &mut usize, t: u32) {
        *n_apps += 1;
        if t > 1 && *n_apps % APPS_PER_SUBMIT == 0 {
            gpu.flush(rec);
        }
    }

    fn layer(&mut self, gpu: &mut Gpu, mut rec: Recorder, l: usize, pass: usize, t: u32, pos0: u32) -> Result<Recorder> {
        let app = self.app_index(l, pass);
        let lc = &self.cfg.loop_config;
        let block = self.cfg.n_layers_per_attn_res_block;
        let d = D as u32;
        let n = t * d;
        let so = (self.tm * D) as u32;
        let lw = &self.layers[l];
        let a = &self.acts;
        let st = &self.apps[app];
        let nb_before = l.div_ceil(block);
        let boundary = l % block == 0;
        let slots_before: Vec<u32> = (0..nb_before as u32).collect();
        let ctrl = if pass > 0 { Some(lw.ctrl.as_ref().context("loop layer without message gates")?) } else { None };

        // ---- attention inputs: up to three different sources for q, k and v
        if pass > 0 {
            let qoff = (l - lc.core_start) as u32 * 4 * d;
            self.attn_res(gpu, &mut rec, &a.prev, &[0], &a.prev, so, &self.msg_q, qoff, 4, &[&a.msg[0], &a.msg[1], &a.msg[2], &a.msg[3]], t);
        }
        let mut src: [&Buf; 3] = [&a.cur; 3];
        if let Some(qb) = &lw.attn_q {
            let nq = lw.n_attn_q;
            let out = [&a.ares[0], &a.ares[1], &a.ares[2]];
            self.attn_res(gpu, &mut rec, &a.blocks, &slots_before, &a.cur, 0, qb, 0, nq, &out[..nq as usize], t);
            src = if nq == 3 { out } else { [out[0]; 3] };
        }
        if let Some(c) = ctrl {
            self.msg_gates(gpu, &mut rec, c, &[(0, src[0]), (1, src[1]), (2, src[2])], t);
            src = [&a.gated[0], &a.gated[1], &a.gated[2]];
        }
        // local layers without messages feed one normalised input to all projections
        let distinct = if lw.full || ctrl.is_some() { 3 } else { 1 };
        let norms = [&lw.norm_q, &lw.norm_k, &lw.norm_v];
        for i in 0..distinct {
            self.rmsnorm(gpu, &mut rec, src[i], norms[i], &a.x[i], t, d, 0);
        }
        for i in 0..distinct {
            self.rotate(gpu, &mut rec, &lw.rot_in, &a.x[i], &a.xr[i], t);
        }
        let at = |i: usize| if distinct == 3 { i } else { 0 };
        let (xq, xk, xv) = (&a.x[0], &a.x[at(1)], &a.x[at(2)]);
        let (xqr, xkr, xvr) = (&a.xr[0], &a.xr[at(1)], &a.xr[at(2)]);

        // ---- attention
        let c = &self.cfg;
        let nh = c.num_attention_heads as u32;
        let nkv = c.num_key_value_heads as u32;
        self.lora_in(gpu, &mut rec, &lw.wq, xq, t);
        self.matmul(gpu, &mut rec, &lw.wsink, xq, &a.sinks, t);
        if lw.full {
            self.matmul(gpu, &mut rec, lw.k_dyn.as_ref().unwrap(), xk, &a.dk, t);
            self.matmul(gpu, &mut rec, lw.v_dyn.as_ref().unwrap(), xv, &a.dv, t);
        }
        self.qmatmul(gpu, &mut rec, &lw.wr, xqr, &a.rs, t, 0);
        self.qmatmul(gpu, &mut rec, &lw.wgate, xqr, &a.gate, t, 0);
        self.qmatmul(gpu, &mut rec, &lw.wk, xkr, &a.klin, t, 0);
        self.qmatmul(gpu, &mut rec, &lw.wv, xvr, &a.vlin, t, 0);
        self.qmatmul(gpu, &mut rec, &lw.wq, xqr, &a.q, t, 0);
        self.scaled_clip(gpu, &mut rec, &a.q, &lw.q_scale, t, nh, 128, c.qk_l2_clip_threshold, lw.full, pos0);
        self.scaled_clip(gpu, &mut rec, &a.rs, &lw.rel_scale, t, nh, 16, c.rel_l2_clip_threshold, lw.full, pos0);
        let kvw = nkv * 128;
        let (dk, dv) = if lw.full { (Some(&a.dk), Some(&a.dv)) } else { (None, None) };
        self.conv(gpu, &mut rec, &a.klin, &st.hk, &lw.k_conv, dk, &a.kc, kvw, t, pos0);
        self.conv(gpu, &mut rec, &a.vlin, &st.hv, &lw.v_conv, dv, &a.vc, kvw, t, pos0);
        let thr = (c.qk_l2_clip_threshold as f32).to_bits();
        let eps = (c.rms_norm_eps as f32).to_bits();
        gpu.dispatch(&mut rec, K::KvStore, &[t, nkv, pos0, st.cap, 0, thr, eps, kvw], &[a.kc.all(), st.k.all()], grid(t * nkv));
        gpu.dispatch(&mut rec, K::KvStore, &[t, nkv, pos0, st.cap, 1, thr, eps, kvw], &[a.vc.all(), st.v.all()], grid(t * nkv));
        let qblocks = t.div_ceil(8);
        let scale = (1.0f32 / 128f32.sqrt()).to_bits();
        // split-K over the key range for short query blocks (decode)
        let last = pos0 + t - 1;
        let first = if lw.window > 0 { (pos0 + 1).saturating_sub(lw.window) } else { 0 } / 32 * 32;
        let span = last + 1 - first;
        let (splits, split_len) = if t <= 8 && span > 256 {
            let s = span.div_ceil(256).min(MAX_SPLITS as u32);
            (s, span.div_ceil(s).next_multiple_of(32))
        } else {
            (1, span)
        };
        gpu.dispatch(
            &mut rec,
            K::Attention,
            &[t, nh, nkv, pos0, st.cap, lw.window, lw.rel_extent, scale, nh * 128, nh * 16, nh, qblocks, splits, split_len],
            &[a.q.all(), st.k.all(), st.v.all(), a.rs.all(), lw.rel_proj.all(), a.sinks.all(), a.ao.all(), a.part.all()],
            grid(nh * qblocks * splits),
        );
        if splits > 1 {
            gpu.dispatch(&mut rec, K::AttnCombine, &[t, nh, splits, nh], &[a.part.all(), a.sinks.all(), a.ao.all()], grid(t * nh));
        }
        self.ew(gpu, &mut rec, 1, t * nh * 128, &a.ao, &a.gate, &a.gate, &a.go);
        self.lora_in(gpu, &mut rec, &lw.wo, &a.go, t);
        self.rotate(gpu, &mut rec, &lw.rot_o, &a.go, &a.gor, t);
        self.qmatmul(gpu, &mut rec, &lw.wo, &a.gor, &a.o, t, 0);
        self.conv(gpu, &mut rec, &a.o, &st.ha, &lw.attn_conv, None, &a.c, D as u32, t, pos0);

        // ---- residual / block boundary
        if boundary {
            gpu.copy_inline(&mut rec, &a.cur, 0, &a.blocks, ((l / block) as u32 * so * 4) as u64, (n * 4) as u64);
            gpu.copy_inline(&mut rec, &a.c, 0, &a.resid, 0, (n * 4) as u64);
        } else {
            self.ew(gpu, &mut rec, 0, n, &a.cur, &a.c, &a.c, &a.resid);
        }
        let nb_after = if boundary { l / block + 1 } else { nb_before };
        let slots_after: Vec<u32> = (0..nb_after as u32).collect();
        self.attn_res(gpu, &mut rec, &a.blocks, &slots_after, &a.resid, 0, &lw.mlp_q, 0, 1, &[&a.m], t);
        let mut msrc = &a.m;
        if let Some(c) = ctrl {
            self.msg_gates(gpu, &mut rec, c, &[(3, msrc)], t);
            msrc = &a.gated[3];
        }
        self.rmsnorm(gpu, &mut rec, msrc, &lw.mlp_norm, &a.xm, t, d, 0);

        // ---- mixture of experts
        self.moe(gpu, &mut rec, lw, t);
        self.conv(gpu, &mut rec, &a.mo, &st.hm, &lw.mlp_conv, None, &a.mc, d, t, pos0);
        self.ew(gpu, &mut rec, 0, n, &a.resid, &a.mc, &a.mc, &a.cur);

        if self.dump.is_some() {
            gpu.copy_at_end(&mut rec, &a.cur, 0, &a.dbg_stage, 0, (n * 4) as u64);
            gpu.submit(rec);
            let b = gpu.read(&self.acts.dbg_stage, (n * 4) as u64)?;
            self.dump.as_mut().unwrap().push(bytemuck::cast_slice::<u8, f32>(&b).to_vec());
            rec = gpu.recorder();
        }
        Ok(rec)
    }

    /// Route `xm` and run the selected experts into `mo`. A single token runs its experts
    /// directly; a chunk is grouped by expert on the GPU, which also sizes the dispatches.
    fn moe(&self, gpu: &mut Gpu, rec: &mut Recorder, lw: &LayerW, t: u32) {
        let c = &self.cfg;
        let a = &self.acts;
        let d = D as u32;
        let (ne, topk, inter) = (c.n_routed_experts as u32, c.num_experts_per_tok as u32, c.intermediate_size as u32);
        let na = t * topk;
        self.matmul(gpu, rec, &lw.router, &a.xm, &a.rlog, t);
        self.rotate(gpu, rec, &lw.gu.rot, &a.xm, &a.xmr, t);
        gpu.dispatch(rec, K::Router, &[t, ne, topk, (c.route_scale as f32).to_bits()], &[a.rlog.all(), lw.router_bias.all(), a.ids.all(), a.wts.all()], grid(t));
        let batched = t > 1;
        if batched {
            gpu.dispatch(rec, K::MoeGroup, &[na, BATCH, EXPERT_BLOCKS], &[a.ids.all(), a.sorted.all(), a.jobs.all(), a.args.all()], grid(1));
        }
        let side = |gpu: &mut Gpu, rec: &mut Recorder, side: u32, s: &ExpertSide, x: &Buf, cols: u32, y: &Buf| {
            let params = [cols, EXPERT_BLOCKS, t, cols, d, 0, 0, side, topk];
            let mut bufs = vec![x.all(), s.pay.all(), s.alpha.all(), self.tables.experts.all(), y.all(), lw.expert_layout.all()];
            let wg = if batched {
                bufs.extend([a.jobs.all(), a.sorted.all()]);
                Wg::Indirect(a.args.raw.clone())
            } else {
                bufs.push(a.ids.all());
                grid(na * EXPERT_BLOCKS).into()
            };
            gpu.dispatch(rec, K::Q(Fmt::Expert, batched), &params, &bufs, wg);
        };
        side(gpu, rec, 0, &lw.gu, &a.xmr, d, &a.h);
        let caps = [(c.mlp_gate_softcap as f32).to_bits(), (c.mlp_up_softcap as f32).to_bits()];
        gpu.dispatch(rec, K::Swiglu, &[na, inter, caps[0], caps[1]], &[a.h.all(), a.act.all()], grid((na * inter).div_ceil(256)));
        self.rotate(gpu, rec, &lw.dn.rot, &a.act, &a.actr, na);
        side(gpu, rec, 1, &lw.dn, &a.actr, inter, &a.y2);
        gpu.dispatch(rec, K::MoeCombine, &[t, d, topk], &[a.y2.all(), a.wts.all(), a.mo.all()], grid((t * d).div_ceil(256)));
    }

    /// Run `tokens` at positions pos0..; returns the soft-capped logits of the last one.
    pub fn forward(&mut self, gpu: &mut Gpu, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<Option<Vec<f32>>> {
        let t = tokens.len();
        assert!(t >= 1 && t <= self.tm, "chunk of {t} rows exceeds the prefill chunk size {}", self.tm);
        if pos0 + t > self.ctx {
            bail!("context length {} exceeded", self.ctx);
        }
        let mut rows = Vec::with_capacity(t * D);
        for &id in tokens {
            rows.extend(self.embedding.row(&self.w, id)?);
        }
        gpu.queue.write_buffer(&self.acts.embedded.raw, 0, f32_bytes(&rows));
        let mut rec = gpu.recorder();
        self.rmsnorm(gpu, &mut rec, &self.acts.embedded, &self.embed_norm, &self.acts.cur, t as u32, D as u32, 0);
        self.run_stack(gpu, rec, t as u32, pos0 as u32, want_logits)
    }
}
