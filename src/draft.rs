//! The speculative decoding head (`Neutrino-2-Draft`): a three-layer transformer that reads hidden
//! states of the main model and proposes the next tokens. See `docs/FORMAT.md`.

use crate::gpu::{Buf, Gpu, K, Recorder, SHORT, Slice, grid};
use crate::model::{D, Head, QMatrix, f32_bytes, gemv};
use crate::qmat::{BATCH, Fmt};
use crate::weights::{RawEntry, Tensors, open_container};
use anyhow::{Result, bail};
use serde::Deserialize;
use std::path::{Path, PathBuf};

pub const DRAFT_REPO: &str = "FermionResearch/Neutrino-2-Draft";
pub const DRAFT_FILE: &str = "neutrino-2-draft-mac-v4.weights";
/// Subdirectory of the model directory that holds the head and its licence.
pub const DRAFT_DIR: &str = "draft";
/// Tokens the head can propose.
pub const VOCAB: usize = 32826;

#[derive(Deserialize, Clone, Debug)]
pub struct DraftConfig {
    pub arch: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub layer_windows: Vec<usize>,
    pub target_layer_ids: Vec<usize>,
    pub final_logit_softcapping: f32,
    pub rot_mode: String,
}

#[derive(Deserialize)]
struct Header {
    config: DraftConfig,
    entries: Vec<RawEntry>,
}

pub struct DraftWeights {
    tensors: Tensors,
    pub config: DraftConfig,
}

impl std::ops::Deref for DraftWeights {
    type Target = Tensors;
    fn deref(&self) -> &Tensors {
        &self.tensors
    }
}

pub fn path(model_dir: &Path) -> PathBuf {
    model_dir.join(DRAFT_DIR).join(DRAFT_FILE)
}

impl DraftWeights {
    pub fn open(model_dir: &Path) -> Result<Self> {
        let (map, h) = open_container::<Header>(&path(model_dir), &[b"FEAG3M01", b"FEAG3M02"], "a Neutrino-2 draft head")?;
        let c = &h.config;
        // the kernels and the CPU reference are written for this geometry
        if c.arch != "eagle3_v2_nf4_g128_v2"
            || (c.hidden_size, c.num_hidden_layers, c.intermediate_size) != (2304, 3, 9216)
            || (c.num_attention_heads, c.num_key_value_heads) != (24, 8)
            || c.target_layer_ids != [17, 29, 41, 48]
            || c.layer_windows.len() != 3
            || c.rot_mode != "none"
            || c.rope_theta != 1e6
            || c.rms_norm_eps != 1e-6
        {
            bail!("unsupported draft head {:?}", c.arch);
        }
        Ok(Self { tensors: Tensors::new(map, h.entries)?, config: h.config })
    }
}

const HEADS: usize = 24;
const KV_ROWS: u32 = 1024;
const MLP: u32 = 9216;

/// x = rmsnorm(x) * w
pub fn rms_scale(x: &mut [f32], w: &[f32], eps: f32) {
    let g = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter_mut().zip(w).for_each(|(x, w)| *x *= g * w);
}

struct Layer {
    in_norm: Buf,
    post_norm: Buf,
    /// Scales of the 128 head channels, followed by the rotary frequencies.
    q_norm: Buf,
    k_norm: Buf,
    k_norm_ctx: Buf,
    qkv: QMatrix,
    kv_ctx: QMatrix,
    o: QMatrix,
    gate_up: QMatrix,
    down: QMatrix,
    k: Buf,
    v: Buf,
    cap: u32,
    window: u32,
}

/// Weights used on the host: the input mix and the confidence estimate.
struct Host {
    /// Fusion weights of the first input times the tap norms, [4][D].
    mix: Vec<f32>,
    dflare_norm: Vec<f32>,
    gate_tgt: Vec<f32>,
    rec_norm: Vec<f32>,
    gate_rec: Vec<f32>,
    step_bias: Vec<f32>,
    vocab_ids: Vec<u32>,
    conf_w0: Vec<f32>, // [128][D + 3]
    conf_b0: Vec<f32>,
    conf_w2: Vec<f32>,
    conf_b2: f32,
    softcap: f32,
}

/// One proposed token.
pub struct Step {
    pub token: u32,
    /// Estimated probability that the main model agrees.
    pub confidence: f32,
    /// Over the head's vocabulary, before the soft cap.
    pub logits: Vec<f32>,
}

/// The head on the GPU. Its keys and values live in rings addressed by position: rows below the
/// context length come from the main model's hidden states (`append_context`), later ones from
/// drafting, and are overwritten as the context grows.
pub struct DraftHead {
    host: Host,
    layers: Vec<Layer>,
    mix: Buf,
    fuse_norm: Buf,
    norm: Buf,
    zeros: Buf,
    fused: Buf, // [3][tm][D]
    kv: Buf,    // [tm][2048]
    h: Buf,
    x: Buf,
    proj: Buf,
    ao: Buf,
    o: Buf,
    gu: Buf,
    act: Buf,
    hr: Buf,
    logits: Buf,
    stage: Buf,
}

fn nf4(gpu: &mut Gpu, rec: &mut Recorder, table: &Buf, zeros: &Buf, w: &QMatrix, x: Slice, y: &Buf, t: u32) {
    let blocks = w.rows / 32;
    let params = [w.cols, blocks, t, w.cols, w.y_stride, 0, 0, 0, 1, 0, 0];
    let batched = t > SHORT;
    let groups = if batched { t.div_ceil(BATCH) } else { t };
    gpu.dispatch(rec, K::Q(Fmt::Nf4, batched), &params, &[x, w.pay.all(), w.scales.all(), table.all(), y.all(), zeros.all(), zeros.all()], grid(blocks * groups));
}

impl DraftHead {
    /// `tm`: largest chunk; `slack`: rows the main model may rewind; `seqs`: sequence slots.
    pub fn load(gpu: &Gpu, w: &DraftWeights, tm: usize, ctx: usize, slack: usize, seqs: usize) -> Result<Self> {
        let f = |n: &str| w.f32s(n);
        let table = crate::codec::table(&crate::codec::NF4_BITS);
        if f("nf4_centroids")?.iter().zip(&table).any(|(a, b)| (a - b).abs() > 1e-3) {
            bail!("the draft head uses an unknown NF4 codebook");
        }
        let vec = |label: &str, v: &[f32]| gpu.storage_init(label, f32_bytes(v));
        let freqs: Vec<f32> = (0..64).map(|i| w.config.rope_theta.powf(-(i as f64) / 64.0) as f32).collect();
        let head_norm = |n: &str| -> Result<Buf> { Ok(vec("draft_norm", &[f(n)?, freqs.clone()].concat())) };
        // several matrices with equal width as one
        let mat = |names: &[String], cols: u32| -> Result<QMatrix> {
            let join = |s: &str| names.iter().map(|n| Ok(w.get(&format!("{n}.{s}"))?.data)).collect::<Result<Vec<_>>>().map(|v| v.concat());
            let (pay, sc) = (join("pay")?, join("sc")?);
            let rows = (sc.len() / 2) as u32 / (cols / 128);
            if pay.len() as u64 * 2 != rows as u64 * cols as u64 {
                bail!("{}: unexpected size", names[0]);
            }
            Ok(QMatrix { fmt: Fmt::Nf4, pay: gpu.storage_init("draft", &pay), scales: gpu.storage_init("draft", &sc), cols, rows, y_stride: rows, lora: None })
        };
        let mut layers = Vec::new();
        for (l, &window) in w.config.layer_windows.iter().enumerate() {
            let p = format!("E{l}.");
            let a = |ms: &[&str]| ms.iter().map(|m| format!("{p}{m}")).collect::<Vec<_>>();
            let cap = (window + tm + slack).min(ctx + SHORT as usize) as u32;
            let kv_bytes = seqs as u64 * 8 * cap as u64 * 128 * 2;
            layers.push(Layer {
                in_norm: vec("draft_norm", &f(&format!("{p}in_norm"))?),
                post_norm: vec("draft_norm", &f(&format!("{p}post_norm"))?),
                q_norm: head_norm(&format!("{p}q_norm"))?,
                k_norm: head_norm(&format!("{p}k_norm"))?,
                k_norm_ctx: head_norm(&format!("{p}k_norm_ctx"))?,
                qkv: mat(&a(&["attn.q_proj", "attn.k_proj", "attn.v_proj"]), D as u32)?,
                kv_ctx: mat(&a(&["attn.k_proj_ctx", "attn.v_proj_ctx"]), D as u32)?,
                o: mat(&a(&["attn.o_proj"]), 3072)?,
                gate_up: mat(&a(&["mlp.gate_proj", "mlp.up_proj"]), D as u32)?,
                down: mat(&a(&["mlp.down_proj"]), MLP)?,
                k: gpu.storage("draft_k", kv_bytes),
                v: gpu.storage("draft_v", kv_bytes),
                cap,
                window: window as u32,
            });
        }
        // mixing weights with the tap norms folded in: [set][tap][D]
        let taps = (0..4).map(|j| f(&format!("tap_norm.{j}"))).collect::<Result<Vec<_>>>()?.concat();
        let mix: Vec<f32> = f("fuse_ch_weight")?.iter().enumerate().map(|(i, v)| v * taps[i % (4 * D)]).collect();
        let fuse_norm = (0..3).map(|l| f(&format!("E{l}.dflare_norm"))).collect::<Result<Vec<_>>>()?.concat();
        let b = |n: usize| gpu.storage("draft_act", n as u64 * 4);
        let n_sub = w.get("vocab_ids")?.shape[0];
        Ok(Self {
            host: Host {
                mix: mix[3 * 4 * D..].to_vec(),
                dflare_norm: f("input_dflare_norm")?,
                gate_tgt: f("gate_tgt")?,
                rec_norm: f("rec_norm")?,
                gate_rec: f("gate_rec")?,
                step_bias: f("step_bias")?,
                vocab_ids: w.get("vocab_ids")?.to_u32()?,
                conf_w0: f("conf.w0")?,
                conf_b0: f("conf.b0")?,
                conf_w2: f("conf.w2")?,
                conf_b2: f("conf.b2")?[0],
                softcap: w.config.final_logit_softcapping,
            },
            layers,
            mix: vec("draft_mix", &mix[..3 * 4 * D]),
            fuse_norm: vec("draft_norm", &fuse_norm),
            norm: vec("draft_norm", &f("norm.weight")?),
            zeros: b(64),
            fused: b(3 * tm * D),
            kv: b(tm * 2 * KV_ROWS as usize),
            h: b(D),
            x: b(D),
            proj: b(HEADS * 128 + 2 * KV_ROWS as usize),
            ao: b(HEADS * 128),
            o: b(D),
            gu: b(2 * MLP as usize),
            act: b(MLP as usize),
            hr: b(D),
            logits: b(n_sub),
            stage: gpu.readback_buffer((n_sub + 2 * D) as u64 * 4),
        })
    }

    /// Store the keys and values of `t` context rows, placed by `rows`, from the main model's
    /// hidden states: `taps` [3][stride][D] and the normalised final ones `last` [t][D].
    #[allow(clippy::too_many_arguments)]
    pub fn append_context(&self, gpu: &mut Gpu, rec: &mut Recorder, table: &Buf, taps: &Buf, last: &Buf, rows: &Buf, stride: u32, t: u32) {
        let eps = 1e-6f32.to_bits();
        gpu.dispatch(rec, K::DraftFuse, &[t, stride, eps], &[taps.all(), last.all(), self.mix.all(), self.fuse_norm.all(), self.fused.all()], grid(3 * t));
        for (l, y) in self.layers.iter().enumerate() {
            let size = stride as u64 * D as u64 * 4;
            let x = Slice { buf: &self.fused, offset: l as u64 * size, size };
            nf4(gpu, rec, table, &self.zeros, &y.kv_ctx, x, &self.kv, t);
            gpu.dispatch(rec, K::DraftKv, &[t, y.cap, 2 * KV_ROWS, 0, eps], &[self.kv.all(), y.k_norm_ctx.all(), y.k.all(), y.v.all(), rows.all()], grid(16 * t));
        }
    }

    /// One pass of the head at position `ctx + depth` with input `h`; returns (logits over its
    /// vocabulary, hidden state, normalised hidden state).
    #[allow(clippy::too_many_arguments)]
    fn step(&self, gpu: &mut Gpu, table: &Buf, head: &Head, rows: &Buf, h: &[f32], seq: u32, ctx: u32, depth: u32) -> Result<Vec<f32>> {
        let eps = 1e-6f32.to_bits();
        let pos = ctx + depth;
        let mut rec = gpu.recorder();
        gpu.queue.write_buffer(&self.h.raw, 0, f32_bytes(h));
        gpu.queue.write_buffer(&rows.raw, 0, bytemuck::cast_slice(&[pos, seq, 0, 0]));
        let rec = &mut rec;
        let d = D as u32;
        gpu.dispatch(rec, K::RmsNorm, &[1, d, d, d, 0, 0, eps, 0], &[self.h.all(), self.layers[0].in_norm.all(), self.x.all()], grid(1));
        for (l, y) in self.layers.iter().enumerate() {
            nf4(gpu, rec, table, &self.zeros, &y.qkv, self.x.all(), &self.proj, 1);
            gpu.dispatch(rec, K::DraftKv, &[1, y.cap, 0, 3072, eps], &[self.proj.all(), y.k_norm.all(), y.k.all(), y.v.all(), rows.all()], grid(16));
            let start = ctx.saturating_sub(y.window);
            gpu.dispatch(rec, K::DraftAttn, &[pos, start, y.cap, eps, seq], &[self.proj.all(), y.q_norm.all(), y.k.all(), y.v.all(), self.ao.all()], grid(HEADS as u32));
            nf4(gpu, rec, table, &self.zeros, &y.o, self.ao.all(), &self.o, 1);
            gpu.dispatch(rec, K::DraftAddNorm, &[eps], &[self.o.all(), y.post_norm.all(), self.h.all(), self.x.all()], grid(1));
            nf4(gpu, rec, table, &self.zeros, &y.gate_up, self.x.all(), &self.gu, 1);
            gpu.dispatch(rec, K::DraftAct, &[MLP], &[self.gu.all(), self.act.all()], grid(MLP / 256));
            nf4(gpu, rec, table, &self.zeros, &y.down, self.act.all(), &self.o, 1);
            let next = self.layers.get(l + 1).map_or(&self.norm, |n| &n.in_norm);
            gpu.dispatch(rec, K::DraftAddNorm, &[eps], &[self.o.all(), next.all(), self.h.all(), self.x.all()], grid(1));
        }
        gpu.dispatch(rec, K::Rot, &[1, 0], &[self.x.all(), head.rot.sg.all(), head.rot.q.all(), self.hr.all()], grid(1));
        nf4(gpu, rec, table, &self.zeros, &head.t1, self.hr.all(), &self.logits, 1);
        gemv(gpu, rec, &head.t0, &self.x, 0, &self.logits, head.t1.rows);
        let n = self.host.vocab_ids.len() as u64 * 4;
        let row = D as u64 * 4;
        gpu.copy_at_end(rec, &self.logits, 0, &self.stage, 0, n);
        gpu.copy_at_end(rec, &self.h, 0, &self.stage, n, row);
        gpu.copy_at_end(rec, &self.x, 0, &self.stage, n + row, row);
        gpu.submit(std::mem::replace(rec, gpu.recorder()));
        Ok(bytemuck::pod_collect_to_vec(&gpu.read(&self.stage, n + 2 * row)?))
    }

    /// Ring buffers of all sequences.
    pub fn caches(&self) -> impl Iterator<Item = &Buf> {
        self.layers.iter().flat_map(|y| [&y.k, &y.v])
    }

    /// Draft tokens after `anchor`, the token at position `ctx` of sequence `seq`. `taps` are the hidden states of
    /// the row before it, [4][D]; `embed` returns a token's normalised embedding. `go_on` decides
    /// after each step whether to continue.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &self,
        gpu: &mut Gpu,
        table: &Buf,
        head: &Head,
        rows: &Buf,
        seq: usize,
        anchor: u32,
        ctx: usize,
        taps: &[f32],
        embed: impl Fn(u32) -> Result<Vec<f32>>,
        mut go_on: impl FnMut(&Step) -> bool,
    ) -> Result<Vec<Step>> {
        let c = &self.host;
        // mix the taps like `draft_fuse.wgsl`
        let mut feat = vec![0.0f32; D];
        for (tap, mix) in taps.chunks_exact(D).zip(c.mix.chunks_exact(D)) {
            let mut v = tap.to_vec();
            rms_scale(&mut v, mix, 1e-6);
            feat.iter_mut().zip(&v).for_each(|(a, b)| *a += b);
        }
        rms_scale(&mut feat, &c.dflare_norm, 1e-6);
        let mut gate = &c.gate_tgt;
        let mut token = anchor;
        let mut out: Vec<Step> = Vec::new();
        loop {
            let mut h = embed(token)?;
            for i in 0..D {
                h[i] += c.step_bias[i] + feat[i] * gate[i];
            }
            let r = self.step(gpu, table, head, rows, &h, seq as u32, ctx as u32, out.len() as u32)?;
            let n = c.vocab_ids.len();
            let best = crate::sampler::argmax(&r[..n]) as usize;
            token = c.vocab_ids[best];
            let step = Step { token, confidence: c.confidence(&r[..n], best, &r[n + D..]), logits: r[..n].to_vec() };
            let more = go_on(&step);
            out.push(step);
            if !more {
                return Ok(out);
            }
            feat.copy_from_slice(&r[n..n + D]);
            rms_scale(&mut feat, &c.rec_norm, 1e-6);
            gate = &c.gate_rec;
        }
    }
}

impl Host {
    /// Small MLP over the normalised hidden state and the top probability, entropy and margin.
    fn confidence(&self, logits: &[f32], best: usize, hidden: &[f32]) -> f32 {
        let cap = |x: f32| (x / self.softcap).tanh() * self.softcap;
        let top = cap(logits[best]);
        // logits whose probability is below e^-20 of the best one are left out: almost all of them
        let least = (((top - 20.0) / self.softcap).max(-0.999)).atanh() * self.softcap;
        let (mut z, mut zx, mut second) = (0.0f32, 0.0f32, f32::NEG_INFINITY);
        for (i, &l) in logits.iter().enumerate() {
            if l < least {
                continue;
            }
            let x = cap(l) - top;
            let e = x.exp();
            z += e;
            zx += e * x;
            if i != best {
                second = second.max(x);
            }
        }
        let p = 1.0 / z;
        let stats = [p, z.ln() - zx / z, p * (1.0 - second.exp())];
        let mut s = self.conf_b2;
        for ((w, b), w2) in self.conf_w0.chunks_exact(D + 3).zip(&self.conf_b0).zip(&self.conf_w2) {
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
            let x = dot(&w[..D], hidden) + dot(&w[D..], &stats) + b;
            s += w2 * x / (1.0 + (-x).exp());
        }
        1.0 / (1.0 + (-s).exp())
    }
}
