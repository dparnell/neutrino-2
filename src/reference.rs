//! Independent CPU reference: a full-sequence, cache-free f32 forward pass in which every
//! quantised matrix is decoded and rotated back to the original basis, so it also checks that the
//! GPU path rotates activations correctly. It shares only the weights reader with the GPU code.

use crate::config::TextConfig;
use crate::codec::{self, Rotation};
use crate::draft::DraftWeights;
use crate::weights::{Weights, f16_at};
use anyhow::Result;
use rayon::prelude::*;

type M = Vec<f32>; // row-major [rows][cols]

pub struct Reference<'a> {
    st: &'a Weights,
    c: TextConfig,
    pub dump: Vec<Vec<f32>>,
    /// Normalised final hidden states of all rows.
    final_hidden: M,
    exp_cb: Vec<f32>,
    nf4: Vec<f32>,
    nf5: Vec<f32>,
}

impl<'a> Reference<'a> {
    pub fn new(st: &'a Weights, c: &TextConfig) -> Self {
        Self {
            st,
            c: c.clone(),
            dump: Vec::new(),
            final_hidden: Vec::new(),
            exp_cb: st.f32s("exp_cb128k").expect("codebook"),
            nf4: codec::table(&codec::NF4_BITS),
            nf5: codec::table(&codec::NF5_BITS),
        }
    }

    fn w(&self, name: &str) -> Vec<f32> {
        self.st.f32s(name).unwrap_or_else(|e| panic!("{e}"))
    }

    /// y[t][n] = sum_k x[t][k] W[n][k]
    fn linear(&self, x: &[f32], t: usize, name: &str) -> (M, usize) {
        let tv = self.st.get(name).unwrap();
        let n = tv.shape[0];
        let k: usize = tv.shape[1..].iter().product();
        let w = tv.to_f32().unwrap();
        (linear_w(x, t, &w, n, k), n)
    }

    fn rotation(&self, l: usize, which: &str) -> Rotation {
        Rotation { sg: self.w(&format!("L{l:02}.sg.{which}")), q: self.w(&format!("L{l:02}.Q.{which}")) }
    }

    /// An attention projection as a plain matrix in the original (unrotated) basis, `[n][k]`.
    pub fn attn_weight(&self, l: usize, m: &str) -> (Vec<f32>, usize, usize) {
        let k = if m == "o" { 3072 } else { 2304 };
        let rot = self.rotation(l, if m == "o" { "o_in" } else { "attn_in" });
        let p = format!("L{l:02}.attn.{m}.");
        let pay = self.st.get(&format!("{p}pay")).unwrap().data;
        let scv = self.st.get(&format!("{p}sc")).unwrap();
        let sc = scv.data;
        let n = match m {
            "k" | "v" => 1024,
            "rel" => 384,
            "o" => 2304,
            _ => 3072,
        };
        let nf5 = pay.len() * 8 == n * k * 5;
        let mut w = vec![0.0f32; n * k];
        w.par_chunks_mut(k).enumerate().for_each(|(r, o)| {
            let mut row = if nf5 { codec::nf5_row(pay, sc, k, r, &self.nf5) } else { codec::nf4_row(pay, sc, k, r, &self.nf4) };
            rot.inverse(&mut row);
            o.copy_from_slice(&row);
        });
        if self.st.has(&format!("{p}eora_A")) {
            let a = self.w(&format!("{p}eora_A"));
            let b = self.w(&format!("{p}eora_B"));
            w.par_chunks_mut(k).enumerate().for_each(|(r, o)| {
                for j in 0..32 {
                    for (v, bb) in o.iter_mut().zip(&b[j * k..(j + 1) * k]) {
                        *v += a[r * 32 + j] * bb;
                    }
                }
            });
        }
        (w, n, k)
    }

    fn proj(&self, l: usize, m: &str, x: &[f32], t: usize) -> M {
        let (w, n, k) = self.attn_weight(l, m);
        linear_w(x, t, &w, n, k)
    }

    fn rms(&self, x: &[f32], d: usize, w: Option<&[f32]>, eps: f32) -> M {
        let mut out = vec![0.0; x.len()];
        for (r, o) in x.chunks(d).zip(out.chunks_mut(d)) {
            let ms: f64 = r.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / d as f64;
            let inv = 1.0 / ((ms as f32) + eps).sqrt();
            for i in 0..d {
                o[i] = r[i] * inv * w.map_or(1.0, |w| w[i]);
            }
        }
        out
    }

    /// Block attention residual: softmax over [blocks..., cur] (each unweighted-RMS normed).
    fn attn_res(&self, blocks: &[&M], cur: &M, queries: &[f32], t: usize) -> Vec<M> {
        let d = self.c.hidden_size;
        let nq = queries.len() / d;
        let mut stack: Vec<M> = blocks.iter().map(|b| self.rms(b, d, None, 1e-6)).collect();
        stack.push(self.rms(cur, d, None, 1e-6));
        let scale = 1.0 / (d as f32).sqrt();
        let mut outs = vec![vec![0.0; t * d]; nq];
        for q in 0..nq {
            let qv = &queries[q * d..(q + 1) * d];
            for tt in 0..t {
                let sc: Vec<f32> = stack.iter().map(|s| dot(qv, &s[tt * d..(tt + 1) * d]) * scale).collect();
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|x| (x - m).exp()).collect();
                let z: f32 = e.iter().sum();
                let o = &mut outs[q][tt * d..(tt + 1) * d];
                for (s, &w) in stack.iter().zip(&e) {
                    let w = w / z;
                    for i in 0..d {
                        o[i] += w * s[tt * d + i];
                    }
                }
            }
        }
        outs
    }

    fn msg_gate(&self, prefix: &str, h: &M, m: &M, t: usize) -> M {
        let d = self.c.hidden_size;
        let hn = self.rms(h, d, None, self.c.rms_norm_eps as f32);
        let mn = self.rms(m, d, None, self.c.rms_norm_eps as f32);
        let mut cat = Vec::with_capacity(t * 2 * d);
        for tt in 0..t {
            cat.extend_from_slice(&hn[tt * d..(tt + 1) * d]);
            cat.extend_from_slice(&mn[tt * d..(tt + 1) * d]);
        }
        let (g, _) = self.linear(&cat, t, &format!("{prefix}down_proj.weight"));
        let (f, _) = self.linear(&g, t, &format!("{prefix}forget_gate_proj.weight"));
        let (gn, _) = self.linear(&g, t, &format!("{prefix}message_gate_proj.weight"));
        (0..t * d).map(|i| (1.0 - f[i].tanh()) * h[i] + gn[i].tanh() * m[i]).collect()
    }

    /// Short causal depthwise conv (static, conv1d layout [C,1,4]) with residual / sqrt(5).
    fn sconv(&self, x: &M, c: usize, t: usize, wname: &str) -> M {
        let w = self.w(wname);
        let mut y = vec![0.0; t * c];
        for tt in 0..t {
            for ch in 0..c {
                let mut acc = 0.0;
                for j in 0..4 {
                    let src = tt as isize - 3 + j as isize;
                    if src >= 0 {
                        acc += w[ch * 4 + j] * x[src as usize * c + ch];
                    }
                }
                y[tt * c + ch] = (acc + x[tt * c + ch]) / 5f32.sqrt();
            }
        }
        y
    }

    /// Dynamic short conv: taps = static_w[lag][c] + weight_proj(dyn_in)[t][head * 4 + lag].
    fn dyn_conv(&self, x: &M, dyn_in: &M, c: usize, t: usize, prefix: &str) -> M {
        let sw = self.w(&format!("{prefix}static_weight"));
        let (dw, _) = self.linear(dyn_in, t, &format!("{prefix}weight_proj.weight"));
        let hd = 128;
        let mut y = vec![0.0; t * c];
        for tt in 0..t {
            for ch in 0..c {
                let h = ch / hd;
                let mut acc = 0.0;
                for lag in 0..4 {
                    if tt >= lag {
                        let wt = sw[lag * c + ch] + dw[tt * 32 + h * 4 + lag];
                        acc += wt * x[(tt - lag) * c + ch];
                    }
                }
                y[tt * c + ch] = (acc + x[tt * c + ch]) / 3.0;
            }
        }
        y
    }

    fn scaled_clip(&self, x: &mut M, scale: &[f32], heads: usize, dh: usize, thr: f32, log_scale: bool) {
        let c = &self.c;
        for (row, chunk) in x.chunks_mut(heads * dh).enumerate() {
            let tau = 1.0 + c.log_scaling_alpha as f32 * (((row + 1) as f32 / c.log_scaling_n_floor as f32).max(1.0)).ln();
            for h in 0..heads {
                let v = &mut chunk[h * dh..(h + 1) * dh];
                for i in 0..dh {
                    v[i] *= scale[h * dh + i];
                }
                let n = v.iter().map(|a| a * a).sum::<f32>().sqrt();
                let f = (thr / (n + 1e-6)).min(1.0);
                for a in v.iter_mut() {
                    *a *= f;
                    if log_scale {
                        *a *= tau;
                    }
                }
            }
        }
    }

    fn attention(&self, l: usize, xq: &M, xk: &M, xv: &M, t: usize) -> M {
        let c = &self.c;
        let full = !c.is_local(l);
        let p = format!("side.layers.{l}.self_attn.");
        let nh = c.num_attention_heads;
        let nkv = c.num_key_value_heads;
        let hd = 128;
        let mut q = self.proj(l, "q", xq, t);
        self.scaled_clip(&mut q, &self.w(&format!("{p}q_proj.norm.scale")), nh, hd, c.qk_l2_clip_threshold as f32, full);
        let kl = self.proj(l, "k", xk, t);
        let vl = self.proj(l, "v", xv, t);
        let (k, v) = if full {
            (self.dyn_conv(&kl, xk, nkv * hd, t, &format!("{p}k_proj.sconv.")), self.dyn_conv(&vl, xv, nkv * hd, t, &format!("{p}v_proj.sconv.")))
        } else {
            (self.sconv(&kl, nkv * hd, t, &format!("{p}k_proj.sconv.conv1d.weight")), self.sconv(&vl, nkv * hd, t, &format!("{p}v_proj.sconv.conv1d.weight")))
        };
        // key: L2 clip; value: unweighted RMS norm
        let mut k = k;
        for h in k.chunks_mut(hd) {
            let n = h.iter().map(|a| a * a).sum::<f32>().sqrt();
            let f = (c.qk_l2_clip_threshold as f32 / (n + 1e-6)).min(1.0);
            h.iter_mut().for_each(|a| *a *= f);
        }
        let v = self.rms(&v, hd, None, c.rms_norm_eps as f32);
        let mut rs = self.proj(l, "rel", xq, t);
        self.scaled_clip(&mut rs, &self.w(&format!("{p}relative_position_bias.norm.scale")), nh, 16, c.rel_l2_clip_threshold as f32, full);
        let proj = self.w(&format!("{p}relative_position_bias.proj"));
        let rel_extent = proj.len() / 16;
        let (sinks, _) = self.linear(xq, t, &format!("{p}sink_proj.weight"));
        let window = if full { usize::MAX } else { c.sliding_window_size };
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; t * nh * hd];
        out.par_chunks_mut(nh * hd).enumerate().for_each(|(qi, o)| {
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let qv = &q[qi * nh * hd + h * hd..][..hd];
                let rsv = &rs[qi * nh * 16 + h * 16..][..16];
                let mut logits = Vec::new();
                for kj in 0..=qi {
                    let dist = qi - kj;
                    if dist >= window {
                        logits.push(f32::NEG_INFINITY);
                        continue;
                    }
                    let kv = &k[kj * nkv * hd + kvh * hd..][..hd];
                    let mut s = dot(qv, kv) * scale;
                    if dist < rel_extent {
                        s += (0..16).map(|r| rsv[r] * proj[r * rel_extent + dist]).sum::<f32>();
                    }
                    logits.push(s);
                }
                let sink = sinks[qi * nh + h];
                let m = logits.iter().cloned().fold(sink, f32::max);
                let mut z = (sink - m).exp();
                let e: Vec<f32> = logits.iter().map(|&x| (x - m).exp()).collect();
                z += e.iter().sum::<f32>();
                let oh = &mut o[h * hd..(h + 1) * hd];
                for (kj, &w) in e.iter().enumerate() {
                    let vv = &v[kj * nkv * hd + kvh * hd..][..hd];
                    for i in 0..hd {
                        oh[i] += w / z * vv[i];
                    }
                }
            }
        });
        let gate = self.proj(l, "og", xq, t);
        for i in 0..out.len() {
            out[i] *= 1.0 / (1.0 + (-gate[i]).exp());
        }
        self.proj(l, "o", &out, t)
    }

    fn moe(&self, l: usize, x: &M, t: usize) -> M {
        let c = &self.c;
        let d = c.hidden_size;
        let inter = c.intermediate_size;
        let (logits, ne) = self.linear(x, t, &format!("side.layers.{l}.mlp.gate.weight"));
        let bias = self.w("router_bias")[l * ne..(l + 1) * ne].to_vec();
        let topk = c.num_experts_per_tok;
        let mut out = vec![0.0f32; t * d];
        let mut routes = Vec::new();
        for tt in 0..t {
            let scores: Vec<f32> = logits[tt * ne..(tt + 1) * ne].iter().map(|&z| 1.0 / (1.0 + (-z).exp())).collect();
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])).then(a.cmp(&b)));
            let sel = &idx[..topk];
            let margin = (scores[idx[topk - 1]] + bias[idx[topk - 1]]) - (scores[idx[topk]] + bias[idx[topk]]);
            if margin < 2e-4 {
                eprintln!("  near-tie routing: layer {l} token {tt} margin {margin:.2e} (experts {} vs {})", idx[topk - 1], idx[topk]);
            }
            let sum: f32 = sel.iter().map(|&e| scores[e]).sum();
            for &e in sel {
                routes.push((tt, e, scores[e] / (sum + 1e-20) * c.route_scale as f32));
            }
        }
        let mut experts: Vec<usize> = routes.iter().map(|r| r.1).collect();
        experts.sort();
        experts.dedup();
        let results: Vec<(usize, Vec<(usize, f32, Vec<f32>)>)> = experts
            .par_iter()
            .map(|&e| {
                let (gu, w2) = self.dequant_expert(l, e);
                let mine: Vec<(usize, f32)> = routes.iter().filter(|r| r.1 == e).map(|r| (r.0, r.2)).collect();
                let mut res = Vec::new();
                for (tt, wt) in mine {
                    let xv = &x[tt * d..(tt + 1) * d];
                    let mut act = vec![0.0f32; inter];
                    for j in 0..inter {
                        let g = dot(xv, &gu[j * d..(j + 1) * d]);
                        let u = dot(xv, &gu[(inter + j) * d..(inter + j + 1) * d]);
                        let gc = c.mlp_gate_softcap as f32;
                        let uc = c.mlp_up_softcap as f32;
                        act[j] = (g / gc).tanh() * gc * (1.0 / (1.0 + (-g).exp())) * (u / uc).tanh() * uc;
                    }
                    let y: Vec<f32> = (0..d).map(|r| dot(&act, &w2[r * inter..(r + 1) * inter]) * wt).collect();
                    res.push((tt, wt, y));
                }
                (e, res)
            })
            .collect();
        for (_, res) in results {
            for (tt, _, y) in res {
                for i in 0..d {
                    out[tt * d + i] += y[i];
                }
            }
        }
        out
    }

    /// Expert weights in the original basis: gate then up rows [2I][D], and down [D][I].
    pub fn dequant_expert(&self, l: usize, e: usize) -> (Vec<f32>, Vec<f32>) {
        let meta = self.st.get(&format!("L{l:02}.moe.meta")).unwrap().to_u32().unwrap();
        let m = &meta[e * 4..e * 4 + 4];
        let one = |w: &str, rate: u32, off: u32, cols: usize| -> Vec<f32> {
            let pay = &self.st.get(&format!("L{l:02}.moe.{w}_pay")).unwrap().data[off as usize..];
            let al = self.st.get(&format!("L{l:02}.moe.{w}_al")).unwrap().data;
            let rot = self.rotation(l, w);
            let mut out = Vec::with_capacity(2304 * cols);
            for r in 0..2304 {
                let mut row = codec::trellis_row(pay, rate as usize, cols, r, f16_at(al, e * 2304 + r), &self.exp_cb);
                rot.inverse(&mut row);
                out.extend(row);
            }
            out
        };
        (one("gu", m[0], m[2], 2304), one("dn", m[1], m[3], 1152))
    }

    /// Output-head logits (token order, before the soft cap) for one normalised hidden state.
    fn head(&self, h: &[f32]) -> Vec<f32> {
        let d = h.len();
        let hm = self.st.head;
        let rot = Rotation { sg: self.w("head.sg"), q: self.w("head.Q") };
        let cb = self.w("vocab_cb128k");
        let nf3 = codec::table(&codec::NF3_BITS);
        let g = |n: &str| self.st.get(n).unwrap().data;
        let (p1, s1, p2, s2, p3, a3, w0) =
            (g("head.t1_pay"), g("head.t1_sc"), g("head.t2_pay"), g("head.t2_sc"), g("head.t3_pay"), g("head.t3_al"), self.w("head.t0_w"));
        let rows: Vec<f32> = (0..hm.n4 + hm.n3 + hm.nt + hm.n0)
            .into_par_iter()
            .map(|r| {
                let mut row = if r < hm.n4 {
                    codec::nf4_row(p1, s1, d, r, &self.nf4)
                } else if r < hm.n4 + hm.n3 {
                    codec::nf3_row(p2, s2, d, r - hm.n4, &nf3)
                } else if r < hm.n4 + hm.n3 + hm.nt {
                    let r = r - hm.n4 - hm.n3;
                    codec::trellis_row(p3, 8, d, r, f16_at(a3, r), &cb)
                } else {
                    let r = r - hm.n4 - hm.n3 - hm.nt;
                    return dot(h, &w0[r * d..(r + 1) * d]);
                };
                rot.inverse(&mut row);
                dot(h, &row)
            })
            .collect();
        self.st.get("head.inv_perm").unwrap().to_u32().unwrap().iter().map(|&r| rows[r as usize]).collect()
    }

    fn layer(&mut self, l: usize, h: &M, blocks: &mut Vec<M>, messages: Option<&[M]>, t: usize) -> M {
        let c = self.c.clone();
        let d = c.hidden_size;
        let p = format!("side.layers.{l}.");
        let full = !c.is_local(l);
        let boundary = l % c.n_layers_per_attn_res_block == 0;
        let block_residual = h.clone();
        let brefs: Vec<&M> = blocks.iter().collect();
        let (mut sq, mut sk, mut sv) = if l == 0 {
            (h.clone(), h.clone(), h.clone())
        } else {
            let q = self.w(&format!("{p}attention_input.query"));
            let o = self.attn_res(&brefs, h, &q, t);
            if o.len() == 3 { (o[0].clone(), o[1].clone(), o[2].clone()) } else { (o[0].clone(), o[0].clone(), o[0].clone()) }
        };
        if let Some(msg) = messages {
            sq = self.msg_gate(&format!("{p}q_message_gate."), &sq, &msg[0], t);
            sk = self.msg_gate(&format!("{p}k_message_gate."), &sk, &msg[1], t);
            sv = self.msg_gate(&format!("{p}v_message_gate."), &sv, &msg[2], t);
        }
        let eps = c.rms_norm_eps as f32;
        let (nq, nk, nv) = if full {
            (self.w(&format!("{p}q_input_layernorm.weight")), self.w(&format!("{p}k_input_layernorm.weight")), self.w(&format!("{p}v_input_layernorm.weight")))
        } else {
            let w = self.w(&format!("{p}input_layernorm.weight"));
            (w.clone(), w.clone(), w)
        };
        let xq = self.rms(&sq, d, Some(&nq), eps);
        let xk = self.rms(&sk, d, Some(&nk), eps);
        let xv = self.rms(&sv, d, Some(&nv), eps);
        let ao = self.attention(l, &xq, &xk, &xv, t);
        let hs = self.sconv(&ao, d, t, &format!("{p}post_attention_convolution.conv1d.weight"));
        let residual = if boundary {
            blocks.push(block_residual.clone());
            hs
        } else {
            (0..t * d).map(|i| block_residual[i] + hs[i]).collect()
        };
        let brefs: Vec<&M> = blocks.iter().collect();
        let mut m = self.attn_res(&brefs, &residual, &self.w(&format!("{p}mlp_input.query")), t).remove(0);
        if let Some(msg) = messages {
            m = self.msg_gate(&format!("{p}mlp_message_gate."), &m, &msg[3], t);
        }
        let xm = self.rms(&m, d, Some(&self.w(&format!("{p}post_attention_layernorm.weight"))), eps);
        let mo = self.moe(l, &xm, t);
        let mc = self.sconv(&mo, d, t, &format!("{p}post_mlp_convolution.conv1d.weight"));
        let out: M = (0..t * d).map(|i| residual[i] + mc[i]).collect();
        // the outer loop appends the layer input at block boundaries; `blocks` was already
        // extended inside, matching `block_states = cat([block_states, hidden_states])`.
        out
    }

    /// Logits of the last token for `tokens`.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let c = self.c.clone();
        let d = c.hidden_size;
        let t = tokens.len();
        let emb = codec::Embedding::load(self.st)?;
        let mut x = Vec::with_capacity(t * d);
        for &id in tokens {
            x.extend(emb.row(self.st, id)?);
        }
        let mut h = self.rms(&x, d, Some(&self.w("side.embed_tokens.embed_norm.weight")), c.rms_norm_eps as f32);
        let lc = c.loop_config.clone();
        let mut blocks: Vec<M> = Vec::new();
        let t0 = std::time::Instant::now();
        for l in 0..lc.core_start {
            h = self.layer(l, &h, &mut blocks, None, t);
            self.dump.push(h.clone());
            eprintln!("  ref layer {l} ({:.1}s)", t0.elapsed().as_secs_f64());
        }
        let pre_h = h.clone();
        let pre_blocks = blocks.clone();
        let n_pre = pre_blocks.len();
        for l in lc.core_start..lc.core_end {
            h = self.layer(l, &h, &mut blocks, None, t);
            self.dump.push(h.clone());
            eprintln!("  ref layer {l} pass 0 ({:.1}s)", t0.elapsed().as_secs_f64());
        }
        let mq = self.w("side.message_input.query"); // [loop layer][q, k, v, mlp][D]
        for pass in 1..lc.num_passes {
            let prev_blocks: Vec<M> = blocks[n_pre + 1..].to_vec();
            let prev_h = h.clone();
            h = pre_h.clone();
            blocks = pre_blocks.clone();
            for (li, l) in (lc.core_start..lc.core_end).enumerate() {
                let q = &mq[li * 4 * d..(li + 1) * 4 * d];
                let pb: Vec<&M> = prev_blocks.iter().collect();
                let msgs = self.attn_res(&pb, &prev_h, q, t);
                h = self.layer(l, &h, &mut blocks, Some(&msgs), t);
                self.dump.push(h.clone());
                eprintln!("  ref layer {l} pass {pass} ({:.1}s)", t0.elapsed().as_secs_f64());
            }
        }
        for l in lc.core_end..c.num_hidden_layers {
            h = self.layer(l, &h, &mut blocks, None, t);
            self.dump.push(h.clone());
            eprintln!("  ref layer {l} ({:.1}s)", t0.elapsed().as_secs_f64());
        }
        let brefs: Vec<&M> = blocks.iter().collect();
        let fin = self.attn_res(&brefs, &h, &self.w("side.final_input.query"), t).remove(0);
        self.final_hidden = self.rms(&fin, d, Some(&self.w("side.norm.weight")), c.rms_norm_eps as f32);
        let sc = c.final_logit_softcapping as f32;
        Ok(self.head(&self.final_hidden[(t - 1) * d..]).iter().map(|s| (s / sc).tanh() * sc).collect())
    }
}

/// One step of the speculative head.
pub struct Drafted {
    pub token: u32,
    pub confidence: f32,
    /// Over the head's own vocabulary.
    pub logits: Vec<f32>,
}

impl Reference<'_> {
    /// Greedily draft `n` tokens after `anchor`, which follows the tokens of the last `forward`.
    pub fn draft(&self, w: &DraftWeights, anchor: u32, n: usize) -> Result<Vec<Drafted>> {
        let (d, hd, eps) = (2304, 128, 1e-6f32);
        let f = |n: &str| w.f32s(n);
        let mat = |name: &str| -> Result<(M, usize, usize)> {
            let shape = w.get(&format!("{name}.sc"))?.data.len() / 2;
            let k = if name.ends_with("o_proj") { 3072 } else if name.ends_with("down_proj") { 9216 } else { d };
            let rows = shape / (k / 128);
            let (pay, sc) = (w.get(&format!("{name}.pay"))?.data, w.get(&format!("{name}.sc"))?.data);
            Ok(((0..rows).into_par_iter().flat_map_iter(|r| codec::nf4_row(pay, sc, k, r, &self.nf4)).collect(), rows, k))
        };
        let mul = |m: &(M, usize, usize), x: &[f32]| linear_w(x, x.len() / m.2, &m.0, m.1, m.2);
        // rotary position embedding on split halves
        let rope = |v: &mut [f32], pos: usize| {
            for i in 0..hd / 2 {
                let a = pos as f64 * 1e6f64.powf(-2.0 * i as f64 / hd as f64);
                let (s, c) = (a.sin() as f32, a.cos() as f32);
                (v[i], v[i + hd / 2]) = (v[i] * c - v[i + hd / 2] * s, v[i + hd / 2] * c + v[i] * s);
            }
        };
        // normalise each head's 128 channels, then rotate by position
        let heads = |x: &[f32], norm: &[f32], per_row: usize, pos0: usize| -> M {
            let mut y = self.rms(x, hd, Some(norm), eps);
            y.chunks_mut(hd).enumerate().for_each(|(i, v)| rope(v, pos0 + i / per_row));
            y
        };
        // fused features of all context rows, per layer; set 3 feeds the first input
        let taps: Vec<M> = [Some(17), Some(29), Some(41), None]
            .iter()
            .enumerate()
            .map(|(i, &l)| Ok(self.rms(l.map_or(&self.final_hidden, |l: usize| &self.dump[l]), d, Some(&f(&format!("tap_norm.{i}"))?), eps)))
            .collect::<Result<_>>()?;
        let t = taps[0].len() / d;
        let fw = f("fuse_ch_weight")?;
        let fuse = |set: usize, norm: &[f32]| -> M {
            let x: M = (0..t * d).map(|i| (0..4).map(|j| taps[j][i] * fw[(set * 4 + j) * d + i % d]).sum()).collect();
            self.rms(&x, d, Some(norm), eps)
        };
        struct Layer {
            k: M,
            v: M,
            q_proj: (M, usize, usize),
            k_proj: (M, usize, usize),
            v_proj: (M, usize, usize),
            o_proj: (M, usize, usize),
            mlp: [(M, usize, usize); 3],
            window: usize,
        }
        let mut layers = Vec::new();
        for l in 0..3 {
            let p = format!("E{l}.");
            let x = fuse(l, &f(&format!("{p}dflare_norm"))?);
            let a = |m: &str| mat(&format!("{p}attn.{m}"));
            layers.push(Layer {
                k: heads(&mul(&a("k_proj_ctx")?, &x), &f(&format!("{p}k_norm_ctx"))?, 8, 0),
                v: mul(&a("v_proj_ctx")?, &x),
                q_proj: a("q_proj")?,
                k_proj: a("k_proj")?,
                v_proj: a("v_proj")?,
                o_proj: a("o_proj")?,
                mlp: [mat(&format!("{p}mlp.gate_proj"))?, mat(&format!("{p}mlp.up_proj"))?, mat(&format!("{p}mlp.down_proj"))?],
                window: w.config.layer_windows[l],
            });
        }
        let emb = codec::Embedding::load(self.st)?;
        let embed_norm = self.w("side.embed_tokens.embed_norm.weight");
        let (bias, gate_tgt, gate_rec) = (f("step_bias")?, f("gate_tgt")?, f("gate_rec")?);
        let mut feat = fuse(3, &f("input_dflare_norm")?)[(t - 1) * d..].to_vec();
        let mut gate = &gate_tgt;
        let ids = w.get("vocab_ids")?.to_u32()?;
        let mut token = anchor;
        let mut out = Vec::new();
        for step in 0..n {
            let e = self.rms(&emb.row(self.st, token)?, d, Some(&embed_norm), self.c.rms_norm_eps as f32);
            let mut h: M = (0..d).map(|i| e[i] + bias[i] + feat[i] * gate[i]).collect();
            let pos = t + step;
            for (l, y) in layers.iter_mut().enumerate() {
                let p = format!("E{l}.");
                let x = self.rms(&h, d, Some(&f(&format!("{p}in_norm"))?), eps);
                let q = heads(&mul(&y.q_proj, &x), &f(&format!("{p}q_norm"))?, 24, pos);
                y.k.extend(heads(&mul(&y.k_proj, &x), &f(&format!("{p}k_norm"))?, 8, pos));
                y.v.extend(mul(&y.v_proj, &x));
                // the window counts context rows; the head's own rows are always visible
                let start = t.saturating_sub(y.window);
                let mut ao = vec![0.0; 3072];
                for (hq, o) in ao.chunks_mut(hd).enumerate() {
                    let at = |i: usize| (i * 8 + hq / 3) * hd;
                    let s: Vec<f32> = (start..=pos).map(|i| dot(&q[hq * hd..(hq + 1) * hd], &y.k[at(i)..at(i) + hd]) / (hd as f32).sqrt()).collect();
                    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let z: f32 = s.iter().map(|x| (x - m).exp()).sum();
                    for (i, x) in (start..=pos).zip(&s) {
                        let p = (x - m).exp() / z;
                        o.iter_mut().zip(&y.v[at(i)..at(i) + hd]).for_each(|(o, v)| *o += p * v);
                    }
                }
                h.iter_mut().zip(mul(&y.o_proj, &ao)).for_each(|(a, b)| *a += b);
                let x = self.rms(&h, d, Some(&f(&format!("{p}post_norm"))?), eps);
                let (g, u) = (mul(&y.mlp[0], &x), mul(&y.mlp[1], &x));
                let act: M = g.iter().zip(&u).map(|(g, u)| g * u / (1.0 + (-g).exp())).collect();
                h.iter_mut().zip(mul(&y.mlp[2], &act)).for_each(|(a, b)| *a += b);
            }
            let hn = self.rms(&h, d, Some(&f("norm.weight")?), eps);
            let cap = w.config.final_logit_softcapping;
            let all = self.head(&hn);
            let logits: M = ids.iter().map(|&i| (all[i as usize] / cap).tanh() * cap).collect();
            let best = crate::sampler::argmax(&logits) as usize;
            let z: f64 = logits.iter().map(|&x| ((x - logits[best]) as f64).exp()).sum();
            let probs: Vec<f64> = logits.iter().map(|&x| ((x - logits[best]) as f64).exp() / z).collect();
            let entropy = -probs.iter().map(|&p| if p > 0.0 { p * p.ln() } else { 0.0 }).sum::<f64>();
            let second = probs.iter().enumerate().filter(|x| x.0 != best).map(|x| *x.1).fold(0.0, f64::max);
            let mut ci = hn.clone();
            ci.extend([probs[best] as f32, entropy as f32, (probs[best] - second) as f32]);
            let c0 = linear_w(&ci, 1, &f("conf.w0")?, 128, d + 3);
            let (b0, w2) = (f("conf.b0")?, f("conf.w2")?);
            let c: f32 = c0.iter().zip(&b0).map(|(a, b)| a + b).zip(&w2).map(|(x, w)| w * x / (1.0 + (-x).exp())).sum::<f32>() + f("conf.b2")?[0];
            token = ids[best];
            out.push(Drafted { token, confidence: 1.0 / (1.0 + (-c).exp()), logits });
            feat = self.rms(&h, d, Some(&f("rec_norm")?), eps);
            gate = &gate_rec;
        }
        Ok(out)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn linear_w(x: &[f32], t: usize, w: &[f32], n: usize, k: usize) -> M {
    let mut y = vec![0.0f32; t * n];
    y.par_chunks_mut(n).enumerate().for_each(|(tt, row)| {
        let xv = &x[tt * k..(tt + 1) * k];
        for (j, o) in row.iter_mut().enumerate() {
            *o = dot(xv, &w[j * k..(j + 1) * k]);
        }
    });
    y
}
