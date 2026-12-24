//! CPU decoders for the quantised tensors: normal-float codes, the trellis code and the
//! input rotation. Used for the embedding table and by the CPU reference; the GPU kernels
//! (`src/qmat.rs`) are a separate implementation of the same formats.

use crate::weights::{f16_at, u16_at, u32_at};

/// Normal-float code tables, as f16 bits.
pub const NF4_BITS: [u16; 16] =
    [0xC177, 0xC023, 0xBE79, 0xBD06, 0xBB8A, 0xB941, 0xB635, 0xB01C, 0x301C, 0x3635, 0x3941, 0x3B8A, 0x3D06, 0x3E79, 0x4023, 0x4177];
pub const NF5_BITS: [u16; 32] = [
    0xC286, 0xC162, 0xC0A3, 0xC00F, 0xBF27, 0xBE4F, 0xBD8D, 0xBCDA, 0xBC33, 0xBB2A, 0xB9FC, 0xB8D8, 0xB77A, 0xB54F, 0xB259, 0xAC39, 0x2C39,
    0x3259, 0x354F, 0x377A, 0x38D8, 0x39FC, 0x3B2A, 0x3C33, 0x3CDA, 0x3D8D, 0x3E4F, 0x3F27, 0x400F, 0x40A3, 0x4162, 0x4286,
];
pub const NF3_BITS: [u16; 8] = [0xC04E, 0xBD60, 0xBA0C, 0xB3D8, 0x33D8, 0x3A0C, 0x3D60, 0x404E];

pub fn table(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect()
}

/// Columns per trellis tile (144 steps of 4 weights) and per interleaved chunk (16 steps).
pub const TILE: usize = 576;
pub const CHUNK: usize = 64;

/// In-place orthonormal Walsh-Hadamard transform.
pub fn fwht(x: &mut [f32]) {
    let n = x.len();
    let mut h = 1;
    while h < n {
        for b in x.chunks_mut(2 * h) {
            let (lo, hi) = b.split_at_mut(h);
            for (a, c) in lo.iter_mut().zip(hi) {
                (*a, *c) = (*a + *c, *a - *c);
            }
        }
        h *= 2;
    }
    let s = 1.0 / (n as f32).sqrt();
    x.iter_mut().for_each(|v| *v *= s);
}

/// The orthogonal map `(Q kron H_n) diag(sg)` applied to the inputs of quantised matrices.
pub struct Rotation {
    pub sg: Vec<f32>,
    pub q: Vec<f32>,
}

impl Rotation {
    fn k(&self) -> usize {
        self.q.len().isqrt()
    }

    #[cfg(test)]
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let (k, n) = (self.k(), x.len() / self.k());
        let mut y = vec![0.0; x.len()];
        for a in 0..k {
            for b in 0..k {
                for i in 0..n {
                    y[a * n + i] += self.q[a * k + b] * self.sg[b * n + i] * x[b * n + i];
                }
            }
            fwht(&mut y[a * n..(a + 1) * n]);
        }
        y
    }

    /// Transpose: turns a stored (rotated) weight row back into the original basis.
    pub fn inverse(&self, row: &mut [f32]) {
        let (k, n) = (self.k(), row.len() / self.k());
        row.chunks_mut(n).for_each(fwht);
        let mut out = vec![0.0; row.len()];
        for a in 0..k {
            for b in 0..k {
                let q = self.q[a * k + b];
                for i in 0..n {
                    out[b * n + i] += q * row[a * n + i];
                }
            }
        }
        for (o, (v, s)) in row.iter_mut().zip(out.iter().zip(&self.sg)) {
            *o = v * s;
        }
    }
}

/// Row `r` of an NF4 matrix (128-column groups, 32-row blocks).
pub fn nf4_row(pay: &[u8], sc: &[u8], cols: usize, r: usize, t: &[f32]) -> Vec<f32> {
    let (g_n, rb, lane) = (cols / 128, r / 32, r % 32);
    (0..cols)
        .map(|c| {
            let g = c / 128;
            let quad = (c % 128) / 32;
            let byte = pay[((rb * g_n + g) * 4 + quad) * 512 + lane * 16 + (c % 32) / 2];
            t[(byte >> (4 * (c % 2)) & 15) as usize] * f16_at(sc, (rb * g_n + g) * 32 + lane)
        })
        .collect()
}

/// Row `r` of an NF5 matrix (64-column groups: low nibbles, then a plane of high bits).
pub fn nf5_row(pay: &[u8], sc: &[u8], cols: usize, r: usize, t: &[f32]) -> Vec<f32> {
    let (g_n, rb, lane) = (cols / 64, r / 32, r % 32);
    (0..cols)
        .map(|c| {
            let g = c / 64;
            let b = &pay[(rb * g_n + g) * 1280..][..1280];
            let i = c % 64;
            let lo = b[(i / 32) * 512 + lane * 16 + (i % 32) / 2] >> (4 * (i % 2)) & 15;
            let hi = b[1024 + lane * 8 + i / 8] >> (i % 8) & 1;
            t[(lo | hi << 4) as usize] * f16_at(sc, (rb * g_n + g) * 32 + lane)
        })
        .collect()
}

/// Row `r` of an NF3 matrix (128-column groups: 2-bit lows, then a plane of high bits).
pub fn nf3_row(pay: &[u8], sc: &[u8], cols: usize, r: usize, t: &[f32]) -> Vec<f32> {
    let (g_n, rb, lane) = (cols / 128, r / 32, r % 32);
    (0..cols)
        .map(|c| {
            let g = c / 128;
            let b = &pay[(rb * g_n + g) * 1536..][..1536];
            let i = c % 128;
            let lo = b[(i / 64) * 512 + lane * 16 + (i % 64) / 4] >> (2 * (i % 4)) & 3;
            let hi = u16_at(b, 1024 + lane * 16 + i / 16 * 2) >> (i % 16) & 1;
            t[(lo as u32 | hi << 2) as usize] * f16_at(sc, (rb * g_n + g) * 32 + lane)
        })
        .collect()
}

/// The four weights emitted by a 16-bit trellis state; `cb` is the 16384 x 4 codebook.
pub fn trellis_value(state: u32, cb: &[f32]) -> [f32; 4] {
    let mut s = state & 0xffff;
    s = ((s >> 8) ^ s).wrapping_mul(0x88B5) & 0xffff;
    s = ((s >> 7) ^ s).wrapping_mul(0xDB2D) & 0xffff;
    let t = (s >> 9) ^ s;
    let i = ((t & 0xfff) | ((t >> 14) << 12)) as usize * 4;
    let neg = |bit: u32, v: f32| if s >> bit & 1 != 0 { -v } else { v };
    [cb[i], cb[i + 1], neg(12, cb[i + 2]), neg(13, cb[i + 3])]
}

/// The compact codebook (1024 x 4 i8, in 1/32) as f16, expanded by its cyclic permutations:
/// entry `i + 1024 r` is entry `i` rotated left by `r` places. Used by the GPU kernels.
pub fn trellis_lut(small: &[u8]) -> Vec<u8> {
    let at = |i: usize| half::f16::from_f32(small[i] as i8 as f32 / 32.0).to_le_bytes();
    (0..4096 * 4).flat_map(|k| at((k / 4 % 1024) * 4 + (k + k / 4096) % 4)).collect()
}

/// Decode one tail-biting tile from an MSB-first bit reader over `144 * rate` bits.
fn trellis_tile(rate: usize, bit: impl Fn(usize) -> u32, cb: &[f32], scale: f32, out: &mut Vec<f32>) {
    let n = 144 * rate;
    let mut state = (n - 16..n).fold(0, |s, i| s << 1 | bit(i));
    for step in 0..144 {
        state = (step * rate..(step + 1) * rate).fold(state, |s, i| (s << 1 | bit(i)) & 0xffff);
        out.extend(trellis_value(state, cb).map(|v| v * scale));
    }
}

/// Row `r` of a lane-interleaved trellis matrix; `alpha` is the row scale.
pub fn trellis_row(pay: &[u8], rate: usize, cols: usize, r: usize, alpha: f32, cb: &[f32]) -> Vec<f32> {
    let (tiles, rb, lane) = (cols / TILE, r / 32, r % 32);
    let mut out = Vec::with_capacity(cols);
    for tile in 0..tiles {
        let base = (rb * tiles + tile) * TILE * rate;
        let bit = |i: usize| {
            let (chunk, b) = (i / (16 * rate), i % (16 * rate));
            let p = base + chunk * CHUNK * rate;
            let (w, o) = (b / 32, b % 32);
            if rate == 8 {
                return u32_at(pay, p + lane * 16 + w * 4) >> (31 - o) & 1;
            }
            match (w, rate) {
                (0 | 1, _) => u32_at(pay, p + lane * 8 + w * 4) >> (31 - o) & 1,
                (2, 6 | 7) => u32_at(pay, p + 256 + lane * 4) >> (31 - o) & 1,
                (2, _) => u16_at(pay, p + 256 + lane * 2) >> (15 - o) & 1,
                _ => u16_at(pay, p + 384 + lane * 2) >> (15 - o) & 1,
            }
        };
        trellis_tile(rate, bit, cb, alpha * (8.0 / 9.0), &mut out);
    }
    out
}

/// A row of the embedding tail: four byte-packed rate-7 tiles.
pub fn trellis_row_packed(pay: &[u8], alpha: f32, cb: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(pay.len() / 126 * TILE);
    for t in pay.chunks(126) {
        trellis_tile(7, |i| (t[i / 8] >> (7 - i % 8) & 1) as u32, cb, alpha * (8.0 / 9.0), &mut out);
    }
    out
}

/// Token embeddings, decoded row by row on the host.
pub struct Embedding {
    rot: Rotation,
    nf4: Vec<f32>,
    nf3: Vec<f32>,
    cb: Vec<f32>,
    row_of: Vec<u32>,
}

impl Embedding {
    pub fn load(w: &crate::weights::Weights) -> anyhow::Result<Self> {
        Ok(Self {
            rot: Rotation { sg: w.f32s("embed.sg")?, q: w.f32s("embed.Q")? },
            nf4: table(&NF4_BITS),
            nf3: table(&NF3_BITS),
            cb: w.f32s("vocab_cb128k")?,
            row_of: w.get("embed.row_of_tok")?.to_u32()?,
        })
    }

    pub fn row(&self, w: &crate::weights::Weights, id: u32) -> anyhow::Result<Vec<f32>> {
        let i = id as usize;
        anyhow::ensure!(i < self.row_of.len(), "token id {id} is outside the vocabulary");
        let r = self.row_of[i] as usize;
        let d = self.rot.sg.len();
        let tier = w.get("embed.tier_of_tok")?.data[i];
        if tier == 3 {
            let t = w.get("embed.t0_w")?;
            return Ok(t.data[r * d * 4..(r + 1) * d * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
        }
        let g = d / 128;
        let mut out: Vec<f32> = match tier {
            0 => {
                let (q, s) = (w.get("embed.q4_q")?, w.get("embed.q4_sc")?);
                let q = &q.data[r * d / 2..(r + 1) * d / 2];
                (0..d).map(|c| self.nf4[(q[c / 2] >> (4 * (c % 2)) & 15) as usize] * f16_at(s.data, r * g + c / 128)).collect()
            }
            1 => {
                let (q, s) = (w.get("embed.q3_q")?, w.get("embed.q3_sc")?);
                let n = d * 3 / 8;
                let q = &q.data[r * n..(r + 1) * n];
                let bit = |b: usize| (q[b / 8] >> (b % 8) & 1) as usize;
                (0..d).map(|c| self.nf3[bit(3 * c) | bit(3 * c + 1) << 1 | bit(3 * c + 2) << 2] * f16_at(s.data, r * g + c / 128)).collect()
            }
            2 => {
                let (p, a) = (w.get("embed.tail_p")?, w.get("embed.tail_al")?);
                let n = d / TILE * 126;
                trellis_row_packed(&p.data[r * n..(r + 1) * n], f16_at(a.data, r), &self.cb)
            }
            t => anyhow::bail!("unknown embedding tier {t}"),
        };
        self.rot.inverse(&mut out);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_is_orthogonal() {
        // a 3x3 orthogonal matrix (Householder reflection)
        let v = [1.0f32 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
        let q = (0..9).map(|i| (i % 4 == 0) as u32 as f32 - 2.0 * v[i / 3] * v[i % 3]).collect();
        let sg = (0..192).map(|i| if i % 5 < 2 { -1.0 } else { 1.0 }).collect();
        let r = Rotation { sg, q };
        let x: Vec<f32> = (0..192).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let mut y = r.forward(&x);
        let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!((norm(&x) - norm(&y)).abs() < 1e-3);
        r.inverse(&mut y);
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn expanded_lut_rotates_left() {
        let small: Vec<u8> = (0..4096).map(|i| (i % 4) as u8 * 32).collect();
        let lut = trellis_lut(&small);
        assert_eq!(lut.len(), 4096 * 8);
        for r in 0..4 {
            for j in 0..4 {
                assert_eq!(f16_at(&lut, (r * 1024 + 7) * 4 + j), ((j + r) % 4) as f32);
            }
        }
    }

    #[test]
    fn packed_and_interleaved_trellis_agree() {
        // the same bitstream stored byte-packed and lane-interleaved must decode identically
        let cb: Vec<f32> = (0..65536).map(|i| (i % 977) as f32).collect();
        let packed: Vec<u8> = (0..126u32).map(|i| (i * 73 + 11) as u8).collect();
        let bits: Vec<u32> = (0..1008).map(|i| (packed[i / 8] >> (7 - i % 8) & 1) as u32).collect();
        let word = |r: std::ops::Range<usize>| bits[r].iter().fold(0u32, |a, b| a << 1 | b);
        let mut pay = vec![0u8; TILE * 7];
        let lane = 5;
        for c in 0..9 {
            let (p, b) = (c * CHUNK * 7, c * 112);
            pay[p + lane * 8..][..4].copy_from_slice(&word(b..b + 32).to_le_bytes());
            pay[p + lane * 8 + 4..][..4].copy_from_slice(&word(b + 32..b + 64).to_le_bytes());
            pay[p + 256 + lane * 4..][..4].copy_from_slice(&word(b + 64..b + 96).to_le_bytes());
            pay[p + 384 + lane * 2..][..2].copy_from_slice(&(word(b + 96..b + 112) as u16).to_le_bytes());
        }
        assert_eq!(trellis_row_packed(&packed, 1.5, &cb), trellis_row(&pay, 7, TILE, lane, 1.5, &cb));
    }
}
