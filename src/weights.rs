//! Reader for the `neutrino-2-mac.weights` container (`fermion_v51_mac_v1`):
//! `"FV51MAC1"`, u64 LE header length, JSON header, then tensors at absolute offsets.
//! See `docs/FORMAT.md` for the tensor layouts.

use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

pub const WEIGHTS_FILE: &str = "neutrino-2-mac.weights";
const MAGIC: &[u8; 8] = b"FV51MAC1";
const FORMAT: &str = "fermion_v51_mac_v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    U8,
    U32,
    I8,
}

impl DType {
    fn size(self) -> usize {
        match self {
            DType::F32 | DType::U32 => 4,
            DType::F16 => 2,
            DType::U8 | DType::I8 => 1,
        }
    }
}

#[derive(Deserialize)]
struct RawEntry {
    name: String,
    offset: u64,
    nbytes: u64,
    dtype: String,
    shape: Vec<usize>,
}

#[derive(Deserialize)]
struct Header {
    format: String,
    config: crate::config::ModelConfig,
    head_meta: HeadMeta,
    entries: Vec<RawEntry>,
}

/// Row counts of the four head tiers (NF4, NF3, trellis, raw).
#[derive(Deserialize, Clone, Copy, Debug)]
pub struct HeadMeta {
    pub n4: usize,
    pub n3: usize,
    pub nt: usize,
    pub n0: usize,
}

struct Entry {
    offset: usize,
    nbytes: usize,
    dtype: DType,
    shape: Vec<usize>,
}

pub struct Weights {
    map: Mmap,
    entries: HashMap<String, Entry>,
    pub config: crate::config::ModelConfig,
    pub head: HeadMeta,
}

pub struct View<'a> {
    pub data: &'a [u8],
    pub dtype: DType,
    pub shape: &'a [usize],
}

impl Weights {
    pub fn open(dir: &Path) -> Result<Self> {
        let path = if dir.is_file() { dir.to_path_buf() } else { dir.join(WEIGHTS_FILE) };
        let file = std::fs::File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: the file is only read; it must not be truncated while the engine runs.
        let map = unsafe { Mmap::map(&file)? };
        if map.len() < 16 || &map[..8] != MAGIC {
            bail!("{} is not a Neutrino-2 (Mac) weights file", path.display());
        }
        let hl = u64::from_le_bytes(map[8..16].try_into().unwrap());
        if hl > (map.len() - 16) as u64 {
            bail!("{}: header is truncated", path.display());
        }
        let h: Header = serde_json::from_slice(&map[16..16 + hl as usize]).context("parsing the weights header")?;
        if h.format != FORMAT {
            bail!("unsupported weights format {:?} (expected {FORMAT})", h.format);
        }
        let mut entries = HashMap::with_capacity(h.entries.len());
        for e in h.entries {
            let dtype = match e.dtype.as_str() {
                "<f4" => DType::F32,
                "<f2" => DType::F16,
                "|u1" => DType::U8,
                "<u4" => DType::U32,
                "|i1" => DType::I8,
                o => bail!("tensor {}: unknown dtype {o}", e.name),
            };
            let count = e.shape.iter().try_fold(dtype.size(), |a, &b| a.checked_mul(b));
            let end = e.offset.checked_add(e.nbytes);
            if count != Some(e.nbytes as usize) || end.is_none_or(|x| x > map.len() as u64) {
                bail!("tensor {} is out of bounds or has an inconsistent size (is the download complete?)", e.name);
            }
            entries.insert(e.name, Entry { offset: e.offset as usize, nbytes: e.nbytes as usize, dtype, shape: e.shape });
        }
        Ok(Self { map, entries, config: h.config, head: h.head_meta })
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<View<'_>> {
        let e = self.entries.get(name).with_context(|| format!("tensor {name} not found"))?;
        Ok(View { data: &self.map[e.offset..e.offset + e.nbytes], dtype: e.dtype, shape: &e.shape })
    }

    pub fn f32s(&self, name: &str) -> Result<Vec<f32>> {
        self.get(name)?.to_f32()
    }
}

pub fn f16_at(b: &[u8], i: usize) -> f32 {
    half::f16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32()
}

pub fn u32_at(b: &[u8], byte: usize) -> u32 {
    u32::from_le_bytes(b[byte..byte + 4].try_into().unwrap())
}

pub fn u16_at(b: &[u8], byte: usize) -> u32 {
    u16::from_le_bytes([b[byte], b[byte + 1]]) as u32
}

impl View<'_> {
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        Ok(match self.dtype {
            DType::F32 => self.data.par_chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            DType::F16 => self.data.par_chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            d => bail!("tensor of type {d:?} is not floating point"),
        })
    }

    pub fn to_u32(&self) -> Result<Vec<u32>> {
        if self.dtype != DType::U32 {
            bail!("expected a u32 tensor, got {:?}", self.dtype);
        }
        Ok(self.data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn to_f16_bytes(&self) -> Result<Vec<u8>> {
        Ok(match self.dtype {
            DType::F16 => self.data.to_vec(),
            _ => self.to_f32()?.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect(),
        })
    }
}
