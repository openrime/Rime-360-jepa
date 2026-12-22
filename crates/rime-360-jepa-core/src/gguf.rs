//! Pure-Rust GGUF v2/v3 parser and dequantizer for `360-JEPA` / DINOv3 `VitWeights`.
//!
//! Supports `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, and `Q4_1` tensors (including the official
//! `jethac/jepa360-vk@v0.1.0` `vits16-f16.gguf` and `vits16-q8_0.gguf` GGUF v3 checkpoints),
//! constructing `jepa360_core::VitWeights` so the existing Vulkan `VitEngine` and 4-layer
//! `MultiTapRunner` run identically across `.safetensors` and `.gguf` inputs.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use jepa360_core::{LayerWeights, VitArch, VitWeights};
use memmap2::Mmap;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q4_1: u32 = 3;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_BF16: u32 = 30;

const MAX_ARRAY_DEPTH: usize = 16;

/// Scalar metadata value parsed from a GGUF header.
#[derive(Clone, Debug)]
pub enum GgufMetaValue {
    UInt(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Array,
}

impl GgufMetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::UInt(v) => Some(v),
            Self::Int(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Tensor descriptor from the GGUF tensor info table.
#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    /// GGML dimension list (`dims[0]` is the innermost/contiguous dimension).
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Byte offset relative to `GgufFile::data_offset`.
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn numel(&self) -> Result<usize> {
        let mut total: u64 = 1;
        for &d in &self.dims {
            total = total
                .checked_mul(d)
                .with_context(|| format!("tensor '{}' element count overflow", self.name))?;
        }
        usize::try_from(total)
            .with_context(|| format!("tensor '{}' element count exceeds usize", self.name))
    }

    pub fn byte_len(&self) -> Result<usize> {
        let numel = self.numel()?;
        let (block_elems, block_bytes): (usize, usize) = match self.ggml_type {
            GGML_TYPE_F32 => (1, 4),
            GGML_TYPE_F16 | GGML_TYPE_BF16 => (1, 2),
            GGML_TYPE_Q4_0 => (32, 18),
            GGML_TYPE_Q4_1 => (32, 20),
            GGML_TYPE_Q8_0 => (32, 34),
            other => bail!(
                "unsupported GGML tensor type {} for tensor '{}'",
                other,
                self.name
            ),
        };
        if block_elems > 1 {
            let inner = self.dims.first().copied().unwrap_or(0) as usize;
            ensure!(
                inner.is_multiple_of(block_elems) && numel.is_multiple_of(block_elems),
                "quantized tensor '{}' innermost dim {} / numel {} is not divisible by block size {}",
                self.name,
                inner,
                numel,
                block_elems
            );
        }
        (numel / block_elems)
            .checked_mul(block_bytes)
            .with_context(|| format!("tensor '{}' byte length overflow", self.name))
    }
}

/// Parsed GGUF v2/v3 header and tensor table referencing an external byte buffer.
#[derive(Clone, Debug)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub metadata: HashMap<String, GgufMetaValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub data_offset: usize,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow::anyhow!("GGUF offset overflow"))?;
        ensure!(
            end <= self.data.len(),
            "unexpected EOF in GGUF at offset {} (needed {} bytes, have {})",
            self.pos,
            n,
            self.data.len()
        );
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_bytes(1)?[0] as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64).context("GGUF string length exceeds usize")?;
        let raw = self.read_bytes(len)?;
        std::str::from_utf8(raw)
            .context("invalid UTF-8 in GGUF string")
            .map(str::to_owned)
    }

    fn read_value(&mut self, value_type: u32, depth: usize) -> Result<GgufMetaValue> {
        ensure!(
            depth <= MAX_ARRAY_DEPTH,
            "GGUF metadata array nesting too deep"
        );
        match value_type {
            0 => Ok(GgufMetaValue::UInt(self.read_u8()? as u64)),
            1 => Ok(GgufMetaValue::Int(self.read_i8()? as i64)),
            2 => Ok(GgufMetaValue::UInt(self.read_u16()? as u64)),
            3 => Ok(GgufMetaValue::Int(self.read_i16()? as i64)),
            4 => Ok(GgufMetaValue::UInt(self.read_u32()? as u64)),
            5 => Ok(GgufMetaValue::Int(self.read_i32()? as i64)),
            6 => Ok(GgufMetaValue::Float(self.read_f32()? as f64)),
            7 => Ok(GgufMetaValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufMetaValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count =
                    usize::try_from(self.read_u64()?).context("GGUF array length exceeds usize")?;
                // Fixed-size primitive arrays can be skipped in O(1) without looping millions of elements.
                let fixed_elem_bytes = match elem_type {
                    0 | 1 | 7 => Some(1usize),
                    2 | 3 => Some(2usize),
                    4..=6 => Some(4usize),
                    10..=12 => Some(8usize),
                    _ => None,
                };
                if let Some(sz) = fixed_elem_bytes {
                    let skip = count
                        .checked_mul(sz)
                        .context("GGUF array byte size overflow")?;
                    let _ = self.read_bytes(skip)?;
                } else {
                    for _ in 0..count {
                        let _ = self.read_value(elem_type, depth + 1)?;
                    }
                }
                Ok(GgufMetaValue::Array)
            }
            10 => Ok(GgufMetaValue::UInt(self.read_u64()?)),
            11 => Ok(GgufMetaValue::Int(self.read_i64()?)),
            12 => Ok(GgufMetaValue::Float(self.read_f64()?)),
            other => bail!("unknown GGUF metadata value type {other}"),
        }
    }
}

impl GgufFile {
    /// Parses a GGUF v2/v3 header and tensor table from raw file bytes.
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut cur = Cursor::new(data);
        let magic = cur.read_bytes(4)?;
        ensure!(magic == GGUF_MAGIC, "not a GGUF file (bad magic)");
        let version = cur.read_u32()?;
        ensure!(
            version == 2 || version == 3,
            "unsupported GGUF version {version} (expected 2 or 3)"
        );
        let tensor_count =
            usize::try_from(cur.read_u64()?).context("GGUF tensor_count exceeds usize")?;
        let kv_count =
            usize::try_from(cur.read_u64()?).context("GGUF metadata_kv_count exceeds usize")?;

        let mut metadata = HashMap::with_capacity(kv_count.min(4096));
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype, 0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufMetaValue::as_u64)
            .map(|v| usize::try_from(v).context("general.alignment exceeds usize"))
            .transpose()?
            .unwrap_or(32);
        ensure!(
            alignment > 0 && alignment.is_power_of_two(),
            "invalid GGUF general.alignment {alignment}"
        );

        let mut tensors = HashMap::with_capacity(tensor_count.min(16384));
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            ensure!(
                n_dims <= 8,
                "GGUF tensor '{name}' has unsupported rank {n_dims}"
            );
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let ggml_type = cur.read_u32()?;
            let offset = cur.read_u64()?;
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        let rem = cur.pos % alignment;
        let data_offset = if rem == 0 {
            cur.pos
        } else {
            cur.pos
                .checked_add(alignment - rem)
                .context("GGUF data_offset overflow")?
        };
        ensure!(
            data_offset <= data.len(),
            "GGUF tensor data offset {} exceeds file size {}",
            data_offset,
            data.len()
        );

        Ok(Self {
            version,
            alignment,
            metadata,
            tensors,
            data_offset,
        })
    }

    /// Reads and dequantizes a tensor to row-major `Vec<f32>`.
    pub fn read_tensor_f32(&self, data: &[u8], name: &str) -> Result<Vec<f32>> {
        let info = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor '{name}' in GGUF"))?;
        let rel_off = usize::try_from(info.offset)
            .with_context(|| format!("tensor '{name}' offset exceeds usize"))?;
        let byte_len = info.byte_len()?;
        let start = self
            .data_offset
            .checked_add(rel_off)
            .context("GGUF tensor start overflow")?;
        let end = start
            .checked_add(byte_len)
            .context("GGUF tensor end overflow")?;
        ensure!(
            end <= data.len(),
            "GGUF tensor '{name}' slice [{start}..{end}) exceeds file size {}",
            data.len()
        );
        dequantize_tensor(&data[start..end], info)
    }

    fn read_candidates(&self, data: &[u8], candidates: &[String]) -> Result<Vec<f32>> {
        for name in candidates {
            if self.tensors.contains_key(name) {
                return self.read_tensor_f32(data, name);
            }
        }
        bail!("missing GGUF tensor; tried: {}", candidates.join(", "))
    }

    fn read_checked(
        &self,
        data: &[u8],
        candidates: &[String],
        expected_len: usize,
    ) -> Result<Vec<f32>> {
        let vals = self.read_candidates(data, candidates)?;
        ensure!(
            vals.len() == expected_len,
            "unexpected GGUF tensor length for {}: expected {}, got {}",
            candidates.first().map(String::as_str).unwrap_or("?"),
            expected_len,
            vals.len()
        );
        Ok(vals)
    }
}

fn dequantize_tensor(raw: &[u8], info: &GgufTensorInfo) -> Result<Vec<f32>> {
    let numel = info.numel()?;
    match info.ggml_type {
        GGML_TYPE_F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        GGML_TYPE_F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect()),
        GGML_TYPE_BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect()),
        GGML_TYPE_Q8_0 => {
            let mut out = Vec::with_capacity(numel);
            for block in raw.as_chunks::<34>().0 {
                let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
                for &q in &block[2..34] {
                    out.push(d * (q as i8) as f32);
                }
            }
            Ok(out)
        }
        GGML_TYPE_Q4_0 => {
            let mut out = Vec::with_capacity(numel);
            for block in raw.as_chunks::<18>().0 {
                let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
                let qs = &block[2..18];
                for &b in qs {
                    let lo = ((b & 0x0F) as i32) - 8;
                    out.push(d * lo as f32);
                }
                for &b in qs {
                    let hi = ((b >> 4) as i32) - 8;
                    out.push(d * hi as f32);
                }
            }
            Ok(out)
        }
        GGML_TYPE_Q4_1 => {
            let mut out = Vec::with_capacity(numel);
            for block in raw.as_chunks::<20>().0 {
                let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
                let m = f16::from_le_bytes([block[2], block[3]]).to_f32();
                let qs = &block[4..20];
                for &b in qs {
                    let lo = (b & 0x0F) as f32;
                    out.push(d * lo + m);
                }
                for &b in qs {
                    let hi = (b >> 4) as f32;
                    out.push(d * hi + m);
                }
            }
            Ok(out)
        }
        other => bail!(
            "unsupported GGML tensor type {} for tensor '{}'",
            other,
            info.name
        ),
    }
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let srow = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = srow[c];
        }
    }
    dst
}

fn infer_arch(gguf: &GgufFile) -> Result<VitArch> {
    let cls_info = ["embeddings.cls_token", "body.embeddings.cls_token"]
        .into_iter()
        .find_map(|k| gguf.tensors.get(k))
        .context("missing embeddings.cls_token tensor in GGUF")?;
    let d = cls_info.numel()?;

    let mut max_layer = 0usize;
    for name in gguf.tensors.keys() {
        for pat in ["model.layer.", "layer."] {
            if let Some(rest) = name.split(pat).nth(1)
                && let Some(num_str) = rest.split('.').next()
                && let Ok(idx) = num_str.parse::<usize>()
            {
                max_layer = max_layer.max(idx + 1);
            }
        }
    }

    if let Some(meta_d) = gguf
        .metadata
        .get("vit.hidden_size")
        .and_then(GgufMetaValue::as_u64)
    {
        ensure!(
            meta_d as usize == d,
            "GGUF metadata vit.hidden_size ({meta_d}) disagrees with cls_token size ({d})"
        );
    }
    if let Some(meta_l) = gguf
        .metadata
        .get("vit.num_hidden_layers")
        .and_then(GgufMetaValue::as_u64)
    {
        ensure!(
            meta_l as usize == max_layer,
            "GGUF metadata vit.num_hidden_layers ({meta_l}) disagrees with tensor layers ({max_layer})"
        );
    }

    match (d, max_layer) {
        (384, 12) => Ok(VitArch::VitS),
        (768, 12) => Ok(VitArch::VitB),
        (1024, 24) => Ok(VitArch::VitL),
        _ => bail!("unsupported GGUF ViT shape D={d}, L={max_layer} (expected ViT-S/B/L)"),
    }
}

/// Returns `true` if `path` starts with the `GGUF` magic bytes or has a `.gguf` extension.
pub fn is_gguf_path(path: &Path) -> bool {
    if let Ok(mut f) = File::open(path) {
        use std::io::Read;
        let mut magic = [0u8; 4];
        if f.read_exact(&mut magic).is_ok() {
            return magic == GGUF_MAGIC;
        }
    }
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// Loads `jepa360_core::VitWeights` from a GGUF v2/v3 file on disk via memory mapping.
pub fn load_vit_weights_from_gguf(path: &Path) -> Result<VitWeights> {
    let file = File::open(path).with_context(|| format!("open GGUF {}", path.display()))?;
    let mmap =
        unsafe { Mmap::map(&file) }.with_context(|| format!("mmap GGUF {}", path.display()))?;
    load_vit_weights_from_gguf_bytes(&mmap)
        .with_context(|| format!("parse GGUF {}", path.display()))
}

/// Loads `jepa360_core::VitWeights` from raw GGUF v2/v3 bytes.
pub fn load_vit_weights_from_gguf_bytes(data: &[u8]) -> Result<VitWeights> {
    let gguf = GgufFile::parse(data)?;
    let arch = infer_arch(&gguf)?;
    let d = arch.hidden_size();
    let mlp = arch.intermediate_size();
    let n_layers = arch.num_layers();

    let cls = gguf.read_checked(
        data,
        &[
            "embeddings.cls_token".into(),
            "body.embeddings.cls_token".into(),
        ],
        d,
    )?;
    let reg = gguf.read_checked(
        data,
        &[
            "embeddings.register_tokens".into(),
            "body.embeddings.register_tokens".into(),
        ],
        4 * d,
    )?;
    let mut prefix_tokens = Vec::with_capacity(5 * d);
    prefix_tokens.extend_from_slice(&cls);
    prefix_tokens.extend_from_slice(&reg);

    let patch_w = gguf.read_checked(
        data,
        &[
            "embeddings.patch_embeddings.weight".into(),
            "body.embeddings.patch_embeddings.weight".into(),
        ],
        d * 3 * 16 * 16,
    )?;
    let patch_b = gguf.read_checked(
        data,
        &[
            "embeddings.patch_embeddings.bias".into(),
            "body.embeddings.patch_embeddings.bias".into(),
        ],
        d,
    )?;
    let patch_w_t = transpose_2d(&patch_w, d, 3 * 16 * 16);

    let mut layers = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let pfx = [
            format!("model.layer.{i}"),
            format!("layer.{i}"),
            format!("body.model.layer.{i}"),
            format!("body.layer.{i}"),
        ];
        let cand =
            |suffix: &str| -> Vec<String> { pfx.iter().map(|p| format!("{p}.{suffix}")).collect() };

        let norm1_w = gguf.read_checked(data, &cand("norm1.weight"), d)?;
        let norm1_b = gguf.read_checked(data, &cand("norm1.bias"), d)?;

        let q_w = gguf.read_checked(data, &cand("attention.q_proj.weight"), d * d)?;
        let k_w = gguf.read_checked(data, &cand("attention.k_proj.weight"), d * d)?;
        let v_w = gguf.read_checked(data, &cand("attention.v_proj.weight"), d * d)?;

        let mut qkv_cat = Vec::with_capacity(3 * d * d);
        qkv_cat.extend_from_slice(&q_w);
        qkv_cat.extend_from_slice(&k_w);
        qkv_cat.extend_from_slice(&v_w);
        let qkv_w_t = transpose_2d(&qkv_cat, 3 * d, d);

        let q_b = gguf
            .read_checked(data, &cand("attention.q_proj.bias"), d)
            .unwrap_or_else(|_| vec![0.0; d]);
        let k_b = gguf
            .read_checked(data, &cand("attention.k_proj.bias"), d)
            .unwrap_or_else(|_| vec![0.0; d]);
        let v_b = gguf
            .read_checked(data, &cand("attention.v_proj.bias"), d)
            .unwrap_or_else(|_| vec![0.0; d]);
        let mut qkv_b = Vec::with_capacity(3 * d);
        qkv_b.extend_from_slice(&q_b);
        qkv_b.extend_from_slice(&k_b);
        qkv_b.extend_from_slice(&v_b);

        let o_w = gguf.read_checked(data, &cand("attention.o_proj.weight"), d * d)?;
        let out_w_t = transpose_2d(&o_w, d, d);
        let out_b = gguf
            .read_checked(data, &cand("attention.o_proj.bias"), d)
            .unwrap_or_else(|_| vec![0.0; d]);
        let ls1 = gguf
            .read_checked(data, &cand("layer_scale1.lambda1"), d)
            .unwrap_or_else(|_| vec![1.0; d]);

        let norm2_w = gguf.read_checked(data, &cand("norm2.weight"), d)?;
        let norm2_b = gguf.read_checked(data, &cand("norm2.bias"), d)?;

        let up_w = gguf.read_checked(data, &cand("mlp.up_proj.weight"), mlp * d)?;
        let fc1_w_t = transpose_2d(&up_w, mlp, d);
        let fc1_b = gguf
            .read_checked(data, &cand("mlp.up_proj.bias"), mlp)
            .unwrap_or_else(|_| vec![0.0; mlp]);

        let down_w = gguf.read_checked(data, &cand("mlp.down_proj.weight"), d * mlp)?;
        let fc2_w_t = transpose_2d(&down_w, d, mlp);
        let fc2_b = gguf
            .read_checked(data, &cand("mlp.down_proj.bias"), d)
            .unwrap_or_else(|_| vec![0.0; d]);
        let ls2 = gguf
            .read_checked(data, &cand("layer_scale2.lambda1"), d)
            .unwrap_or_else(|_| vec![1.0; d]);

        layers.push(LayerWeights {
            norm1_w,
            norm1_b,
            qkv_w_t,
            qkv_b,
            out_w_t,
            out_b,
            ls1,
            norm2_w,
            norm2_b,
            fc1_w_t,
            fc1_b,
            fc2_w_t,
            fc2_b,
            ls2,
        });
    }

    let final_norm_w =
        gguf.read_checked(data, &["norm.weight".into(), "body.norm.weight".into()], d)?;
    let final_norm_b =
        gguf.read_checked(data, &["norm.bias".into(), "body.norm.bias".into()], d)?;

    Ok(VitWeights {
        arch,
        prefix_tokens,
        patch_w_t,
        patch_b,
        layers,
        final_norm_w,
        final_norm_b,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn encode_f32(vals: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    fn encode_f16(vals: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            b.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        b
    }

    fn encode_bf16(vals: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            b.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        b
    }

    fn encode_q8_0(vals: &[f32]) -> Vec<u8> {
        assert_eq!(vals.len() % 32, 0);
        let mut b = Vec::with_capacity((vals.len() / 32) * 34);
        for chunk in vals.as_chunks::<32>().0 {
            let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let d_f16 = f16::from_f32(d);
            let inv = if d_f16.to_f32() > 0.0 {
                1.0 / d_f16.to_f32()
            } else {
                0.0
            };
            b.extend_from_slice(&d_f16.to_le_bytes());
            for &v in chunk {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                b.push(q as u8);
            }
        }
        b
    }

    fn build_synthetic_gguf_v3(weights: &VitWeights, quant_2d: u32) -> Vec<u8> {
        let d = weights.arch.hidden_size();
        let mlp = weights.arch.intermediate_size();
        let n_layers = weights.arch.num_layers();

        let mut entries: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let encode_proj = |vals: &[f32]| -> (u32, Vec<u8>) {
            match quant_2d {
                GGML_TYPE_Q8_0 => (GGML_TYPE_Q8_0, encode_q8_0(vals)),
                GGML_TYPE_BF16 => (GGML_TYPE_BF16, encode_bf16(vals)),
                _ => (GGML_TYPE_F16, encode_f16(vals)),
            }
        };

        entries.push((
            "embeddings.cls_token".into(),
            vec![d as u64, 1, 1],
            GGML_TYPE_F16,
            encode_f16(&weights.prefix_tokens[0..d]),
        ));
        entries.push((
            "embeddings.register_tokens".into(),
            vec![d as u64, 4, 1],
            GGML_TYPE_F16,
            encode_f16(&weights.prefix_tokens[d..5 * d]),
        ));
        let patch_w = transpose_2d(&weights.patch_w_t, 768, d);
        entries.push((
            "embeddings.patch_embeddings.weight".into(),
            vec![16, 16, 3, d as u64],
            GGML_TYPE_F16,
            encode_f16(&patch_w),
        ));
        entries.push((
            "embeddings.patch_embeddings.bias".into(),
            vec![d as u64],
            GGML_TYPE_F32,
            encode_f32(&weights.patch_b),
        ));

        for (i, lw) in weights.layers.iter().enumerate() {
            let pfx = format!("model.layer.{i}");
            entries.push((
                format!("{pfx}.norm1.weight"),
                vec![d as u64],
                GGML_TYPE_F32,
                encode_f32(&lw.norm1_w),
            ));
            entries.push((
                format!("{pfx}.norm1.bias"),
                vec![d as u64],
                GGML_TYPE_F32,
                encode_f32(&lw.norm1_b),
            ));

            let qkv_cat = transpose_2d(&lw.qkv_w_t, d, 3 * d);
            for (k, part) in ["q_proj", "k_proj", "v_proj"].into_iter().enumerate() {
                let (t, bytes) = encode_proj(&qkv_cat[k * d * d..(k + 1) * d * d]);
                entries.push((
                    format!("{pfx}.attention.{part}.weight"),
                    vec![d as u64, d as u64],
                    t,
                    bytes,
                ));
                entries.push((
                    format!("{pfx}.attention.{part}.bias"),
                    vec![d as u64],
                    GGML_TYPE_F32,
                    encode_f32(&lw.qkv_b[k * d..(k + 1) * d]),
                ));
            }
            let o_w = transpose_2d(&lw.out_w_t, d, d);
            let (ot, ob) = encode_proj(&o_w);
            entries.push((
                format!("{pfx}.attention.o_proj.weight"),
                vec![d as u64, d as u64],
                ot,
                ob,
            ));
            entries.push((
                format!("{pfx}.attention.o_proj.bias"),
                vec![d as u64],
                GGML_TYPE_F32,
                encode_f32(&lw.out_b),
            ));
            entries.push((
                format!("{pfx}.layer_scale1.lambda1"),
                vec![d as u64],
                GGML_TYPE_F32,
                encode_f32(&lw.ls1),
            ));
            entries.push((
                format!("{pfx}.norm2.weight"),
                vec![d as u64],
                GGML_TYPE_F32,
                encode_f32(&lw.norm2_w),
            ));
            entries.push((
                format!("{pfx}.norm2.bias"),
                vec![d as u64],
                GGML_TYPE_F32,
                encode_f32(&lw.norm2_b),
            ));
            let up_w = transpose_2d(&lw.fc1_w_t, d, mlp);
            let (ut, ub) = encode_proj(&up_w);
            entries.push((
                format!("{pfx}.mlp.up_proj.weight"),
                vec![d as u64, mlp as u64],
                ut,
                ub,
            ));
            entries.push((
                format!("{pfx}.mlp.up_proj.bias"),
                vec![mlp as u64],
                GGML_TYPE_F32,
                encode_f32(&lw.fc1_b),
            ));
            let down_w = transpose_2d(&lw.fc2_w_t, mlp, d);
            let (dt, db) = encode_proj(&down_w);
            entries.push((
                format!("{pfx}.mlp.down_proj.weight"),
                vec![mlp as u64, d as u64],
                dt,
                db,
            ));
            entries.push((
                format!("{pfx}.mlp.down_proj.bias"),
                vec![d as u64],
                GGML_TYPE_F32,
                encode_f32(&lw.fc2_b),
            ));
            entries.push((
                format!("{pfx}.layer_scale2.lambda1"),
                vec![d as u64],
                GGML_TYPE_F32,
                encode_f32(&lw.ls2),
            ));
        }

        entries.push((
            "norm.weight".into(),
            vec![d as u64],
            GGML_TYPE_F32,
            encode_f32(&weights.final_norm_w),
        ));
        entries.push((
            "norm.bias".into(),
            vec![d as u64],
            GGML_TYPE_F32,
            encode_f32(&weights.final_norm_b),
        ));

        let align = 32usize;
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes()); // 4 KV entries

        // KV 1: general.architecture
        write_gguf_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(&mut out, "jepa360-vit");
        // KV 2: general.alignment
        write_gguf_str(&mut out, "general.alignment");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(align as u32).to_le_bytes());
        // KV 3: vit.hidden_size
        write_gguf_str(&mut out, "vit.hidden_size");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(d as u32).to_le_bytes());
        // KV 4: vit.num_hidden_layers
        write_gguf_str(&mut out, "vit.num_hidden_layers");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(n_layers as u32).to_le_bytes());

        // Compute aligned relative offsets
        let mut rel_off = 0usize;
        let mut offsets = Vec::with_capacity(entries.len());
        for (_, _, _, bytes) in &entries {
            offsets.push(rel_off as u64);
            rel_off += bytes.len();
            let rem = rel_off % align;
            if rem != 0 {
                rel_off += align - rem;
            }
        }

        for ((name, dims, gtype, _), off) in entries.iter().zip(&offsets) {
            write_gguf_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&gtype.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }

        // Align header before tensor data section
        let rem = out.len() % align;
        if rem != 0 {
            out.resize(out.len() + (align - rem), 0);
        }
        let data_start = out.len();
        for ((_, _, _, bytes), &off) in entries.iter().zip(&offsets) {
            assert_eq!(out.len() - data_start, off as usize);
            out.extend_from_slice(bytes);
            let r = out.len() % align;
            if r != 0 {
                out.resize(out.len() + (align - r), 0);
            }
        }
        out
    }

    #[test]
    fn gguf_v3_f16_and_q8_0_roundtrip_match_vit_weights() -> Result<()> {
        let orig = VitWeights::deterministic(VitArch::VitS);

        // F16 roundtrip
        let f16_bytes = build_synthetic_gguf_v3(&orig, GGML_TYPE_F16);
        let loaded_f16 = load_vit_weights_from_gguf_bytes(&f16_bytes)?;
        assert_eq!(loaded_f16.arch, VitArch::VitS);
        let max_err_f16 = orig.layers[0]
            .qkv_w_t
            .iter()
            .zip(&loaded_f16.layers[0].qkv_w_t)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_f16 < 1e-4, "F16 roundtrip max_err={max_err_f16}");

        // Q8_0 roundtrip
        let q8_bytes = build_synthetic_gguf_v3(&orig, GGML_TYPE_Q8_0);
        let loaded_q8 = load_vit_weights_from_gguf_bytes(&q8_bytes)?;
        assert_eq!(loaded_q8.arch, VitArch::VitS);
        let max_err_q8 = orig.layers[0]
            .fc1_w_t
            .iter()
            .zip(&loaded_q8.layers[0].fc1_w_t)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_q8 < 5e-4, "Q8_0 roundtrip max_err={max_err_q8}");

        // BF16 roundtrip
        let bf16_bytes = build_synthetic_gguf_v3(&orig, GGML_TYPE_BF16);
        let loaded_bf16 = load_vit_weights_from_gguf_bytes(&bf16_bytes)?;
        let max_err_bf16 = orig.layers[0]
            .fc2_w_t
            .iter()
            .zip(&loaded_bf16.layers[0].fc2_w_t)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_bf16 < 5e-4, "BF16 roundtrip max_err={max_err_bf16}");
        Ok(())
    }

    #[test]
    fn gguf_rejects_corrupt_magic_and_truncated_data() {
        assert!(load_vit_weights_from_gguf_bytes(b"NOPE12345678").is_err());
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(&GGUF_MAGIC);
        bad_ver.extend_from_slice(&99u32.to_le_bytes());
        bad_ver.extend_from_slice(&0u64.to_le_bytes());
        bad_ver.extend_from_slice(&0u64.to_le_bytes());
        assert!(load_vit_weights_from_gguf_bytes(&bad_ver).is_err());
    }

    #[test]
    fn q4_0_and_q4_1_dequantize_correctly() -> Result<()> {
        let mut block40 = vec![0u8; 18];
        block40[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        // nibble lo = 10 -> (10-8)*0.5 = 1.0, hi = 4 -> (4-8)*0.5 = -2.0
        for b in &mut block40[2..18] {
            *b = (4u8 << 4) | 10u8;
        }
        let info40 = GgufTensorInfo {
            name: "t40".into(),
            dims: vec![32],
            ggml_type: GGML_TYPE_Q4_0,
            offset: 0,
        };
        let vals40 = dequantize_tensor(&block40, &info40)?;
        assert_eq!(vals40.len(), 32);
        assert!((vals40[0] - 1.0).abs() < 1e-5);
        assert!((vals40[16] - (-2.0)).abs() < 1e-5);

        let mut block41 = vec![0u8; 20];
        block41[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        block41[2..4].copy_from_slice(&f16::from_f32(-1.0).to_le_bytes());
        for b in &mut block41[4..20] {
            *b = (8u8 << 4) | 4u8;
        }
        let info41 = GgufTensorInfo {
            name: "t41".into(),
            dims: vec![32],
            ggml_type: GGML_TYPE_Q4_1,
            offset: 0,
        };
        let vals41 = dequantize_tensor(&block41, &info41)?;
        assert_eq!(vals41.len(), 32);
        assert!((vals41[0] - 0.0).abs() < 1e-5);
        assert!((vals41[16] - 1.0).abs() < 1e-5);
        Ok(())
    }
}
