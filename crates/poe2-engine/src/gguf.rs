//! Pure-Rust GGUF (v2 / v3) binary parser and tensor reader.
//!
//! Parses metadata key-value pairs, tensor descriptors, quantization block sizes,
//! and streams tensor payloads directly from disk by offset without loading the
//! entire model file into host RAM.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::{DeltaNetConfig, TransformerConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelArch {
    Llama,
    Qwen2,
    Qwen3,
    Qwen35,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RopeType {
    /// Interleaved adjacent pairs: (x[2i], x[2i + 1]) — used by Llama GGUFs.
    Interleaved,
    /// Split-half pairs: (x[i], x[i + head_dim / 2]) — used by Qwen2 / Qwen3 GGUFs.
    NeoX,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    BF16 = 30,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            30 => Self::BF16,
            other => Self::Unknown(other),
        }
    }

    /// Number of scalar elements per quantization block.
    pub fn block_size(self) -> Result<usize> {
        Ok(match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K => 256,
            Self::Unknown(id) => bail!("Unsupported GGML tensor type id={id}"),
        })
    }

    /// Size in bytes of a single quantization block.
    pub fn block_bytes(self) -> Result<usize> {
        Ok(match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::Unknown(id) => bail!("Unsupported GGML tensor type id={id}"),
        })
    }

    pub fn tensor_byte_size(self, num_elements: u64) -> Result<usize> {
        let bs = self.block_size()? as u64;
        let bb = self.block_bytes()? as u64;
        if !num_elements.is_multiple_of(bs) {
            bail!(
                "Element count {num_elements} is not divisible by block size {bs} for {:?}",
                self
            );
        }
        Ok(((num_elements / bs) * bb) as usize)
    }
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<Vec<String>> {
        match self {
            Self::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    out.push(item.as_str()?.to_string());
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub fn as_i32_array(&self) -> Option<Vec<i32>> {
        match self {
            Self::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    let v = match *item {
                        Self::I32(x) => x,
                        Self::U32(x) => x as i32,
                        Self::I8(x) => x as i32,
                        Self::U8(x) => x as i32,
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(out)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dimensions (ne[0] is the innermost contiguous dimension, e.g. `[in_features, out_features]`).
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    /// Byte offset relative to `GgufFile::data_offset`.
    pub offset: u64,
}

impl TensorInfo {
    pub fn num_elements(&self) -> u64 {
        self.dims.iter().copied().product::<u64>().max(1)
    }

    pub fn byte_size(&self) -> Result<usize> {
        self.dtype.tensor_byte_size(self.num_elements())
    }
}

pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
    pub data_offset: u64,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)
            .with_context(|| format!("Failed to open GGUF file {}", path.display()))?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            bail!("Invalid GGUF magic {:?} in {}", magic, path.display());
        }

        let version = read_u32(&mut r)?;
        if version != 2 && version != 3 {
            bail!("Unsupported GGUF version {version} (expected 2 or 3)");
        }

        let tensor_count = read_u64(&mut r)? as usize;
        let metadata_kv_count = read_u64(&mut r)? as usize;

        let mut metadata = HashMap::with_capacity(metadata_kv_count);
        for _ in 0..metadata_kv_count {
            let key = read_gguf_string(&mut r)?;
            let val_type = read_u32(&mut r)?;
            let val = read_metadata_value(&mut r, val_type)
                .with_context(|| format!("Failed to parse GGUF metadata key `{key}`"))?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut tensor_order = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = read_gguf_string(&mut r)?;
            let n_dims = read_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut r)?);
            }
            let dtype = GgmlType::from_u32(read_u32(&mut r)?);
            let offset = read_u64(&mut r)?;
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    dtype,
                    offset,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetadataValue::as_u64)
            .unwrap_or(32)
            .max(1);
        let pos = r.stream_position()?;
        let data_offset = align_up(pos, alignment);

        Ok(Self {
            path,
            version,
            metadata,
            tensors,
            tensor_order,
            data_offset,
        })
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(MetadataValue::as_str)
    }

    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.metadata.get(key).and_then(MetadataValue::as_usize)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(MetadataValue::as_f32)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(|v| match v {
            MetadataValue::Bool(b) => Some(*b),
            _ => None,
        })
    }

    pub fn architecture(&self) -> Result<(ModelArch, String)> {
        let arch_str = self
            .get_str("general.architecture")
            .context("GGUF missing `general.architecture` metadata")?;
        let arch = match arch_str {
            "llama" => ModelArch::Llama,
            "qwen2" => ModelArch::Qwen2,
            "qwen3" => ModelArch::Qwen3,
            "qwen35" => ModelArch::Qwen35,
            other => bail!(
                "Unsupported GGUF architecture `{other}` (supported: llama, qwen2, qwen3, qwen35)"
            ),
        };
        Ok((arch, arch_str.to_string()))
    }

    pub fn transformer_config(&self) -> Result<(ModelArch, RopeType, TransformerConfig)> {
        let (arch, prefix) = self.architecture()?;
        let hidden_size = self
            .get_usize(&format!("{prefix}.embedding_length"))
            .context("Missing embedding_length")?;
        let intermediate_size = self
            .get_usize(&format!("{prefix}.feed_forward_length"))
            .context("Missing feed_forward_length")?;
        let num_hidden_layers = self
            .get_usize(&format!("{prefix}.block_count"))
            .context("Missing block_count")?;
        let num_attention_heads = self
            .get_usize(&format!("{prefix}.attention.head_count"))
            .context("Missing attention.head_count")?;
        let num_key_value_heads = self
            .get_usize(&format!("{prefix}.attention.head_count_kv"))
            .unwrap_or(num_attention_heads);
        let head_dim = self
            .get_usize(&format!("{prefix}.attention.key_length"))
            .unwrap_or(hidden_size / num_attention_heads);
        let rope_dim = self
            .get_usize(&format!("{prefix}.rope.dimension_count"))
            .unwrap_or(head_dim);
        let max_position_embeddings = self
            .get_usize(&format!("{prefix}.context_length"))
            .unwrap_or(4096);
        let rms_norm_eps = self
            .get_f32(&format!("{prefix}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let rope_theta = self
            .get_f32(&format!("{prefix}.rope.freq_base"))
            .unwrap_or(10_000.0);

        let deltanet = if arch == ModelArch::Qwen35 {
            let full_attention_interval = self
                .get_usize(&format!("{prefix}.full_attention_interval"))
                .unwrap_or(4);
            let conv_kernel = self
                .get_usize(&format!("{prefix}.ssm.conv_kernel"))
                .unwrap_or(4);
            let inner_size = self
                .get_usize(&format!("{prefix}.ssm.inner_size"))
                .context("Qwen3.5 GGUF missing ssm.inner_size")?;
            let state_size = self
                .get_usize(&format!("{prefix}.ssm.state_size"))
                .context("Qwen3.5 GGUF missing ssm.state_size")?;
            let num_v_heads = self
                .get_usize(&format!("{prefix}.ssm.time_step_rank"))
                .context("Qwen3.5 GGUF missing ssm.time_step_rank")?;
            let num_k_heads = self
                .get_usize(&format!("{prefix}.ssm.group_count"))
                .context("Qwen3.5 GGUF missing ssm.group_count")?;
            Some(DeltaNetConfig {
                full_attention_interval,
                conv_kernel,
                inner_size,
                state_size,
                num_k_heads,
                num_v_heads,
            })
        } else {
            None
        };

        let vocab_size = self
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as usize)
            .or_else(|| {
                self.metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(|v| match v {
                        MetadataValue::Array(a) => Some(a.len()),
                        _ => None,
                    })
            })
            .context("Could not determine vocab_size from token_embd.weight or tokenizer")?;

        let rope_type = match arch {
            ModelArch::Llama => RopeType::Interleaved,
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Qwen35 => RopeType::NeoX,
        };

        let use_qk_norm = self.tensors.contains_key("blk.0.attn_q_norm.weight")
            || self.get_bool(&format!("{prefix}.use_qk_norm")).unwrap_or(false);
        let use_value_residual = self.tensors.contains_key("blk.1.attn_v_res_alpha.weight")
            || self.get_bool(&format!("{prefix}.use_value_residual")).unwrap_or(false);

        let cfg = TransformerConfig {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rope_dim,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            deltanet,
            use_qk_norm,
            use_value_residual,
        };

        Ok((arch, rope_type, cfg))
    }

    /// Reads raw bytes for a single named tensor from the GGUF file.
    pub fn read_tensor_bytes(&self, file: &mut File, name: &str) -> Result<(TensorInfo, Vec<u8>)> {
        let info = self
            .tensors
            .get(name)
            .with_context(|| format!("Tensor `{name}` not found in GGUF"))?
            .clone();
        let byte_size = info.byte_size()?;
        let abs_offset = self
            .data_offset
            .checked_add(info.offset)
            .context("Tensor offset overflow")?;
        file.seek(SeekFrom::Start(abs_offset))?;
        let mut buf = vec![0u8; byte_size];
        file.read_exact(&mut buf)
            .with_context(|| format!("Failed to read {byte_size} bytes for tensor `{name}`"))?;
        Ok((info, buf))
    }

    /// Returns a count of tensors grouped by `GgmlType` for inspection/debugging.
    pub fn dtype_histogram(&self) -> Vec<(String, usize)> {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for t in self.tensors.values() {
            *counts.entry(format!("{:?}", t.dtype)).or_insert(0) += 1;
        }
        let mut out: Vec<_> = counts.into_iter().collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }
}

fn align_up(offset: u64, alignment: u64) -> u64 {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

fn read_u8(r: &mut impl Read) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16(r: &mut impl Read) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string(r: &mut impl Read) -> Result<String> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_metadata_value(r: &mut impl Read, val_type: u32) -> Result<MetadataValue> {
    Ok(match val_type {
        0 => MetadataValue::U8(read_u8(r)?),
        1 => MetadataValue::I8(read_u8(r)? as i8),
        2 => MetadataValue::U16(read_u16(r)?),
        3 => MetadataValue::I16(read_u16(r)? as i16),
        4 => MetadataValue::U32(read_u32(r)?),
        5 => MetadataValue::I32(read_u32(r)? as i32),
        6 => MetadataValue::F32(f32::from_bits(read_u32(r)?)),
        7 => MetadataValue::Bool(read_u8(r)? != 0),
        8 => MetadataValue::String(read_gguf_string(r)?),
        9 => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)? as usize;
            let mut items = Vec::with_capacity(len.min(1_048_576));
            for _ in 0..len {
                items.push(read_metadata_value(r, elem_type)?);
            }
            MetadataValue::Array(items)
        }
        10 => MetadataValue::U64(read_u64(r)?),
        11 => MetadataValue::I64(read_u64(r)? as i64),
        12 => MetadataValue::F64(f64::from_bits(read_u64(r)?)),
        other => bail!("Unknown GGUF metadata value type id={other}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_block_sizes_exact() -> Result<()> {
        assert_eq!(GgmlType::Q4_0.tensor_byte_size(256)?, 144);
        assert_eq!(GgmlType::Q8_0.tensor_byte_size(256)?, 272);
        assert_eq!(GgmlType::Q4K.tensor_byte_size(256)?, 144);
        assert_eq!(GgmlType::Q5K.tensor_byte_size(256)?, 176);
        assert_eq!(GgmlType::Q6K.tensor_byte_size(256)?, 210);
        assert_eq!(GgmlType::F16.tensor_byte_size(256)?, 512);
        assert_eq!(GgmlType::F32.tensor_byte_size(256)?, 1024);
        Ok(())
    }
}
