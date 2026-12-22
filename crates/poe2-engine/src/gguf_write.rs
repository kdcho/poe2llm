//! Pure-Rust GGUF v3 binary writer.
//!
//! Exports a freshly trained `TrainableTransformer` + `TrainedBpe` directly into a standard
//! 32-byte-aligned Llama GGUF v3 file (`F32` or `BF16` weights) that loads natively in
//! `GgufModel::load`, `poe2-cli generate`, `poe2-cli chat`, and `poe2-cli eval`.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};

use crate::TransformerConfig;
use crate::bpe_train::TrainedBpe;
use crate::gguf::{GgmlType, MetadataValue};
use crate::train::TrainableTransformer;

const GGUF_ALIGNMENT: u64 = 32;

pub struct GgufExportTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    pub bytes: Vec<u8>,
}

/// Converts FP32 slice to round-to-nearest-even BF16 little-endian bytes.
pub fn f32_slice_to_bf16_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &x in data {
        let bits = x.to_bits();
        let bf16: u16 = if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            ((bits >> 16) | 0x0040) as u16
        } else {
            let lsb = (bits >> 16) & 1;
            let bias = 0x7FFF + lsb;
            ((bits.wrapping_add(bias)) >> 16) as u16
        };
        out.extend_from_slice(&bf16.to_le_bytes());
    }
    out
}

pub fn f32_slice_to_f32_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &x in data {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Exports a `TrainableTransformer` directly from GPU VRAM into a standard GGUF v3 file.
///
/// 1D RMSNorm weights are always written as `F32`; 2D linear & embedding matrices are written
/// as `matrix_dtype` (`GgmlType::F32` or `GgmlType::BF16`).
pub fn export_trained_gguf(
    model: &TrainableTransformer,
    bpe: &TrainedBpe,
    model_name: &str,
    matrix_dtype: GgmlType,
    path: impl AsRef<Path>,
) -> Result<()> {
    let mut tensors = Vec::new();
    for p in model.all_params() {
        let host = model.gpu.stream.clone_dtoh(&p.w)?;
        let is_2d = p.dims_ggml.len() >= 2;
        let (dtype, bytes) = if is_2d && matrix_dtype == GgmlType::BF16 {
            (GgmlType::BF16, f32_slice_to_bf16_bytes(&host))
        } else {
            (GgmlType::F32, f32_slice_to_f32_bytes(&host))
        };
        tensors.push(GgufExportTensor {
            name: p.name.clone(),
            dims: p.dims_ggml.clone(),
            dtype,
            bytes,
        });
    }

    write_llama_gguf(path, model_name, &model.cfg, bpe, &tensors)
}

/// Writes a complete 32-byte-aligned Llama GGUF v3 file with embedded GPT-2 BPE metadata.
pub fn write_llama_gguf(
    path: impl AsRef<Path>,
    model_name: &str,
    cfg: &TransformerConfig,
    bpe: &TrainedBpe,
    tensors: &[GgufExportTensor],
) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let mut kv: Vec<(&str, MetadataValue)> = vec![
        ("general.architecture", MetadataValue::String("llama".into())),
        ("general.name", MetadataValue::String(model_name.into())),
        ("general.alignment", MetadataValue::U32(GGUF_ALIGNMENT as u32)),
        ("llama.context_length", MetadataValue::U32(cfg.max_position_embeddings as u32)),
        ("llama.embedding_length", MetadataValue::U32(cfg.hidden_size as u32)),
        ("llama.block_count", MetadataValue::U32(cfg.num_hidden_layers as u32)),
        ("llama.feed_forward_length", MetadataValue::U32(cfg.intermediate_size as u32)),
        ("llama.attention.head_count", MetadataValue::U32(cfg.num_attention_heads as u32)),
        ("llama.attention.head_count_kv", MetadataValue::U32(cfg.num_key_value_heads as u32)),
        ("llama.attention.key_length", MetadataValue::U32(cfg.head_dim as u32)),
        ("llama.rope.dimension_count", MetadataValue::U32(cfg.rope_dim as u32)),
        ("llama.rope.freq_base", MetadataValue::F32(cfg.rope_theta)),
        ("llama.attention.layer_norm_rms_epsilon", MetadataValue::F32(cfg.rms_norm_eps)),
        ("tokenizer.ggml.model", MetadataValue::String("gpt2".into())),
        (
            "tokenizer.ggml.tokens",
            MetadataValue::Array(
                bpe.vocab
                    .iter()
                    .map(|s| MetadataValue::String(s.clone()))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges",
            MetadataValue::Array(
                bpe.merges
                    .iter()
                    .map(|s| MetadataValue::String(s.clone()))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.token_type",
            MetadataValue::Array(
                bpe.token_types
                    .iter()
                    .map(|&t| MetadataValue::I32(t))
                    .collect(),
            ),
        ),
        ("tokenizer.ggml.bos_token_id", MetadataValue::U32(bpe.bos_token_id)),
        ("tokenizer.ggml.eos_token_id", MetadataValue::U32(bpe.eos_token_id)),
        ("tokenizer.ggml.add_bos_token", MetadataValue::Bool(false)),
    ];
    if cfg.use_qk_norm {
        kv.push(("llama.use_qk_norm", MetadataValue::Bool(true)));
    }
    if cfg.use_value_residual {
        kv.push(("llama.use_value_residual", MetadataValue::Bool(true)));
    }

    // Pre-compute relative aligned tensor offsets
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur_off = 0u64;
    for t in tensors {
        cur_off = align_up(cur_off, GGUF_ALIGNMENT);
        offsets.push(cur_off);
        cur_off += t.bytes.len() as u64;
    }

    let file = File::create(path)
        .with_context(|| format!("Failed to create GGUF file {}", path.display()))?;
    let mut w = CountingWriter::new(BufWriter::with_capacity(4 << 20, file));

    // Header
    w.write_all(b"GGUF")?;
    w.write_all(&3u32.to_le_bytes())?; // GGUF v3
    w.write_all(&(tensors.len() as u64).to_le_bytes())?;
    w.write_all(&(kv.len() as u64).to_le_bytes())?;

    // Metadata KV pairs
    for (key, val) in &kv {
        write_gguf_string(&mut w, key)?;
        write_metadata_value(&mut w, val)?;
    }

    // Tensor descriptors
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        write_gguf_string(&mut w, &t.name)?;
        w.write_all(&(t.dims.len() as u32).to_le_bytes())?;
        for &d in &t.dims {
            w.write_all(&d.to_le_bytes())?;
        }
        let dtype_id: u32 = match t.dtype {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::BF16 => 30,
            other => anyhow::bail!("Unsupported GGUF export dtype {other:?}"),
        };
        w.write_all(&dtype_id.to_le_bytes())?;
        w.write_all(&off.to_le_bytes())?;
    }

    // Pad header to 32-byte alignment before tensor data section
    let data_start = align_up(w.written, GGUF_ALIGNMENT);
    let header_pad = (data_start - w.written) as usize;
    write_zeros(&mut w, header_pad)?;

    // Tensor payloads with relative alignment matching `offsets`
    for (t, &rel_off) in tensors.iter().zip(offsets.iter()) {
        let target_pos = data_start + rel_off;
        if target_pos > w.written {
            let pad = (target_pos - w.written) as usize;
            write_zeros(&mut w, pad)?;
        }
        w.write_all(&t.bytes)?;
    }

    w.flush()?;
    Ok(())
}

struct CountingWriter<W: Write> {
    inner: W,
    written: u64,
}

impl<W: Write> CountingWriter<W> {
    fn new(inner: W) -> Self {
        Self { inner, written: 0 }
    }
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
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

fn write_zeros(w: &mut impl Write, count: usize) -> Result<()> {
    const ZEROS: [u8; 64] = [0u8; 64];
    let mut rem = count;
    while rem > 0 {
        let step = rem.min(ZEROS.len());
        w.write_all(&ZEROS[..step])?;
        rem -= step;
    }
    Ok(())
}

fn write_gguf_string(w: &mut impl Write, s: &str) -> Result<()> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u64).to_le_bytes())?;
    w.write_all(b)?;
    Ok(())
}

fn write_metadata_value(w: &mut impl Write, val: &MetadataValue) -> Result<()> {
    match val {
        MetadataValue::U8(v) => {
            w.write_all(&0u32.to_le_bytes())?;
            w.write_all(&[*v])?;
        }
        MetadataValue::I8(v) => {
            w.write_all(&1u32.to_le_bytes())?;
            w.write_all(&[*v as u8])?;
        }
        MetadataValue::U16(v) => {
            w.write_all(&2u32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::I16(v) => {
            w.write_all(&3u32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::U32(v) => {
            w.write_all(&4u32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::I32(v) => {
            w.write_all(&5u32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::F32(v) => {
            w.write_all(&6u32.to_le_bytes())?;
            w.write_all(&v.to_bits().to_le_bytes())?;
        }
        MetadataValue::Bool(v) => {
            w.write_all(&7u32.to_le_bytes())?;
            w.write_all(&[u8::from(*v)])?;
        }
        MetadataValue::String(s) => {
            w.write_all(&8u32.to_le_bytes())?;
            write_gguf_string(w, s)?;
        }
        MetadataValue::Array(items) => {
            w.write_all(&9u32.to_le_bytes())?;
            let elem_type = match items.first() {
                Some(MetadataValue::String(_)) | None => 8u32,
                Some(MetadataValue::I32(_)) => 5u32,
                Some(MetadataValue::U32(_)) => 4u32,
                Some(MetadataValue::F32(_)) => 6u32,
                _ => anyhow::bail!("Unsupported GGUF array element type"),
            };
            w.write_all(&elem_type.to_le_bytes())?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for item in items {
                write_metadata_payload_only(w, item)?;
            }
        }
        MetadataValue::U64(v) => {
            w.write_all(&10u32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::I64(v) => {
            w.write_all(&11u32.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        MetadataValue::F64(v) => {
            w.write_all(&12u32.to_le_bytes())?;
            w.write_all(&v.to_bits().to_le_bytes())?;
        }
    }
    Ok(())
}

fn write_metadata_payload_only(w: &mut impl Write, val: &MetadataValue) -> Result<()> {
    match val {
        MetadataValue::String(s) => write_gguf_string(w, s),
        MetadataValue::I32(v) => Ok(w.write_all(&v.to_le_bytes())?),
        MetadataValue::U32(v) => Ok(w.write_all(&v.to_le_bytes())?),
        MetadataValue::F32(v) => Ok(w.write_all(&v.to_bits().to_le_bytes())?),
        _ => anyhow::bail!("Unsupported array payload value"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe_train::train_byte_bpe;
    use crate::gguf::{GgufFile, ModelArch, RopeType};
    use crate::tokenizer::Tokenizer;

    #[test]
    fn gguf_v3_write_and_parse_roundtrip() -> Result<()> {
        let (bpe, _) = train_byte_bpe(["Path of Exile 2 Spirit reservation test."], 320, 2)?;
        let cfg = TransformerConfig {
            vocab_size: 320,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            rope_dim: 8,
            max_position_embeddings: 256,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            deltanet: None,
            use_qk_norm: false,
            use_value_residual: false,
        };
        let emb_vals: Vec<f32> = (0..320 * 32).map(|i| (i as f32) * 0.001).collect();
        let norm_vals = vec![1.0f32; 32];
        let tensors = vec![
            GgufExportTensor {
                name: "token_embd.weight".into(),
                dims: vec![32, 320],
                dtype: GgmlType::BF16,
                bytes: f32_slice_to_bf16_bytes(&emb_vals),
            },
            GgufExportTensor {
                name: "output_norm.weight".into(),
                dims: vec![32],
                dtype: GgmlType::F32,
                bytes: f32_slice_to_f32_bytes(&norm_vals),
            },
        ];

        let tmp = std::env::temp_dir().join("poe2llm_test_roundtrip.gguf");
        write_llama_gguf(&tmp, "poe2-test", &cfg, &bpe, &tensors)?;

        let parsed = GgufFile::open(&tmp)?;
        let (arch, rope, parsed_cfg) = parsed.transformer_config()?;
        assert_eq!(arch, ModelArch::Llama);
        assert_eq!(rope, RopeType::Interleaved);
        assert_eq!(parsed_cfg.vocab_size, 320);
        assert_eq!(parsed_cfg.hidden_size, 32);
        assert_eq!(parsed_cfg.num_key_value_heads, 2);

        let tok = Tokenizer::from_gguf(&parsed)?;
        let ids = tok.encode("Path of Exile 2", false);
        assert_eq!(tok.decode(&ids, true), "Path of Exile 2");

        let mut f = File::open(&tmp)?;
        let (info, raw) = parsed.read_tensor_bytes(&mut f, "token_embd.weight")?;
        assert_eq!(info.dtype, GgmlType::BF16);
        assert_eq!(raw.len(), 320 * 32 * 2);

        let _ = std::fs::remove_file(&tmp);
        Ok(())
    }
}
