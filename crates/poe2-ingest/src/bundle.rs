//! Pure-Rust Path of Exile 2 `Bundles2` parser & Oodle block decompressor (`oozextract`).
//!
//! Decodes `Bundles2/_.index.bin`, reconstructs logical asset paths from compressed
//! `path_rep` bytecodes, hashes them with MurmurHash64A (seed `0x1337b33f`), and extracts
//! requested files (such as `data/*.datc64`) directly from their `.bundle.bin` archives.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use oozextract::Extractor;

use crate::ggpk::GgpkReader;

const MURMUR64A_SEED: u64 = 0x1337_b33f;

#[derive(Debug, Clone)]
pub struct BundleInfo {
    pub name: String,
    pub uncompressed_size: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct FileEntry {
    pub hash: u64,
    pub bundle_index: u32,
    pub file_offset: u32,
    pub file_size: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct PathRepEntry {
    pub hash: u64,
    pub payload_offset: u32,
    pub payload_size: u32,
    pub payload_recursive_size: u32,
}

pub struct BundleIndex {
    pub bundles: Vec<BundleInfo>,
    pub files_by_hash: HashMap<u64, FileEntry>,
    pub path_reps: Vec<PathRepEntry>,
    pub path_payload: Vec<u8>,
}

impl BundleIndex {
    /// Decompresses and parses `Bundles2/_.index.bin` from raw bundle bytes.
    pub fn parse_index_bundle(raw_index_bundle: &[u8]) -> Result<Self> {
        let data = decompress_bundle(raw_index_bundle)
            .context("Failed to Oodle-decompress Bundles2/_.index.bin")?;

        let mut cur = ByteCursor::new(&data);

        let bundle_count = cur.read_u32()? as usize;
        let mut bundles = Vec::with_capacity(bundle_count);
        for _ in 0..bundle_count {
            let name_len = cur.read_u32()? as usize;
            let name_bytes = cur.read_slice(name_len)?;
            let name = String::from_utf8(name_bytes.to_vec())
                .context("Invalid UTF-8 bundle name in _.index.bin")?;
            let uncompressed_size = cur.read_u32()?;
            bundles.push(BundleInfo {
                name,
                uncompressed_size,
            });
        }

        let file_count = cur.read_u32()? as usize;
        let mut files_by_hash = HashMap::with_capacity(file_count);
        for _ in 0..file_count {
            let hash = cur.read_u64()?;
            let bundle_index = cur.read_u32()?;
            let file_offset = cur.read_u32()?;
            let file_size = cur.read_u32()?;
            files_by_hash.insert(
                hash,
                FileEntry {
                    hash,
                    bundle_index,
                    file_offset,
                    file_size,
                },
            );
        }

        let path_rep_count = cur.read_u32()? as usize;
        let mut path_reps = Vec::with_capacity(path_rep_count);
        for _ in 0..path_rep_count {
            let hash = cur.read_u64()?;
            let payload_offset = cur.read_u32()?;
            let payload_size = cur.read_u32()?;
            let payload_recursive_size = cur.read_u32()?;
            path_reps.push(PathRepEntry {
                hash,
                payload_offset,
                payload_size,
                payload_recursive_size,
            });
        }

        let remaining = cur.remaining();
        let path_payload = if remaining.is_empty() {
            Vec::new()
        } else {
            decompress_bundle(remaining)
                .context("Failed to decompress nested path_rep bundle in _.index.bin")?
        };

        Ok(Self {
            bundles,
            files_by_hash,
            path_reps,
            path_payload,
        })
    }

    /// Reconstructs all paths whose lowercase string matches `predicate`.
    pub fn list_paths<F>(&self, mut predicate: F) -> Result<Vec<String>>
    where
        F: FnMut(&str) -> bool,
    {
        let mut out = Vec::new();
        for rep in &self.path_reps {
            let start = rep.payload_offset as usize;
            let end = start.saturating_add(rep.payload_size as usize);
            if end > self.path_payload.len() {
                continue;
            }
            decode_path_rep_slice(&self.path_payload[start..end], |path| {
                if predicate(path) {
                    out.push(path.to_string());
                }
            })?;
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// Looks up a logical asset path (e.g. `"data/baseitemtypes.datc64"`) via MurmurHash64A.
    pub fn lookup_file(&self, logical_path: &str) -> Option<FileEntry> {
        let lower = logical_path.trim_start_matches('/').to_ascii_lowercase();
        let hash = murmurhash64a(lower.as_bytes(), MURMUR64A_SEED);
        self.files_by_hash.get(&hash).copied()
    }

    /// Extracts a logical file from `Content.ggpk` (caching decompressed bundles in `bundle_cache`).
    pub fn extract_file(
        &self,
        ggpk: &mut GgpkReader,
        logical_path: &str,
        bundle_cache: &mut HashMap<u32, Vec<u8>>,
    ) -> Result<Vec<u8>> {
        let entry = self
            .lookup_file(logical_path)
            .with_context(|| format!("File not found in Bundles2 index: {logical_path}"))?;

        let bundle_info = self.bundles.get(entry.bundle_index as usize).with_context(|| {
            format!(
                "Invalid bundle_index {} for {logical_path}",
                entry.bundle_index
            )
        })?;

        if !bundle_cache.contains_key(&entry.bundle_index) {
            let ggpk_bundle_path = format!("Bundles2/{}.bundle.bin", bundle_info.name);
            let raw_bundle = ggpk
                .read_file_bytes(&ggpk_bundle_path)
                .with_context(|| format!("Failed to read {ggpk_bundle_path} from Content.ggpk"))?;
            let decompressed = decompress_bundle(&raw_bundle)
                .with_context(|| format!("Failed to decompress {ggpk_bundle_path}"))?;
            bundle_cache.insert(entry.bundle_index, decompressed);
        }

        let bundle_bytes = &bundle_cache[&entry.bundle_index];
        let start = entry.file_offset as usize;
        let end = start + entry.file_size as usize;
        if end > bundle_bytes.len() {
            bail!(
                "File slice out of bounds for {logical_path}: {start}..{end} > {}",
                bundle_bytes.len()
            );
        }
        Ok(bundle_bytes[start..end].to_vec())
    }
}

/// Decompresses a GGG `.bundle.bin` (or `_.index.bin`) buffer using pure-Rust `oozextract`.
pub fn decompress_bundle(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() < 0x3C {
        bail!("Bundle too small ({} bytes < 60-byte header)", raw.len());
    }
    let mut cur = ByteCursor::new(raw);

    let uncompressed_size_u32 = cur.read_u32()?;
    let _total_payload_size_u32 = cur.read_u32()?;
    let head_payload_size = cur.read_u32()? as usize;

    let head_start = cur.pos;
    let _first_file_encode = cur.read_u32()?;
    let _unk10 = cur.read_u32()?;
    let uncompressed_size = cur.read_u64()? as usize;
    let _total_payload_size = cur.read_u64()? as usize;
    let block_count = cur.read_u32()? as usize;
    let block_granularity = cur.read_u32()? as usize;
    // 4 reserved u32s
    for _ in 0..4 {
        let _ = cur.read_u32()?;
    }

    let mut block_sizes = Vec::with_capacity(block_count);
    for _ in 0..block_count {
        block_sizes.push(cur.read_u32()? as usize);
    }

    let expected_data_start = head_start + head_payload_size;
    if expected_data_start > cur.pos && expected_data_start <= raw.len() {
        cur.pos = expected_data_start;
    }

    let final_uncompressed_size = if uncompressed_size > 0 {
        uncompressed_size
    } else {
        uncompressed_size_u32 as usize
    };

    let mut out = Vec::with_capacity(final_uncompressed_size);
    let mut extractor = Extractor::new();

    for (i, &comp_size) in block_sizes.iter().enumerate() {
        let comp_slice = cur
            .read_slice(comp_size)
            .with_context(|| format!("Truncated compressed block {i}/{block_count}"))?;

        let remaining = final_uncompressed_size.saturating_sub(out.len());
        let block_uncomp = if i + 1 == block_count {
            remaining
        } else {
            block_granularity.min(remaining)
        };

        // Oodle decompressors can look slightly past block end; over-allocate scratch output safely.
        let mut block_out = vec![0u8; block_uncomp];
        extractor
            .read_from_slice(comp_slice, &mut block_out)
            .map_err(|e| {
                anyhow::anyhow!(
                    "Oodle decompression failed at block {i}/{block_count} (comp={comp_size}, uncomp={block_uncomp}): {e:?}"
                )
            })?;
        out.extend_from_slice(&block_out);
    }

    Ok(out)
}

fn decode_path_rep_slice<F>(slice: &[u8], mut on_path: F) -> Result<()>
where
    F: FnMut(&str),
{
    let mut pos = 0usize;
    let mut base_phase = false;
    let mut bases: Vec<String> = Vec::new();

    while pos + 4 <= slice.len() {
        let cmd = u32::from_le_bytes(slice[pos..pos + 4].try_into().unwrap());
        pos += 4;

        if cmd == 0 {
            base_phase = !base_phase;
            if base_phase {
                bases.clear();
            }
            continue;
        }

        let str_start = pos;
        while pos < slice.len() && slice[pos] != 0 {
            pos += 1;
        }
        let piece = std::str::from_utf8(&slice[str_start..pos]).unwrap_or("");
        if pos < slice.len() && slice[pos] == 0 {
            pos += 1;
        }

        let idx = (cmd - 1) as usize;
        let combined = if idx < bases.len() {
            let mut s = String::with_capacity(bases[idx].len() + piece.len());
            s.push_str(&bases[idx]);
            s.push_str(piece);
            s
        } else {
            piece.to_string()
        };

        if base_phase {
            bases.push(combined);
        } else {
            on_path(&combined);
        }
    }

    Ok(())
}

/// Standard MurmurHash64A (used by Path of Exile 3.21.2+ / Path of Exile 2 with seed `0x1337b33f`).
pub fn murmurhash64a(data: &[u8], seed: u64) -> u64 {
    const M: u64 = 0xc6a4_a793_5bd1_e995;
    const R: u32 = 47;

    let mut h = seed ^ ((data.len() as u64).wrapping_mul(M));

    let chunks = data.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        let mut k = u64::from_le_bytes(chunk.try_into().unwrap());
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);
        h ^= k;
        h = h.wrapping_mul(M);
    }

    if !rem.is_empty() {
        for (i, &b) in rem.iter().enumerate() {
            h ^= (b as u64) << (i * 8);
        }
        h = h.wrapping_mul(M);
    }

    h ^= h >> R;
    h = h.wrapping_mul(M);
    h ^= h >> R;
    h
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .context("ByteCursor overflow")?;
        if end > self.data.len() {
            bail!(
                "Unexpected EOF: needed {len} bytes at {}, len={}",
                self.pos,
                self.data.len()
            );
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let s = self.read_slice(4)?;
        Ok(u32::from_le_bytes(s.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let s = self.read_slice(8)?;
        Ok(u64::from_le_bytes(s.try_into().unwrap()))
    }

    fn remaining(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_rep_two_phase_decode() -> Result<()> {
        // Base phase: cmd=0, cmd=1 "data/", cmd=2 "balance/", cmd=0 (emit), cmd=2 "mods.datc64", cmd=3 "skills.datc64"
        let mut buf = Vec::new();
        buf.extend_from_slice(&0u32.to_le_bytes()); // enter base phase
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(b"data/\0");
        buf.extend_from_slice(&2u32.to_le_bytes()); // idx 1 -> not in bases yet? Wait: cmd=1 -> bases[0]="data/", next cmd=1 appends to bases[0]!
        buf.extend_from_slice(b"balance/\0");
        // Actually test valid 1-based reference to bases[0]:
        let mut buf2 = Vec::new();
        buf2.extend_from_slice(&0u32.to_le_bytes());
        buf2.extend_from_slice(&1u32.to_le_bytes());
        buf2.extend_from_slice(b"data/\0");
        buf2.extend_from_slice(&1u32.to_le_bytes());
        buf2.extend_from_slice(b"balance/\0");
        buf2.extend_from_slice(&0u32.to_le_bytes()); // switch to emit phase
        buf2.extend_from_slice(&1u32.to_le_bytes());
        buf2.extend_from_slice(b"mods.datc64\0");
        buf2.extend_from_slice(&2u32.to_le_bytes());
        buf2.extend_from_slice(b"skills.datc64\0");

        let mut paths = Vec::new();
        decode_path_rep_slice(&buf2, |p| paths.push(p.to_string()))?;
        assert_eq!(paths, vec!["data/mods.datc64", "data/balance/skills.datc64"]);
        Ok(())
    }
}
