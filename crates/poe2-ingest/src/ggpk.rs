//! Streaming, strictly read-only reader for Path of Exile 2 standalone `Content.ggpk`.
//!
//! Operates purely via `Seek` + `Read` so a ~240 GB `Content.ggpk` uses negligible RAM.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, bail};

#[derive(Debug, Clone)]
pub struct GgpkDirEntry {
    pub name_hash: u32,
    pub offset: u64,
}

#[derive(Debug, Clone)]
pub enum GgpkRecord {
    Dir {
        name: String,
        entries: Vec<GgpkDirEntry>,
    },
    File {
        name: String,
        data_offset: u64,
        data_len: u64,
    },
    Free,
}

pub struct GgpkReader {
    file: File,
    root_dir_offset: u64,
    pub version: u32,
}

impl GgpkReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut file = File::open(path)
            .with_context(|| format!("Failed to open Content.ggpk at {}", path.display()))?;

        file.seek(SeekFrom::Start(0))?;
        let length = read_u32_le(&mut file)?;
        let mut tag = [0u8; 4];
        file.read_exact(&mut tag)?;
        if &tag != b"GGPK" {
            bail!("Invalid GGPK header magic: {:?}", tag);
        }
        let version = read_u32_le(&mut file)?;
        if length < 12 || !(length - 12).is_multiple_of(8) {
            bail!("Unexpected GGPK root record length: {length}");
        }
        let child_count = ((length - 12) / 8) as usize;
        let mut child_offsets = Vec::with_capacity(child_count);
        for _ in 0..child_count {
            child_offsets.push(read_u64_le(&mut file)?);
        }

        let mut root_dir_offset = None;
        for off in child_offsets {
            file.seek(SeekFrom::Start(off))?;
            let _rec_len = read_u32_le(&mut file)?;
            let mut rec_tag = [0u8; 4];
            file.read_exact(&mut rec_tag)?;
            if &rec_tag == b"PDIR" {
                root_dir_offset = Some(off);
                break;
            }
        }

        let root_dir_offset =
            root_dir_offset.context("Could not find root PDIR record in Content.ggpk")?;

        Ok(Self {
            file,
            root_dir_offset,
            version,
        })
    }

    pub fn read_record_header(&mut self, offset: u64) -> Result<GgpkRecord> {
        self.file.seek(SeekFrom::Start(offset))?;
        let length = read_u32_le(&mut self.file)?;
        let mut tag = [0u8; 4];
        self.file.read_exact(&mut tag)?;

        match &tag {
            b"PDIR" => {
                let name_len = read_u32_le(&mut self.file)? as usize;
                let total_entries = read_u32_le(&mut self.file)? as usize;
                // Skip 32-byte SHA256
                self.file.seek(SeekFrom::Current(32))?;
                let name = read_utf16_name(&mut self.file, name_len)?;
                let mut entries = Vec::with_capacity(total_entries);
                for _ in 0..total_entries {
                    let name_hash = read_u32_le(&mut self.file)?;
                    let child_off = read_u64_le(&mut self.file)?;
                    entries.push(GgpkDirEntry {
                        name_hash,
                        offset: child_off,
                    });
                }
                Ok(GgpkRecord::Dir { name, entries })
            }
            b"FILE" => {
                let name_len = read_u32_le(&mut self.file)? as usize;
                // Skip 32-byte SHA256
                self.file.seek(SeekFrom::Current(32))?;
                let name = read_utf16_name(&mut self.file, name_len)?;
                let header_bytes = 4 + 4 + 4 + 32 + (name_len * 2);
                if (length as usize) < header_bytes {
                    bail!(
                        "Corrupt FILE record at offset {offset}: length {length} < header {header_bytes}"
                    );
                }
                let data_offset = offset + header_bytes as u64;
                let data_len = (length as usize - header_bytes) as u64;
                Ok(GgpkRecord::File {
                    name,
                    data_offset,
                    data_len,
                })
            }
            b"FREE" => Ok(GgpkRecord::Free),
            other => bail!("Unknown GGPK record tag {:?} at offset {offset}", other),
        }
    }

    /// Resolves a slash-separated path inside the GGPK (case-insensitive),
    /// e.g. `"Bundles2/_.index.bin"`.
    pub fn find_path(&mut self, path: &str) -> Result<Option<GgpkRecord>> {
        let parts: Vec<&str> = path
            .split(['/', '\\'])
            .filter(|p| !p.is_empty())
            .collect();
        let mut current = self.read_record_header(self.root_dir_offset)?;
        if parts.is_empty() {
            return Ok(Some(current));
        }

        for segment in parts {
            let entries = match current {
                GgpkRecord::Dir { entries, .. } => entries,
                _ => return Ok(None),
            };

            let mut found = None;
            for entry in entries {
                let rec = self.read_record_header(entry.offset)?;
                let rec_name = match &rec {
                    GgpkRecord::Dir { name, .. } => name.as_str(),
                    GgpkRecord::File { name, .. } => name.as_str(),
                    GgpkRecord::Free => continue,
                };
                if rec_name.eq_ignore_ascii_case(segment) {
                    found = Some(rec);
                    break;
                }
            }

            match found {
                Some(rec) => current = rec,
                None => return Ok(None),
            }
        }

        Ok(Some(current))
    }

    /// Reads the entire byte payload of a GGPK `FILE` record.
    pub fn read_file_bytes(&mut self, path: &str) -> Result<Vec<u8>> {
        let rec = self
            .find_path(path)?
            .with_context(|| format!("Path not found in Content.ggpk: {path}"))?;
        match rec {
            GgpkRecord::File {
                data_offset,
                data_len,
                ..
            } => {
                let mut buf = vec![0u8; data_len as usize];
                self.file.seek(SeekFrom::Start(data_offset))?;
                self.file.read_exact(&mut buf)?;
                Ok(buf)
            }
            _ => bail!("GGPK path is not a file: {path}"),
        }
    }

    /// Lists top-level entries inside a GGPK directory path (pass `""` for root).
    pub fn list_dir(&mut self, path: &str) -> Result<Vec<String>> {
        let rec = self
            .find_path(path)?
            .with_context(|| format!("Directory not found in Content.ggpk: {path}"))?;
        let entries = match rec {
            GgpkRecord::Dir { entries, .. } => entries,
            _ => bail!("GGPK path is not a directory: {path}"),
        };
        let mut names = Vec::with_capacity(entries.len());
        for entry in entries {
            match self.read_record_header(entry.offset)? {
                GgpkRecord::Dir { name, .. } => names.push(format!("{name}/")),
                GgpkRecord::File { name, .. } => names.push(name),
                GgpkRecord::Free => {}
            }
        }
        names.sort();
        Ok(names)
    }
}

fn read_u32_le(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_utf16_name(r: &mut impl Read, utf16_units: usize) -> Result<String> {
    let mut raw = vec![0u8; utf16_units * 2];
    r.read_exact(&mut raw)?;
    let mut units: Vec<u16> = raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    while units.last() == Some(&0) {
        units.pop();
    }
    String::from_utf16(&units).context("Invalid UTF-16LE name in GGPK record")
}
