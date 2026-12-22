//! Schema-driven Path of Exile 2 `.datc64` binary table decoder.
//!
//! Consumes `schema.min.json` from `poe-tool-dev/dat-schema` (filtering `validFor & 2 != 0`
//! for Path of Exile 2) and verifies row widths against each `.datc64` file's `0xBB * 8`
//! variable-data boundary before decoding rows to JSON & `DatRowRecord`s.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use poe2_kb::DatRowRecord;
use serde::Deserialize;
use serde_json::{Map, Value};

const VAR_DATA_MAGIC: [u8; 8] = [0xBB; 8];
const NULL_ROW_64: u64 = 0xFEFE_FEFE_FEFE_FEFE;
const POE2_VALID_FOR_MASK: u32 = 2;

pub const DEFAULT_SCHEMA_URL: &str =
    "https://github.com/poe-tool-dev/dat-schema/releases/download/latest/schema.min.json";

#[derive(Debug, Clone, Deserialize)]
pub struct SchemaFile {
    pub version: Option<u32>,
    #[serde(rename = "createdAt")]
    pub created_at: Option<u64>,
    pub tables: Vec<TableSchema>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TableSchema {
    pub name: String,
    #[serde(rename = "validFor")]
    pub valid_for: u32,
    pub columns: Vec<ColumnSchema>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ColumnSchema {
    pub name: Option<String>,
    pub array: bool,
    #[serde(rename = "type")]
    pub col_type: String,
    #[serde(default)]
    pub interval: bool,
    pub references: Option<ColumnReference>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ColumnReference {
    pub table: String,
}

pub struct Poe2Schema {
    tables_by_lower: HashMap<String, TableSchema>,
}

impl Poe2Schema {
    pub fn load_or_download(cache_path: impl AsRef<Path>) -> Result<Self> {
        let cache_path = cache_path.as_ref();
        if !cache_path.exists() {
            if let Some(parent) = cache_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            tracing::info!("Downloading dat-schema from {DEFAULT_SCHEMA_URL}...");
            let client = reqwest::blocking::Client::builder()
                .user_agent("poe2llm/0.1 (local PoE2 research tool)")
                .build()?;
            let bytes = client
                .get(DEFAULT_SCHEMA_URL)
                .send()?
                .error_for_status()?
                .bytes()?;
            std::fs::write(cache_path, &bytes)?;
        }

        let raw = std::fs::read_to_string(cache_path)
            .with_context(|| format!("Failed to read schema file {}", cache_path.display()))?;
        let parsed: SchemaFile =
            serde_json::from_str(&raw).context("Failed to deserialize schema.min.json")?;

        let mut tables_by_lower: HashMap<String, TableSchema> = HashMap::new();
        for table in parsed.tables {
            if (table.valid_for & POE2_VALID_FOR_MASK) != 0 {
                // Prefer exact PoE2-only (validFor == 2) over shared (validFor == 3) if duplicated.
                let key = table.name.to_ascii_lowercase();
                let replace = match tables_by_lower.get(&key) {
                    None => true,
                    Some(existing) => existing.valid_for != POE2_VALID_FOR_MASK && table.valid_for == POE2_VALID_FOR_MASK,
                };
                if replace {
                    tables_by_lower.insert(key, table);
                }
            }
        }

        Ok(Self { tables_by_lower })
    }

    pub fn get_table(&self, name: &str) -> Option<&TableSchema> {
        self.tables_by_lower.get(&name.to_ascii_lowercase())
    }

    pub fn table_count(&self) -> usize {
        self.tables_by_lower.len()
    }
}

impl ColumnSchema {
    pub fn fixed_byte_size(&self) -> usize {
        if self.array {
            return 16; // (count: u64, offset: u64)
        }
        let scalar = scalar_byte_size(&self.col_type);
        if self.interval { scalar * 2 } else { scalar }
    }
}

fn scalar_byte_size(col_type: &str) -> usize {
    match col_type {
        "bool" => 1,
        "i16" | "u16" => 2,
        "i32" | "u32" | "f32" | "enumrow" => 4,
        "i64" | "u64" | "string" | "row" => 8,
        "foreignrow" => 16,
        _ => 8,
    }
}

impl TableSchema {
    pub fn expected_row_width(&self) -> usize {
        self.columns.iter().map(ColumnSchema::fixed_byte_size).sum()
    }
}

#[derive(Debug)]
pub struct DecodedTable {
    pub table_name: String,
    pub row_count: usize,
    pub actual_row_width: usize,
    pub schema_row_width: usize,
    pub records: Vec<DatRowRecord>,
    pub rows_json: Vec<Map<String, Value>>,
}

/// Decodes a `.datc64` file into structured `DatRowRecord`s using its `TableSchema`.
/// If the live game table is slightly wider than the cached schema (common right after a PoE2 patch),
/// decodes all known prefix columns safely using the file's actual `row_width`.
pub fn decode_datc64(
    patch_id: &str,
    schema: &TableSchema,
    bytes: &[u8],
    max_rows: Option<usize>,
) -> Result<DecodedTable> {
    if bytes.len() < 12 {
        bail!("datc64 file {} too small ({} bytes)", schema.name, bytes.len());
    }
    let row_count = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let schema_row_width = schema.expected_row_width();

    let var_data_start = find_var_data_start(bytes, row_count, schema_row_width)
        .with_context(|| format!("Could not locate 0xBB*8 boundary in {}.datc64", schema.name))?;

    let actual_row_width = if row_count > 0 {
        (var_data_start - 4) / row_count
    } else {
        schema_row_width
    };

    let var_section = &bytes[var_data_start..];
    let rows_to_decode = max_rows.map(|m| m.min(row_count)).unwrap_or(row_count);
    let mut records = Vec::with_capacity(rows_to_decode);
    let mut rows_json = Vec::with_capacity(rows_to_decode);

    for row_idx in 0..rows_to_decode {
        let row_start = 4 + row_idx * actual_row_width;
        let row_slice = &bytes[row_start..row_start + actual_row_width];

        let mut obj = Map::new();
        let mut col_offset = 0usize;
        let mut key_id: Option<String> = None;
        let mut display_name: Option<String> = None;
        let mut summary_parts: Vec<String> = Vec::new();

        for (ci, col) in schema.columns.iter().enumerate() {
            let size = col.fixed_byte_size();
            if col_offset + size > row_slice.len() {
                break;
            }
            let cell = &row_slice[col_offset..col_offset + size];
            col_offset += size;

            let Some(col_name) = col.name.as_deref() else {
                continue;
            };

            let val = decode_cell(col, cell, var_section);

            if let Value::String(ref s) = val
                && !s.trim().is_empty()
            {
                let lower_col = col_name.to_ascii_lowercase();
                if key_id.is_none() && (lower_col == "id" || lower_col.ends_with("id")) {
                    key_id = Some(s.clone());
                }
                if display_name.is_none()
                    && (lower_col == "name"
                        || lower_col == "displayedname"
                        || lower_col == "displayname"
                        || lower_col == "text")
                {
                    display_name = Some(s.clone());
                }
                if summary_parts.len() < 8 && !is_noisy_asset_value(col_name, s) {
                    summary_parts.push(format!("{col_name}: {s}"));
                }
            } else if ci < 6
                && !val.is_null()
                && summary_parts.len() < 8
                && col.col_type != "foreignrow"
                && col.col_type != "row"
                && !col_name.starts_with("HASH")
            {
                match &val {
                    Value::Number(n) => summary_parts.push(format!("{col_name}: {n}")),
                    Value::Bool(true) => summary_parts.push(format!("{col_name}: true")),
                    _ => {}
                }
            }

            obj.insert(col_name.to_string(), val);
        }

        let summary_text = if summary_parts.is_empty() {
            format!("{} row #{}", schema.name, row_idx)
        } else {
            summary_parts.join(" | ")
        };
        let raw_json = serde_json::to_string(&obj)?;
        rows_json.push(obj);

        records.push(DatRowRecord {
            patch_id: patch_id.to_string(),
            table_name: schema.name.clone(),
            row_index: row_idx as i64,
            key_id,
            display_name,
            summary_text,
            raw_json,
        });
    }

    Ok(DecodedTable {
        table_name: schema.name.clone(),
        row_count,
        actual_row_width,
        schema_row_width,
        records,
        rows_json,
    })
}

fn is_noisy_asset_value(col_name: &str, s: &str) -> bool {
    let lc = col_name.to_ascii_lowercase();
    if lc.contains("dds")
        || lc.contains("icon")
        || lc.contains("audio")
        || lc.contains("sound")
        || lc.contains("video")
        || lc.contains("image")
        || lc.contains("aifile")
        || lc.contains("aiscript")
        || lc.contains("aofile")
        || lc.contains("metadata")
        || lc.contains("inheritsfrom")
    {
        return true;
    }
    let ls = s.to_ascii_lowercase();
    ls.starts_with("art/")
        || ls.starts_with("audio/")
        || ls.starts_with("metadata/")
        || ls.ends_with(".dds")
        || ls.ends_with(".ogg")
        || ls.ends_with(".bk2")
        || ls.ends_with(".ao")
        || ls.ends_with(".mat")
}

fn find_var_data_start(bytes: &[u8], row_count: usize, schema_row_width: usize) -> Option<usize> {
    if row_count == 0 {
        return bytes
            .windows(8)
            .position(|w| w == VAR_DATA_MAGIC);
    }

    // 1. First check exact expected position from schema
    let expected = 4usize.checked_add(row_count.checked_mul(schema_row_width)?)?;
    if expected + 8 <= bytes.len() && bytes[expected..expected + 8] == VAR_DATA_MAGIC {
        return Some(expected);
    }

    // 2. Fallback: find magic aligned to row_count (preferring width >= schema_row_width)
    let mut best: Option<usize> = None;
    let mut pos = 4usize;
    while pos + 8 <= bytes.len() {
        if bytes[pos..pos + 8] == VAR_DATA_MAGIC && (pos - 4).is_multiple_of(row_count) {
            let width = (pos - 4) / row_count;
            if width >= schema_row_width {
                return Some(pos);
            }
            best = Some(pos);
        }
        pos += 1;
    }
    best
}

fn decode_cell(col: &ColumnSchema, cell: &[u8], var_section: &[u8]) -> Value {
    if col.array {
        let count = u64::from_le_bytes(cell[0..8].try_into().unwrap()) as usize;
        let offset = u64::from_le_bytes(cell[8..16].try_into().unwrap()) as usize;
        if col.col_type == "array" || count == 0 {
            return Value::Array(Vec::new());
        }
        // Cap absurdly huge counts in case of schema drift
        let capped = count.min(256);
        let elem_size = scalar_byte_size(&col.col_type);
        let mut items = Vec::with_capacity(capped);
        for i in 0..capped {
            let start = match offset.checked_add(i * elem_size) {
                Some(s) => s,
                None => break,
            };
            let end = match start.checked_add(elem_size) {
                Some(e) if e <= var_section.len() => e,
                _ => break,
            };
            items.push(decode_scalar(&col.col_type, &var_section[start..end], var_section));
        }
        return Value::Array(items);
    }

    if col.interval {
        let half = cell.len() / 2;
        let a = decode_scalar(&col.col_type, &cell[..half], var_section);
        let b = decode_scalar(&col.col_type, &cell[half..], var_section);
        return Value::Array(vec![a, b]);
    }

    decode_scalar(&col.col_type, cell, var_section)
}

fn decode_scalar(col_type: &str, bytes: &[u8], var_section: &[u8]) -> Value {
    match col_type {
        "bool" => Value::Bool(bytes[0] != 0),
        "i16" => Value::from(i16::from_le_bytes(bytes[0..2].try_into().unwrap())),
        "u16" => Value::from(u16::from_le_bytes(bytes[0..2].try_into().unwrap())),
        "i32" => Value::from(i32::from_le_bytes(bytes[0..4].try_into().unwrap())),
        "u32" => Value::from(u32::from_le_bytes(bytes[0..4].try_into().unwrap())),
        "enumrow" => {
            let v = i32::from_le_bytes(bytes[0..4].try_into().unwrap());
            if v == -1 || v as u32 == 0xFEFE_FEFE {
                Value::Null
            } else {
                Value::from(v)
            }
        }
        "f32" => {
            let v = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
            serde_json::Number::from_f64(v as f64)
                .map(Value::Number)
                .unwrap_or(Value::Null)
        }
        "i64" => Value::from(i64::from_le_bytes(bytes[0..8].try_into().unwrap())),
        "u64" => Value::from(u64::from_le_bytes(bytes[0..8].try_into().unwrap())),
        "row" | "foreignrow" => {
            let idx = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            if idx == NULL_ROW_64 {
                Value::Null
            } else {
                Value::from(idx)
            }
        }
        "string" => {
            let offset = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
            match read_utf16_string(var_section, offset) {
                Some(s) => Value::String(s),
                None => Value::Null,
            }
        }
        _ => Value::Null,
    }
}

fn read_utf16_string(var_section: &[u8], offset: usize) -> Option<String> {
    if offset >= var_section.len() {
        return None;
    }
    let mut units = Vec::new();
    let mut pos = offset;
    // Cap length defensively against schema drift
    while pos + 2 <= var_section.len() && units.len() < 16_384 {
        let u = u16::from_le_bytes([var_section[pos], var_section[pos + 1]]);
        if u == 0 {
            break;
        }
        units.push(u);
        pos += 2;
    }
    Some(String::from_utf16_lossy(&units))
}
