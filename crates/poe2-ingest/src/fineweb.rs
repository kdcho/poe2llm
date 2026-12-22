//! Pure-Rust streaming downloader for `HuggingFaceFW/fineweb-edu` `sample/10BT` Parquet shards.
//!
//! Each shard (`000_00000.parquet`, `000_00001.parquet`, ...) is ~2.15 GB compressed and contains
//! ~960K high-quality educational English web documents (~850M–1.0B tokens).

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

pub const FINEWEB_10BT_BASE_URL: &str =
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT";

#[derive(Debug, Clone)]
pub struct FineWebDownloadReport {
    pub files: Vec<PathBuf>,
    pub downloaded_bytes: u64,
    pub skipped_existing: usize,
}

/// Downloads `shard_count` Parquet shards (`000_00000.parquet` .. `000_0000{n-1}.parquet`)
/// into `out_dir`, skipping any shard already present on disk.
pub fn download_fineweb_edu_shards(
    out_dir: impl AsRef<Path>,
    shard_indices: &[usize],
) -> Result<FineWebDownloadReport> {
    let out_dir = out_dir.as_ref();
    fs::create_dir_all(out_dir)?;

    let client = reqwest::blocking::Client::builder()
        .user_agent("poe2llm/0.1 (local Rust+CUDA LLM pretraining corpus downloader)")
        .timeout(Duration::from_secs(3600))
        .build()?;

    let mut files = Vec::with_capacity(shard_indices.len());
    let mut downloaded_bytes = 0u64;
    let mut skipped_existing = 0usize;

    for &idx in shard_indices {
        let filename = format!("{idx:03}_00000.parquet");
        let dest = out_dir.join(&filename);
        if dest.exists() && fs::metadata(&dest)?.len() > 100_000_000 {
            tracing::info!(
                "FineWeb-Edu shard already exists, skipping: {} ({:.2} GB)",
                dest.display(),
                fs::metadata(&dest)?.len() as f64 / 1e9
            );
            skipped_existing += 1;
            files.push(dest);
            continue;
        }

        let url = format!("{FINEWEB_10BT_BASE_URL}/{filename}");
        let tmp_path = out_dir.join(format!("{filename}.part"));
        tracing::info!("Downloading FineWeb-Edu shard {filename} from Hugging Face...");

        let mut resp = client
            .get(&url)
            .send()
            .with_context(|| format!("Failed to request {url}"))?
            .error_for_status()?;
        let total_size = resp.content_length().unwrap_or(0);

        let file = File::create(&tmp_path)
            .with_context(|| format!("Failed to create {}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(4 << 20, file);
        let mut buf = vec![0u8; 1 << 20]; // 1 MiB streaming buffer
        let mut written = 0u64;
        let t0 = Instant::now();
        let mut last_log = Instant::now();

        loop {
            let n = resp.read(&mut buf)?;
            if n == 0 {
                break;
            }
            writer.write_all(&buf[..n])?;
            written += n as u64;

            if last_log.elapsed().as_secs_f64() >= 5.0 {
                let dt = t0.elapsed().as_secs_f64().max(1e-6);
                let mbps = (written as f64 / (1024.0 * 1024.0)) / dt;
                if total_size > 0 {
                    let pct = (written as f64 / total_size as f64) * 100.0;
                    tracing::info!(
                        "  {filename}: {:.1} / {:.1} MiB ({pct:.1}%) @ {mbps:.1} MiB/s",
                        written as f64 / (1024.0 * 1024.0),
                        total_size as f64 / (1024.0 * 1024.0)
                    );
                } else {
                    tracing::info!(
                        "  {filename}: {:.1} MiB @ {mbps:.1} MiB/s",
                        written as f64 / (1024.0 * 1024.0)
                    );
                }
                last_log = Instant::now();
            }
        }
        writer.flush()?;
        drop(writer);
        fs::rename(&tmp_path, &dest)?;

        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        tracing::info!(
            "Finished {filename}: {:.2} GB in {:.1}s ({:.1} MiB/s)",
            written as f64 / 1e9,
            dt,
            (written as f64 / (1024.0 * 1024.0)) / dt
        );
        downloaded_bytes += written;
        files.push(dest);
    }

    Ok(FineWebDownloadReport {
        files,
        downloaded_bytes,
        skipped_existing,
    })
}
