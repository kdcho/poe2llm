//! Hybrid Search combining Tantivy BM25 + GPU Dense Vector Embeddings via Reciprocal Rank Fusion (RRF).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{Field, FAST, INDEXED, STORED, Schema, TEXT, Value};
use tantivy::{Index, TantivyDocument, doc};

use crate::KnowledgeBase;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridHit {
    pub chunk_id: i64,
    pub source: String,
    pub category: String,
    pub title: String,
    pub content: String,
    pub rrf_score: f32,
    pub bm25_rank: Option<usize>,
    pub vec_rank: Option<usize>,
    pub cosine_sim: Option<f32>,
}

pub struct TantivyBm25 {
    pub dir: PathBuf,
    index: Index,
    f_chunk_id: Field,
    f_title: Field,
    f_category: Field,
    f_content: Field,
}

impl TantivyBm25 {
    fn build_schema() -> (Schema, Field, Field, Field, Field) {
        let mut sb = Schema::builder();
        let f_chunk_id = sb.add_i64_field("chunk_id", INDEXED | STORED | FAST);
        let f_title = sb.add_text_field("title", TEXT | STORED);
        let f_category = sb.add_text_field("category", TEXT | STORED);
        let f_content = sb.add_text_field("content", TEXT | STORED);
        (sb.build(), f_chunk_id, f_title, f_category, f_content)
    }

    pub fn open_or_create(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let (schema, f_chunk_id, f_title, f_category, f_content) = Self::build_schema();

        let index = if dir.join("meta.json").exists() {
            Index::open_in_dir(&dir).with_context(|| format!("Failed to open Tantivy index in {}", dir.display()))?
        } else {
            Index::create_in_dir(&dir, schema)
                .with_context(|| format!("Failed to create Tantivy index in {}", dir.display()))?
        };

        Ok(Self {
            dir,
            index,
            f_chunk_id,
            f_title,
            f_category,
            f_content,
        })
    }

    /// Rebuilds the Tantivy BM25 index cleanly from all rows in `kb_chunks`.
    pub fn rebuild_from_kb(dir: impl AsRef<Path>, kb: &KnowledgeBase) -> Result<(Self, usize)> {
        let dir = dir.as_ref().to_path_buf();
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        std::fs::create_dir_all(&dir)?;
        let (schema, f_chunk_id, f_title, f_category, f_content) = Self::build_schema();
        let index = Index::create_in_dir(&dir, schema)?;

        let mut writer = index.writer(50_000_000)?;
        let chunks = kb.all_chunks_for_index()?;
        let count = chunks.len();
        for c in chunks {
            writer.add_document(doc!(
                f_chunk_id => c.id,
                f_title => c.title,
                f_category => c.category,
                f_content => c.content,
            ))?;
        }
        writer.commit()?;

        Ok((
            Self {
                dir,
                index,
                f_chunk_id,
                f_title,
                f_category,
                f_content,
            },
            count,
        ))
    }

    /// Runs BM25 ranked search, returning `(chunk_id, bm25_score)` pairs.
    pub fn search_bm25(&self, raw_query: &str, limit: usize) -> Result<Vec<(i64, f32)>> {
        let cleaned = clean_bm25_query(raw_query);
        if cleaned.is_empty() {
            return Ok(Vec::new());
        }

        let reader = self.index.reader()?;
        let searcher = reader.searcher();
        let mut parser =
            QueryParser::for_index(&self.index, vec![self.f_title, self.f_category, self.f_content]);
        parser.set_field_boost(self.f_title, 3.0);
        parser.set_field_boost(self.f_category, 1.5);
        parser.set_field_boost(self.f_content, 1.0);

        let (query, _errs) = parser.parse_query_lenient(&cleaned);
        let top_docs = searcher.search(&query, &TopDocs::with_limit(limit))?;

        let mut out = Vec::with_capacity(top_docs.len());
        for (score, addr) in top_docs {
            let doc: TantivyDocument = searcher.doc(addr)?;
            if let Some(id) = doc.get_first(self.f_chunk_id).and_then(|v| v.as_i64()) {
                out.push((id, score));
            }
        }
        Ok(out)
    }
}

/// Performs Reciprocal Rank Fusion (`RRF`, k=60) over Tantivy BM25 and GPU Dense Vector cosine rankings.
pub fn hybrid_search_rrf(
    kb: &KnowledgeBase,
    bm25: Option<&TantivyBm25>,
    query: &str,
    query_embedding: Option<&[f32]>,
    limit: usize,
) -> Result<Vec<HybridHit>> {
    const RRF_K: f32 = 60.0;
    let candidate_k = (limit * 6).max(40);

    let bm25_hits = match bm25 {
        Some(idx) => idx.search_bm25(query, candidate_k)?,
        None => Vec::new(),
    };

    let vec_hits = match query_embedding {
        Some(emb) if !emb.is_empty() => kb.vector_search_chunks(emb, candidate_k)?,
        _ => Vec::new(),
    };

    // Map chunk_id -> (rrf_score, bm25_rank, vec_rank, cosine_sim)
    let mut fused: HashMap<i64, (f32, Option<usize>, Option<usize>, Option<f32>)> = HashMap::new();

    for (rank, &(chunk_id, _score)) in bm25_hits.iter().enumerate() {
        let entry = fused.entry(chunk_id).or_insert((0.0, None, None, None));
        entry.0 += 1.5 / (RRF_K + (rank + 1) as f32);
        entry.1 = Some(rank + 1);
    }

    for (rank, &(chunk_id, sim)) in vec_hits.iter().enumerate() {
        if sim < 0.42 {
            continue;
        }
        let entry = fused.entry(chunk_id).or_insert((0.0, None, None, None));
        entry.0 += 1.0 / (RRF_K + (rank + 1) as f32);
        entry.2 = Some(rank + 1);
        entry.3 = Some(sim);
    }

    let mut ranked: Vec<(i64, f32, Option<usize>, Option<usize>, Option<f32>)> = fused
        .into_iter()
        .map(|(id, (score, br, vr, sim))| (id, score, br, vr, sim))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    // Re-rank top candidate pool with a gentle source/category quality prior so rich wiki
    // mechanics pages & GGG KeywordPopups beat noisy internal .datc64 IDs (e.g. BuffDefinitions).
    ranked.truncate((limit * 4).max(24));

    let mut results = Vec::with_capacity(ranked.len());
    for (chunk_id, base_rrf, bm25_rank, vec_rank, cosine_sim) in ranked {
        if let Some(chunk) = kb.get_chunk_by_id(chunk_id)? {
            let prior = source_category_prior(&chunk.source, &chunk.category);
            results.push(HybridHit {
                chunk_id,
                source: chunk.source,
                category: chunk.category,
                title: chunk.title,
                content: chunk.content,
                rrf_score: base_rrf * prior,
                bm25_rank,
                vec_rank,
                cosine_sim,
            });
        }
    }

    results.sort_by(|a, b| b.rrf_score.total_cmp(&a.rrf_score));
    results.truncate(limit);
    Ok(results)
}

/// Gentle quality prior for Hybrid Search re-ranking.
/// Keeps exact internal rows retrievable while preventing noisy internal IDs from stealing rank #1
/// from full Path of Exile 2 mechanics pages and official GGG tooltips.
pub fn source_category_prior(source: &str, category: &str) -> f32 {
    match source {
        "poe2wiki" => match category {
            "Cargo:Gems" | "Cargo:UniqueItems" | "poe2db:Modifiers" => 1.15,
            _ => 1.28,
        },
        "passive_tree" => 1.28,
        "ggpk.datc64" => match category {
            "KeywordPopups" | "Tips" | "Tutorial" | "AdvancedSkillsTutorial" | "ReminderText"
            | "SkillGemInfo" => 1.18,
            "BuffDefinitions" => 0.55,
            _ => 0.90,
        },
        _ => 1.0,
    }
}

fn clean_bm25_query(raw: &str) -> String {
    const STOP: &[&str] = &[
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
        "how", "i", "in", "is", "it", "its", "me", "much", "my", "of", "on", "or", "path",
        "exile", "poe", "poe2", "that", "the", "this", "to", "what", "when", "where", "which",
        "who", "why", "with", "work", "works", "you", "your",
    ];

    let mut terms = Vec::new();
    for tok in raw.split_whitespace() {
        let clean: String = tok
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        if clean.len() < 2 {
            continue;
        }
        let lower = clean.to_ascii_lowercase();
        if STOP.contains(&lower.as_str()) {
            continue;
        }
        terms.push(clean);
    }
    if terms.is_empty() {
        raw.chars()
            .map(|c| if c.is_alphanumeric() || c.is_whitespace() { c } else { ' ' })
            .collect()
    } else {
        terms.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_prior_boosts_wiki_and_popups_above_raw_buff_ids() {
        assert!(source_category_prior("poe2wiki", "Mechanics") > source_category_prior("ggpk.datc64", "BuffDefinitions"));
        assert!(source_category_prior("ggpk.datc64", "KeywordPopups") > source_category_prior("ggpk.datc64", "BuffDefinitions"));
        assert!(source_category_prior("passive_tree", "Keystone") > source_category_prior("ggpk.datc64", "ActiveSkills"));
    }
}
