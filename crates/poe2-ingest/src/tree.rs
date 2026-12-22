//! Official Path of Exile 2 Passive Skill Tree (`tree.json`) importer.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use poe2_kb::{KnowledgeBase, PassiveNodeRecord};
use serde::Deserialize;

pub const DEFAULT_TREE_URL: &str =
    "https://raw.githubusercontent.com/PathOfBuildingCommunity/PathOfBuilding-PoE2/dev/src/TreeData/1_0/tree.json";

#[derive(Debug, Deserialize)]
struct TreeFile {
    nodes: HashMap<String, RawTreeNode>,
}

#[derive(Debug, Deserialize)]
struct RawTreeNode {
    skill: Option<i64>,
    name: Option<String>,
    #[serde(default, rename = "isKeystone")]
    is_keystone: bool,
    #[serde(default, rename = "isNotable")]
    is_notable: bool,
    #[serde(default, rename = "isJewelSocket")]
    is_jewel_socket: bool,
    #[serde(rename = "ascendancyName")]
    ascendancy_name: Option<String>,
    #[serde(default)]
    stats: Vec<String>,
    #[serde(default)]
    connections: Vec<RawConnection>,
}

#[derive(Debug, Deserialize)]
struct RawConnection {
    id: i64,
}

#[derive(Debug)]
pub struct PassiveTreeIngestReport {
    pub nodes_ingested: usize,
    pub edges_ingested: usize,
    pub keystones: usize,
    pub notables: usize,
    pub ascendancy_nodes: usize,
}

pub fn ingest_passive_tree(
    kb: &mut KnowledgeBase,
    cache_path: impl AsRef<Path>,
    patch_id: &str,
) -> Result<PassiveTreeIngestReport> {
    let cache_path = cache_path.as_ref();
    if !cache_path.exists() {
        if let Some(parent) = cache_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        tracing::info!("Downloading PoE2 Passive Skill Tree JSON from {DEFAULT_TREE_URL}...");
        let client = reqwest::blocking::Client::builder()
            .user_agent("poe2llm/0.1 (local PoE2 research tool)")
            .build()?;
        let bytes = client
            .get(DEFAULT_TREE_URL)
            .send()?
            .error_for_status()?
            .bytes()?;
        std::fs::write(cache_path, &bytes)?;
    }

    let raw_str = std::fs::read_to_string(cache_path)
        .with_context(|| format!("Failed to read passive tree JSON at {}", cache_path.display()))?;
    let tree: TreeFile =
        serde_json::from_str(&raw_str).context("Failed to deserialize PoE2 tree.json")?;

    let mut nodes = Vec::with_capacity(tree.nodes.len());
    let mut edges = Vec::new();
    let mut keystones = 0usize;
    let mut notables = 0usize;
    let mut ascendancy_nodes = 0usize;

    for (key_str, raw) in tree.nodes {
        let Ok(node_id) = raw.skill.map(Ok).unwrap_or_else(|| key_str.parse::<i64>()) else {
            continue;
        };
        let name = raw.name.clone().unwrap_or_default();
        if raw.is_keystone {
            keystones += 1;
        }
        if raw.is_notable {
            notables += 1;
        }
        if raw.ascendancy_name.is_some() {
            ascendancy_nodes += 1;
        }

        for conn in &raw.connections {
            edges.push((node_id, conn.id));
        }

        let summary_json = serde_json::json!({
            "id": node_id,
            "name": name,
            "isKeystone": raw.is_keystone,
            "isNotable": raw.is_notable,
            "isJewelSocket": raw.is_jewel_socket,
            "ascendancy": raw.ascendancy_name,
            "stats": raw.stats,
        });

        nodes.push(PassiveNodeRecord {
            node_id,
            patch_id: patch_id.to_string(),
            name,
            is_keystone: raw.is_keystone,
            is_notable: raw.is_notable,
            is_jewel_socket: raw.is_jewel_socket,
            ascendancy: raw.ascendancy_name,
            stats: raw.stats,
            raw_json: summary_json.to_string(),
        });
    }

    kb.upsert_patch(patch_id, &format!("passive_tree:{}", cache_path.display()))?;
    let (nodes_ingested, edges_ingested) = kb.replace_passive_tree(&nodes, &edges)?;

    Ok(PassiveTreeIngestReport {
        nodes_ingested,
        edges_ingested,
        keystones,
        notables,
        ascendancy_nodes,
    })
}
