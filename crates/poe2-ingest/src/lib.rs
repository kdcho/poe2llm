//! Patch-versioned Path of Exile 2 data ingestion:
//! - Standalone client `Content.ggpk` / `Bundles2` + Oodle + `.datc64` (`dat-schema`)
//! - Official PoE2 Passive Skill Tree JSON (`tree.json`)
//! - `poe2wiki.net` MediaWiki & paginated Cargo API

pub mod bundle;
pub mod csd;
pub mod datc64;
pub mod fineweb;
pub mod ggpk;
pub mod ggpk_cards;
pub mod poe2db;
pub mod tree;
pub mod wiki;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use poe2_kb::KnowledgeBase;

use crate::bundle::BundleIndex;
use crate::csd::StatDescMap;
use crate::datc64::{Poe2Schema, decode_datc64};
pub use crate::fineweb::{FineWebDownloadReport, download_fineweb_edu_shards};
use crate::ggpk::GgpkReader;
use crate::ggpk_cards::{TableRows, synthesize_ggpk_cards};
pub use crate::poe2db::{Poe2DbIngestReport, ingest_poe2db};
pub use crate::tree::{PassiveTreeIngestReport, ingest_passive_tree};
use crate::wiki::WikiClient;

/// Core + deep PoE2 `.datc64` tables covering skills, supports, gems, base items, uniques,
/// crafting, mods, stats, keyword tooltips, reminder text, passive/ascendancy/atlas metadata,
/// trials (Sanctum/Ultimatum), endgame maps, monsters, quests, NPC/character dialogue & lore.
pub const DEFAULT_GGPK_TABLES: &[&str] = &[
    // Items, base combat stats, currency, crafting, mods & stats
    "BaseItemTypes",
    "ItemClasses",
    "WeaponTypes",
    "WeaponClasses",
    "ArmourTypes",
    "ShieldTypes",
    "Flasks",
    "CharmEmpowerments",
    "UniqueStashLayout",
    "UniqueChests",
    "UniqueMaps",
    "UniqueJewelLimits",
    "UniqueOrigins",
    "UniqueMagesLegacy",
    "UniqueGoldPrices",
    "CurrencyItems",
    "CurrencyExchangeCategories",
    "Essences",
    "EssenceMods",
    "EssenceTargetItemCategories",
    "SoulCores",
    "SoulCoreStats",
    "SoulCoreTypes",
    "SoulCoreStatCategories",
    "SoulCoreLimits",
    "Omens",
    "ThreeToOneRecipes",
    "CraftingBenchOptions",
    "Stats",
    "Mods",
    "ModType",
    "ModFamily",
    "TradeMarketImplicitModDisplay",
    "Tags",
    "Words",
    // Skills, supports, level scaling, buffs & official in-game mechanics tooltips
    "ActiveSkills",
    "ActiveSkillWeaponRequirement",
    "SkillGems",
    "SkillGemInfo",
    "SkillGemSupports",
    "UncutGems",
    "UncutGemTiers",
    "SupportGems",
    "GrantedEffects",
    "GrantedEffectsPerLevel",
    "GrantedEffectStatSets",
    "GrantedEffectStatSetsPerLevel",
    "GrantedEffectQualityStats",
    "CostTypes",
    "GemEffects",
    "GemTags",
    "BuffDefinitions",
    "KeywordPopups",
    "ReminderText",
    // Passives, classes, ascendancies, shapeshift & character panel
    "PassiveSkills",
    "PassiveKeystoneList",
    "PassiveSkillTreeTutorial",
    "WeaponPassiveSkills",
    "Ascendancy",
    "Characters",
    "CharacterPanelStats",
    "ShapeShiftForms",
    "CharacterShapeShiftBasicSkills",
    // Endgame, Atlas, Trials & league mechanics
    "AtlasNode",
    "AtlasNodeDefinition",
    "AtlasTrees",
    "AtlasPassiveSkillSubTrees",
    "AtlasClassPassives",
    "AtlasMods",
    "EndgameMaps",
    "EndgameMapBiomes",
    "EndgameMapContent",
    "EndgameMapObjectives",
    "EndgameMapPins",
    "Breachstones",
    "BreachElement",
    "SanctumFloors",
    "SanctumRooms",
    "SanctumRoomTypes",
    "SanctumPersistentEffects",
    "SanctumRewardObjects",
    "UltimatumEncounters",
    "UltimatumEncounterTypes",
    "UltimatumModifiers",
    "UltimatumRooms",
    "UltimatumWagerTypes",
    "UltimatumTrialLength",
    "RitualRuneTypes",
    "Expedition2Runes",
    "Expedition2Recipes",
    "ExpeditionFactions",
    "Incursion2Crafting",
    "Incursion2Rooms",
    "Incursion2RoomPerLevel",
    "Incursion2Medallions",
    "AbyssAtlasPatterns",
    "AbyssBenchTicketTypes",
    "AbyssBossLifeScalingPerLevel",
    // Campaign, bosses, monster scaling, lore, dialogue & tutorials
    "Acts",
    "WorldAreas",
    "CaravanStops",
    "Quest",
    "QuestStates",
    "QuestStaticRewards",
    "NPCs",
    "NPCTextAudio",
    "CharacterTextAudio",
    "FlavourText",
    "MonsterVarieties",
    "MonsterCategories",
    "DefaultMonsterStats",
    "BossLifeScalingPerLevel",
    "Shrines",
    "Tips",
    "Tutorial",
    "AdvancedSkillsTutorial",
    "ClientStrings",
    "ClientStrings2",
];

#[derive(Debug)]
pub struct GgpkIngestReport {
    pub ggpk_version: u32,
    pub total_bundles: usize,
    pub total_indexed_files: usize,
    pub total_datc64_files: usize,
    pub csd_files_parsed: usize,
    pub csd_entries_parsed: usize,
    pub synthesized_cards: usize,
    pub tables_ingested: Vec<(String, usize, usize, usize)>,
    pub tables_skipped: Vec<(String, String)>,
}

pub fn ingest_ggpk(
    kb: &mut KnowledgeBase,
    poe2_dir: impl AsRef<Path>,
    schema_cache: impl AsRef<Path>,
    patch_id: &str,
    tables: Option<&[String]>,
    max_rows_per_table: Option<usize>,
) -> Result<GgpkIngestReport> {
    let poe2_dir = poe2_dir.as_ref();
    let ggpk_path = if poe2_dir.is_file() {
        poe2_dir.to_path_buf()
    } else {
        poe2_dir.join("Content.ggpk")
    };

    tracing::info!("Opening standalone GGPK (read-only): {}", ggpk_path.display());
    let mut ggpk = GgpkReader::open(&ggpk_path)?;
    let ggpk_version = ggpk.version;

    tracing::info!("Reading & decompressing Bundles2/_.index.bin...");
    let raw_index = ggpk
        .read_file_bytes("Bundles2/_.index.bin")
        .context("Failed to locate Bundles2/_.index.bin inside Content.ggpk")?;
    let index = BundleIndex::parse_index_bundle(&raw_index)?;

    let dat_paths = index.list_paths(|p| {
        let lower = p.to_ascii_lowercase();
        lower.ends_with(".datc64") && (lower.starts_with("data/") || lower.starts_with("data\\"))
    })?;

    let stem_to_path = select_english_dat_paths(&dat_paths);

    let schema = Poe2Schema::load_or_download(schema_cache)?;
    kb.upsert_patch(patch_id, &format!("ggpk:{}", ggpk_path.display()))?;

    let requested: Vec<String> = match tables {
        Some(list) if !list.is_empty() => list.to_vec(),
        _ => DEFAULT_GGPK_TABLES.iter().map(|s| s.to_string()).collect(),
    };

    let mut bundle_cache: HashMap<u32, Vec<u8>> = HashMap::new();
    let mut tables_ingested = Vec::new();
    let mut tables_skipped = Vec::new();
    let mut decoded_tables: TableRows = HashMap::new();

    for table_name in requested {
        let stem = table_name.to_ascii_lowercase();
        let Some(logical_path) = stem_to_path.get(&stem) else {
            let _ = kb.delete_dat_table(patch_id, &table_name);
            tables_skipped.push((table_name, "not found in English data/ Bundles2 index".into()));
            continue;
        };
        let Some(table_schema) = schema.get_table(&table_name) else {
            tables_skipped.push((table_name, "missing in PoE2 dat-schema".into()));
            continue;
        };

        let raw_dat = match index.extract_file(&mut ggpk, logical_path, &mut bundle_cache) {
            Ok(b) => b,
            Err(e) => {
                tables_skipped.push((table_name, format!("extract failed: {e}")));
                continue;
            }
        };

        match decode_datc64(patch_id, table_schema, &raw_dat, max_rows_per_table) {
            Ok(decoded) => {
                let count = kb.replace_dat_table_rows(
                    patch_id,
                    &decoded.table_name,
                    &decoded.records,
                )?;
                tracing::info!(
                    "Ingested {} ({} rows, row_width={} / schema={}, src={})",
                    decoded.table_name,
                    count,
                    decoded.actual_row_width,
                    decoded.schema_row_width,
                    logical_path
                );
                decoded_tables.insert(
                    decoded.table_name.to_ascii_lowercase(),
                    decoded.rows_json,
                );
                tables_ingested.push((
                    decoded.table_name,
                    count,
                    decoded.actual_row_width,
                    decoded.schema_row_width,
                ));
            }
            Err(e) => {
                tables_skipped.push((table_name, format!("decode failed: {e}")));
            }
        }
    }

    // Parse English Metadata/StatDescriptions/*.csd files from Content.ggpk & synthesize joined cards
    let mut stat_descs = StatDescMap::new();
    let csd_paths = index.list_paths(StatDescMap::is_english_stat_desc_path)?;
    tracing::info!(
        "Parsing {} English stat description (.csd/.txt) files from Content.ggpk...",
        csd_paths.len()
    );
    for csd_path in &csd_paths {
        if let Ok(raw_csd) = index.extract_file(&mut ggpk, csd_path, &mut bundle_cache) {
            stat_descs.parse_bytes(&raw_csd);
        }
    }
    tracing::info!(
        "Loaded {} English stat description entries from {} files.",
        stat_descs.entries_parsed,
        stat_descs.files_parsed
    );

    let cards = synthesize_ggpk_cards(patch_id, &decoded_tables, &stat_descs);
    let synthesized_cards = if cards.is_empty() {
        0
    } else {
        kb.upsert_wiki_pages(&cards)?
    };
    tracing::info!(
        "Synthesized & upserted {} joined human-readable GGPK reference documents.",
        synthesized_cards
    );

    Ok(GgpkIngestReport {
        ggpk_version,
        total_bundles: index.bundles.len(),
        total_indexed_files: index.files_by_hash.len(),
        total_datc64_files: dat_paths.len(),
        csd_files_parsed: stat_descs.files_parsed,
        csd_entries_parsed: stat_descs.entries_parsed,
        synthesized_cards,
        tables_ingested,
        tables_skipped,
    })
}

#[derive(Debug)]
pub struct WikiIngestReport {
    pub articles_ingested: usize,
    pub cargo_uniques_ingested: usize,
    pub cargo_gems_ingested: usize,
}

pub fn ingest_wiki_deep(
    kb: &mut KnowledgeBase,
    patch_id: &str,
    max_articles: usize,
    max_cargo_uniques: usize,
    max_cargo_gems: usize,
) -> Result<WikiIngestReport> {
    let client = WikiClient::new()?;
    kb.upsert_patch(patch_id, "poe2wiki.net deep crawl + Cargo API")?;

    tracing::info!("Discovering up to {max_articles} PoE2 wiki articles from poe2wiki.net...");
    let titles = if max_articles > 400 {
        client.discover_all_articles(max_articles)
    } else {
        client.discover_deep_titles(max_articles)
    };
    tracing::info!("Fetching {} unique wiki articles from poe2wiki.net...", titles.len());
    let pages = client.fetch_pages(patch_id, &titles)?;
    let articles_ingested = kb.upsert_wiki_pages(&pages)?;

    let cargo_uniques_ingested = if max_cargo_uniques > 0 {
        tracing::info!("Fetching up to {max_cargo_uniques} Unique items via paginated Cargo API...");
        match client.fetch_cargo_items(
            patch_id,
            "rarity=\"Unique\"",
            "Cargo:UniqueItems",
            "Unique: ",
            max_cargo_uniques,
        ) {
            Ok(uniques) => kb.upsert_wiki_pages(&uniques)?,
            Err(e) => {
                tracing::warn!("Cargo uniques query failed: {e}");
                0
            }
        }
    } else {
        0
    };

    let cargo_gems_ingested = if max_cargo_gems > 0 {
        tracing::info!("Fetching up to {max_cargo_gems} Skill/Support Gems via paginated Cargo API...");
        match client.fetch_cargo_items(
            patch_id,
            "class LIKE \"%Gem%\"",
            "Cargo:Gems",
            "Gem: ",
            max_cargo_gems,
        ) {
            Ok(gems) => kb.upsert_wiki_pages(&gems)?,
            Err(e) => {
                tracing::warn!("Cargo gems query failed: {e}");
                0
            }
        }
    } else {
        0
    };

    Ok(WikiIngestReport {
        articles_ingested,
        cargo_uniques_ingested,
        cargo_gems_ingested,
    })
}

/// Selects ONLY root English `.datc64` paths (`data/balance/<stem>.datc64` preferred over
/// `data/<stem>.datc64`), strictly rejecting localized language folders like `data/french/...`
/// or `data/balance/french/...`.
pub fn select_english_dat_paths(dat_paths: &[String]) -> HashMap<String, String> {
    let mut stem_to_path: HashMap<String, String> = HashMap::new();
    for p in dat_paths {
        let norm = p.replace('\\', "/").to_ascii_lowercase();
        let Some(rest) = norm.strip_prefix("data/") else {
            continue;
        };
        if !rest.ends_with(".datc64") {
            continue;
        }
        // Accept ONLY `data/<stem>.datc64` (no slash in `rest`) or `data/balance/<stem>.datc64`.
        let (stem, is_balance) = if let Some(bal) = rest.strip_prefix("balance/") {
            if bal.contains('/') {
                continue; // Reject localized subdirs such as `data/balance/french/...`
            }
            (bal.trim_end_matches(".datc64").to_string(), true)
        } else {
            if rest.contains('/') {
                continue; // Reject localized subdirs such as `data/french/...`
            }
            (rest.trim_end_matches(".datc64").to_string(), false)
        };
        if stem.is_empty() {
            continue;
        }
        match stem_to_path.get(&stem) {
            None => {
                stem_to_path.insert(stem, p.clone());
            }
            Some(existing) => {
                let existing_is_balance = existing
                    .replace('\\', "/")
                    .to_ascii_lowercase()
                    .starts_with("data/balance/");
                if is_balance && !existing_is_balance {
                    stem_to_path.insert(stem, p.clone());
                }
            }
        }
    }
    stem_to_path
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_english_dat_paths_ignores_localized_subfolders() {
        let paths = vec![
            "data/balance/french/tips.datc64".to_string(),
            "data/french/skillgeminfo.datc64".to_string(),
            "data/german/keywordpopups.datc64".to_string(),
            "data/tips.datc64".to_string(),
            "data/balance/tips.datc64".to_string(),
            "data/keywordpopups.datc64".to_string(),
            "data/balance/russian/mods.datc64".to_string(),
        ];
        let map = select_english_dat_paths(&paths);
        assert_eq!(map.get("tips").map(String::as_str), Some("data/balance/tips.datc64"));
        assert_eq!(
            map.get("keywordpopups").map(String::as_str),
            Some("data/keywordpopups.datc64")
        );
        assert!(
            !map.contains_key("skillgeminfo"),
            "must never fall back to data/french/skillgeminfo.datc64"
        );
        assert!(
            !map.contains_key("mods"),
            "must never fall back to data/balance/russian/mods.datc64"
        );
    }
}
