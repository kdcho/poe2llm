//! Polite pure-Rust client for `poe2db.tw`:
//! 1. All item modifier pools (`/us/Modifiers` -> `new ModsView({...})` JSON: Prefixes, Suffixes,
//!    Essences, Desecrated, Corrupted Enchantments, Socketables, item levels & spawn weights).
//! 2. All structured `poe2db.tw` item, gem, crafting, endgame & mechanics catalogs
//!    (Uniques, Skill/Support/Spirit/Lineage Gems, Omens, Essences, Runes, Soul Cores, Augments,
//!    Liquid Emotions/Anoints, Waystones, Tablets, Relics, Catalysts, Flasks, Charms, Jewels,
//!    Keywords, Ascendancies, Bosses/Monsters, and all Weapon/Armour/Shield/Jewellery bases).

use std::collections::{BTreeMap, HashSet};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result};
use poe2_kb::{KnowledgeBase, WikiPageRecord};
use serde_json::Value;

pub const POE2DB_MODIFIERS_INDEX: &str = "https://poe2db.tw/us/Modifiers";
pub const POE2DB_BASE: &str = "https://poe2db.tw";

/// Curated `poe2db.tw` structured catalog pages: `(slug, category_label, individual_pages)`.
/// When `individual_pages` is `true`, each unique item/entity gets its own `wiki_pages` record
/// for exact rank-#1 Hybrid Search retrieval; otherwise cards are grouped cleanly (`== Name ==`)
/// into 25-card reference documents.
pub const POE2DB_CATALOG_PAGES: &[(&str, &str, bool)] = &[
    // Uniques, Gems & Supports
    ("Unique_item", "poe2db:UniqueItems", true),
    ("Skill_Gems", "poe2db:SkillGems", true),
    ("Support_Gems", "poe2db:SupportGems", false),
    ("Lineage_Supports", "poe2db:LineageSupports", true),
    ("Spirit_Gems", "poe2db:SpiritGems", false),
    ("Meta_Skill_Gem", "poe2db:MetaSkillGems", false),
    // Crafting, Currency, Omens, Socketables & Anoints
    ("Omen", "poe2db:Omens", true),
    ("Essence", "poe2db:Essences", false),
    ("Soul_Core", "poe2db:SoulCores", true),
    ("Rune", "poe2db:Runes", false),
    ("Augment", "poe2db:Augments", false),
    ("Stackable_Currency", "poe2db:Currency", false),
    ("Catalysts", "poe2db:Catalysts", false),
    ("Liquid_Emotions", "poe2db:LiquidEmotions", false),
    ("Desecrated_Modifiers", "poe2db:DesecratedModifiers", false),
    // Endgame, Waystones, Tablets, Trials & Monsters
    ("Waystones", "poe2db:Waystones", false),
    ("Tablet", "poe2db:Tablets", true),
    ("Relics", "poe2db:Relics", false),
    ("Strongbox", "poe2db:Strongboxes", false),
    ("Splinter", "poe2db:EndgameItems", false),
    ("Map_Fragments", "poe2db:EndgameItems", false),
    ("Pinnacle_Keys", "poe2db:EndgameItems", false),
    ("Trial_Coins", "poe2db:EndgameItems", false),
    ("Inscribed_Ultimatum", "poe2db:EndgameItems", false),
    ("Monster", "poe2db:Monsters", false),
    // Classes & Official Keyword Popups
    ("Ascendancy_class", "poe2db:Ascendancy", false),
    ("Keywords", "poe2db:Keywords", false),
    // Flasks, Charms, Jewels & Jewellery Bases
    ("Flasks", "poe2db:Flasks", false),
    ("Charms", "poe2db:Charms", false),
    ("Jewels", "poe2db:Jewels", false),
    ("Amulets", "poe2db:BaseItems", false),
    ("Rings", "poe2db:BaseItems", false),
    ("Belts", "poe2db:BaseItems", false),
    ("Quivers", "poe2db:BaseItems", false),
    ("Foci", "poe2db:BaseItems", false),
    // Armour & Shield Bases
    ("Body_Armours", "poe2db:BaseItems", false),
    ("Helmets", "poe2db:BaseItems", false),
    ("Gloves", "poe2db:BaseItems", false),
    ("Boots", "poe2db:BaseItems", false),
    ("Bucklers", "poe2db:BaseItems", false),
    ("Targes", "poe2db:BaseItems", false),
    ("Crest_Shields", "poe2db:BaseItems", false),
    ("Tower_Shields", "poe2db:BaseItems", false),
    // Weapon Bases
    ("Bows", "poe2db:BaseItems", false),
    ("Crossbows", "poe2db:BaseItems", false),
    ("Daggers", "poe2db:BaseItems", false),
    ("Claws", "poe2db:BaseItems", false),
    ("Flails", "poe2db:BaseItems", false),
    ("One_Hand_Axes", "poe2db:BaseItems", false),
    ("One_Hand_Maces", "poe2db:BaseItems", false),
    ("One_Hand_Swords", "poe2db:BaseItems", false),
    ("Two_Hand_Axes", "poe2db:BaseItems", false),
    ("Two_Hand_Maces", "poe2db:BaseItems", false),
    ("Two_Hand_Swords", "poe2db:BaseItems", false),
    ("Quarterstaves", "poe2db:BaseItems", false),
    ("Sceptres", "poe2db:BaseItems", false),
    ("Spears", "poe2db:BaseItems", false),
    ("Staves", "poe2db:BaseItems", false),
    ("Wands", "poe2db:BaseItems", false),
    ("Talismans", "poe2db:BaseItems", false),
];

#[derive(Debug, Clone)]
pub struct Poe2DbIngestReport {
    pub pages_discovered: usize,
    pub pages_ingested: usize,
    pub total_mods_parsed: usize,
    pub catalog_pages_fetched: usize,
    pub catalog_docs_ingested: usize,
    pub catalog_cards_parsed: usize,
    pub pages_skipped: usize,
}

pub fn ingest_poe2db(
    kb: &mut KnowledgeBase,
    patch_id: &str,
    max_pages: usize,
    delay_ms: u64,
    include_catalogs: bool,
) -> Result<Poe2DbIngestReport> {
    let client = reqwest::blocking::Client::builder()
        .user_agent("poe2llm/0.1 (local PoE2 research knowledge base; polite crawler)")
        .timeout(Duration::from_secs(30))
        .build()?;

    kb.upsert_patch(patch_id, "poe2db.tw")?;

    tracing::info!("Fetching poe2db.tw modifier index: {POE2DB_MODIFIERS_INDEX}");
    let index_html = client
        .get(POE2DB_MODIFIERS_INDEX)
        .send()
        .context("Failed to fetch poe2db.tw/us/Modifiers")?
        .error_for_status()?
        .text()?;

    let slugs = extract_modifier_slugs(&index_html);
    let pages_discovered = slugs.len();
    tracing::info!(
        "Discovered {pages_discovered} item base modifier pages on poe2db.tw (limit={max_pages})"
    );

    let mut records = Vec::new();
    let mut total_mods_parsed = 0usize;
    let mut pages_skipped = 0usize;

    for (idx, slug) in slugs.into_iter().take(max_pages).enumerate() {
        let url = format!("{POE2DB_BASE}/us/{slug}");
        if idx > 0 && delay_ms > 0 {
            thread::sleep(Duration::from_millis(delay_ms));
        }

        let html = match client.get(&url).send().and_then(|r| r.error_for_status()) {
            Ok(resp) => match resp.text() {
                Ok(t) => t,
                Err(e) => {
                    tracing::warn!("Failed reading body for {url}: {e}");
                    pages_skipped += 1;
                    continue;
                }
            },
            Err(e) => {
                tracing::warn!("Skipping {url}: {e}");
                pages_skipped += 1;
                continue;
            }
        };

        let Some(json_str) = extract_modsview_json(&html) else {
            pages_skipped += 1;
            continue;
        };

        let val: Value = match serde_json::from_str(json_str) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("Failed parsing ModsView JSON for {slug}: {e}");
                pages_skipped += 1;
                continue;
            }
        };

        let (title, content, mod_count) = format_modsview_document(&slug, &val);
        if mod_count == 0 {
            pages_skipped += 1;
            continue;
        }
        total_mods_parsed += mod_count;
        records.push(WikiPageRecord {
            patch_id: patch_id.to_string(),
            title,
            category: "poe2db:Modifiers".to_string(),
            url,
            content,
            raw_json: Some(
                serde_json::json!({
                    "slug": slug,
                    "mods_parsed": mod_count,
                })
                .to_string(),
            ),
        });

        if (idx + 1) % 15 == 0 {
            tracing::info!(
                "poe2db.tw modifiers progress: {}/{} fetched ({} docs, {} mods)...",
                idx + 1,
                pages_discovered.min(max_pages),
                records.len(),
                total_mods_parsed
            );
        }
    }

    let pages_ingested = kb.upsert_wiki_pages(&records)?;

    let mut catalog_pages_fetched = 0usize;
    let mut catalog_cards_parsed = 0usize;
    let mut catalog_docs_ingested = 0usize;

    if include_catalogs {
        tracing::info!(
            "Ingesting {} structured poe2db.tw catalog pages (Uniques, Gems, Omens, Anoints, Bases...)...",
            POE2DB_CATALOG_PAGES.len()
        );
        let mut catalog_records: Vec<WikiPageRecord> = Vec::new();
        let mut seen_titles: HashSet<String> = HashSet::new();

        for (idx, &(slug, category, individual)) in POE2DB_CATALOG_PAGES.iter().enumerate() {
            if delay_ms > 0 {
                thread::sleep(Duration::from_millis(delay_ms));
            }
            let url = format!("{POE2DB_BASE}/us/{slug}");
            let html = match client.get(&url).send().and_then(|r| r.error_for_status()) {
                Ok(resp) => match resp.text() {
                    Ok(t) => t,
                    Err(e) => {
                        tracing::warn!("Failed reading catalog {url}: {e}");
                        pages_skipped += 1;
                        continue;
                    }
                },
                Err(e) => {
                    tracing::warn!("Skipping catalog {url}: {e}");
                    pages_skipped += 1;
                    continue;
                }
            };
            catalog_pages_fetched += 1;

            let cards = extract_poe2db_cards(&html);
            let pretty_slug = slug.replace('_', " ");

            if !cards.is_empty() {
                catalog_cards_parsed += cards.len();
                if individual {
                    for (name, body) in cards {
                        let doc_title = format!("PoE2DB {pretty_slug}: {name}");
                        if !seen_titles.insert(doc_title.to_ascii_lowercase()) {
                            continue;
                        }
                        let content = format!(
                            "Path of Exile 2 ({pretty_slug}) — {name}\n{body}"
                        );
                        catalog_records.push(WikiPageRecord {
                            patch_id: patch_id.to_string(),
                            title: doc_title,
                            category: category.to_string(),
                            url: url.clone(),
                            content,
                            raw_json: None,
                        });
                    }
                } else {
                    for (ci, chunk) in cards.chunks(25).enumerate() {
                        let first = chunk.first().map(|(n, _)| n.as_str()).unwrap_or("");
                        let last = chunk.last().map(|(n, _)| n.as_str()).unwrap_or("");
                        let doc_title = if cards.len() <= 25 {
                            format!("PoE2DB {pretty_slug}")
                        } else {
                            format!("PoE2DB {pretty_slug} ({first} – {last}, #{})", ci + 1)
                        };
                        if !seen_titles.insert(doc_title.to_ascii_lowercase()) {
                            continue;
                        }
                        let mut content = format!(
                            "Path of Exile 2 {pretty_slug} Catalog (from poe2db.tw):\n\n"
                        );
                        for (name, body) in chunk {
                            content.push_str(&format!("== {name} ==\n{body}\n\n"));
                        }
                        catalog_records.push(WikiPageRecord {
                            patch_id: patch_id.to_string(),
                            title: doc_title,
                            category: category.to_string(),
                            url: url.clone(),
                            content,
                            raw_json: None,
                        });
                    }
                }
            } else {
                // Fallback for table-based catalogs (`Spirit_Gems`, `Meta_Skill_Gem`, `Monster`)
                let rows = extract_poe2db_tables(&html);
                if !rows.is_empty() {
                    catalog_cards_parsed += rows.len();
                    for (ci, chunk) in rows.chunks(35).enumerate() {
                        let doc_title = if rows.len() <= 35 {
                            format!("PoE2DB {pretty_slug}")
                        } else {
                            format!("PoE2DB {pretty_slug} (#{})", ci + 1)
                        };
                        if !seen_titles.insert(doc_title.to_ascii_lowercase()) {
                            continue;
                        }
                        let content = format!(
                            "Path of Exile 2 {pretty_slug} Reference Table (from poe2db.tw):\n\n{}",
                            chunk.join("\n")
                        );
                        catalog_records.push(WikiPageRecord {
                            patch_id: patch_id.to_string(),
                            title: doc_title,
                            category: category.to_string(),
                            url: url.clone(),
                            content,
                            raw_json: None,
                        });
                    }
                }
            }

            if (idx + 1) % 10 == 0 || idx + 1 == POE2DB_CATALOG_PAGES.len() {
                tracing::info!(
                    "poe2db.tw catalogs progress: {}/{} fetched ({} items parsed, {} docs ready)...",
                    idx + 1,
                    POE2DB_CATALOG_PAGES.len(),
                    catalog_cards_parsed,
                    catalog_records.len()
                );
            }
        }

        if !catalog_records.is_empty() {
            catalog_docs_ingested = kb.upsert_wiki_pages(&catalog_records)?;
        }
    }

    Ok(Poe2DbIngestReport {
        pages_discovered,
        pages_ingested,
        total_mods_parsed,
        catalog_pages_fetched,
        catalog_docs_ingested,
        catalog_cards_parsed,
        pages_skipped,
    })
}

/// Parses `poe2db.tw`'s uniform Bootstrap item/gem/keyword card DOM:
/// `<div class="flex-grow-1 ms-2">...</div>`, deduplicating cards shown across multiple tabs.
pub fn extract_poe2db_cards(html: &str) -> Vec<(String, String)> {
    const MARKER: &str = r#"<div class="flex-grow-1 ms-2">"#;
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut search_from = 0usize;

    while let Some(rel) = html[search_from..].find(MARKER) {
        let start = search_from + rel + MARKER.len();
        let Some(end) = find_matching_div_end(html, start) else {
            break;
        };
        search_from = end;
        let inner = &html[start..end];

        if let Some((title, body)) = parse_single_card_html(inner) {
            let dedup_key = format!(
                "{}|{}",
                title.to_ascii_lowercase(),
                body.chars().take(80).collect::<String>().to_ascii_lowercase()
            );
            if seen.insert(dedup_key) {
                out.push((title, body));
            }
        }
    }
    out
}

fn find_matching_div_end(html: &str, inner_start: usize) -> Option<usize> {
    let bytes = html.as_bytes();
    let mut i = inner_start;
    let mut depth = 1i32;

    while i + 4 < bytes.len() {
        if bytes[i] == b'<' {
            if bytes[i + 1..].starts_with(b"div")
                && matches!(
                    bytes.get(i + 4),
                    Some(b' ' | b'>' | b'\t' | b'\n' | b'\r')
                )
            {
                depth += 1;
                i += 4;
                continue;
            }
            if bytes[i + 1..].starts_with(b"/div>") {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
                i += 6;
                continue;
            }
        }
        i += 1;
    }
    None
}

fn parse_single_card_html(inner: &str) -> Option<(String, String)> {
    // Convert block boundaries into newlines so each property/mod stays on its own clean line
    let block_marked = inner
        .replace("</div>", "\n")
        .replace("</p>", "\n")
        .replace("</li>", "\n")
        .replace("<br />", "\n")
        .replace("<br/>", "\n")
        .replace("<br>", "\n")
        .replace("</tr>", "\n")
        .replace("</td>", " | ");

    let lines: Vec<String> = block_marked
        .lines()
        .map(clean_html_text)
        .filter(|l| {
            let t = l.trim();
            !t.is_empty() && t != "|" && !t.starts_with("Search")
        })
        .collect();

    if lines.is_empty() {
        return None;
    }

    let title = lines[0].trim_matches('|').trim().to_string();
    if title.len() < 2 || title.contains("[DNT]") || title.contains("[UNUSED]") {
        return None;
    }

    // Deduplicate repeated lines inside a card while keeping order
    let mut body_lines = Vec::new();
    let mut prev = title.as_str();
    for line in lines.iter().skip(1) {
        let cleaned = line.trim().trim_matches('|').trim();
        if cleaned.is_empty() || cleaned == prev {
            continue;
        }
        body_lines.push(cleaned.to_string());
        prev = cleaned;
    }

    if body_lines.is_empty() {
        return None;
    }
    Some((title, body_lines.join("\n")))
}

/// Parses clean text rows from HTML `<table>` sections on table-driven `poe2db.tw` pages
/// (`Spirit_Gems`, `Meta_Skill_Gem`, `Monster`).
pub fn extract_poe2db_tables(html: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut rest = html;

    while let Some(t_start) = rest.find("<table") {
        let after = &rest[t_start..];
        let Some(t_end) = after.find("</table>") else {
            break;
        };
        let table_html = &after[..t_end];
        rest = &after[t_end + 8..];

        // Extract headers from <th>
        let mut headers = Vec::new();
        let mut hr = table_html;
        while let Some(hs) = hr.find("<th") {
            let h_after = &hr[hs..];
            let Some(gt) = h_after.find('>') else {
                break;
            };
            let Some(he) = h_after[gt + 1..].find("</th>") else {
                break;
            };
            let cell = clean_html_text(&h_after[gt + 1..gt + 1 + he]);
            headers.push(cell);
            hr = &h_after[gt + 1 + he + 5..];
            if headers.len() >= 12 {
                break;
            }
        }

        // Extract rows from <tbody> (or full table if no <tbody>)
        let body_html = table_html
            .find("<tbody")
            .map(|i| &table_html[i..])
            .unwrap_or(table_html);

        let mut rr = body_html;
        while let Some(rs) = rr.find("<tr") {
            let r_after = &rr[rs..];
            let Some(re) = r_after.find("</tr>") else {
                break;
            };
            let row_html = &r_after[..re];
            rr = &r_after[re + 5..];

            let mut cells = Vec::new();
            let mut cr = row_html;
            while let Some(cs) = cr.find("<td") {
                let c_after = &cr[cs..];
                let Some(gt) = c_after.find('>') else {
                    break;
                };
                let Some(ce) = c_after[gt + 1..].find("</td>") else {
                    break;
                };
                let text = clean_html_text(&c_after[gt + 1..gt + 1 + ce]);
                cells.push(text);
                cr = &c_after[gt + 1 + ce + 5..];
            }

            let non_empty: Vec<(usize, &str)> = cells
                .iter()
                .enumerate()
                .filter_map(|(i, c)| {
                    let t = c.trim();
                    if t.is_empty() { None } else { Some((i, t)) }
                })
                .collect();
            if non_empty.is_empty() {
                continue;
            }

            let mut parts = Vec::new();
            for (ci, (col_idx, val)) in non_empty.iter().enumerate() {
                if ci == 0 {
                    parts.push(format!("**{val}**"));
                } else if let Some(h) = headers.get(*col_idx).filter(|h| !h.is_empty()) {
                    parts.push(format!("{h}: {val}"));
                } else {
                    parts.push((*val).to_string());
                }
            }
            let line = format!("- {}", parts.join(" | "));
            if line.len() >= 14
                && !line.contains("[DNT]")
                && !line.contains("[UNUSED]")
                && seen.insert(line.to_ascii_lowercase())
            {
                out.push(line);
            }
        }
    }
    out
}

/// Extracts unique item base slugs from `href="/us/<Slug>#ModifiersCalc"` links.
fn extract_modifier_slugs(html: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let needle = "href=\"/us/";
    let mut rest = html;
    while let Some(pos) = rest.find(needle) {
        let after = &rest[pos + needle.len()..];
        let Some(end_quote) = after.find('"') else {
            break;
        };
        let target = &after[..end_quote];
        if let Some(slug) = target.strip_suffix("#ModifiersCalc")
            && !slug.is_empty()
            && !slug.contains('/')
            && !slug.contains('?')
            && seen.insert(slug.to_string())
        {
            out.push(slug.to_string());
        }
        rest = &after[end_quote..];
    }
    out
}

/// Extracts the JSON object passed to `new ModsView({...})` in a poe2db.tw page.
fn extract_modsview_json(html: &str) -> Option<&str> {
    let marker = "new ModsView(";
    let start_marker = html.find(marker)?;
    let after = &html[start_marker + marker.len()..];
    let open_brace = after.find('{')?;
    let s = &after[open_brace..];

    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(&s[..=i]);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn format_modsview_document(slug: &str, root: &Value) -> (String, String, usize) {
    let base_cn = root
        .get("baseitem")
        .and_then(|b| b.get("cn"))
        .and_then(Value::as_str)
        .unwrap_or(slug);
    let base_tags = root
        .get("baseitem")
        .and_then(|b| b.get("tags"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let pretty_slug = slug.replace('_', " ");
    let title = if base_tags.is_empty() {
        format!("PoE2DB Modifiers: {pretty_slug}")
    } else {
        format!("PoE2DB Modifiers: {pretty_slug} ({base_cn}, {base_tags})")
    };

    let mut out = String::new();
    out.push_str(&format!(
        "Path of Exile 2 Item Modifier Pool for {pretty_slug} (Class: {base_cn}{}).\n\n",
        if base_tags.is_empty() {
            String::new()
        } else {
            format!(", Attribute/Tags: {base_tags}")
        }
    ));

    let sections: &[(&str, &str)] = &[
        ("normal", "Base Explicit Modifiers"),
        ("desecrated", "Desecrated Modifiers"),
        ("essence", "Essence Modifiers"),
        ("perfect_essence", "Perfect Essence Modifiers"),
        ("corrupted", "Vaal Corrupted Enchantments"),
        ("socketable", "Runes & Soul Core Socketable Modifiers"),
        ("bonded", "Bonded Modifiers"),
        ("enchant", "Enchantments"),
        ("breach_otherworldly", "Breach Otherworldly Modifiers"),
        ("breach_minion", "Breach Minion Modifiers"),
        ("breach_caster", "Breach Caster Modifiers"),
    ];

    let mut total_mods = 0usize;

    for &(key, label) in sections {
        let Some(arr) = root.get(key).and_then(Value::as_array) else {
            continue;
        };
        if arr.is_empty() {
            continue;
        }

        let mut prefixes: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut suffixes: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut other_mods: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for item in arr {
            let Some(stat_html) = item.get("str").and_then(Value::as_str) else {
                continue;
            };
            let stat = clean_html_text(stat_html);
            if stat.is_empty() {
                continue;
            }
            let name = clean_html_text(item.get("Name").and_then(Value::as_str).unwrap_or(""));
            let ilvl = item.get("Level").and_then(Value::as_str).unwrap_or("1");
            let weight = item
                .get("DropChance")
                .and_then(Value::as_str)
                .unwrap_or("0");
            let gen_id = item
                .get("ModGenerationTypeID")
                .and_then(Value::as_str)
                .unwrap_or("");
            let family = item
                .get("ModFamilyList")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_str)
                .unwrap_or("General")
                .to_string();
            let tags: Vec<&str> = item
                .get("fossil_no")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();

            let tag_str = if tags.is_empty() {
                String::new()
            } else {
                format!(" [tags: {}]", tags.join(", "))
            };
            let name_str = if name.is_empty() {
                String::new()
            } else {
                format!(" ({name})")
            };
            let line = format!("- iLvL {ilvl} | w={weight} | {stat}{name_str}{tag_str}");
            total_mods += 1;

            match gen_id {
                "1" => prefixes.entry(family).or_default().push(line),
                "2" => suffixes.entry(family).or_default().push(line),
                _ => other_mods.entry(family).or_default().push(line),
            }
        }

        if !prefixes.is_empty() {
            out.push_str(&format!("## {label} — Prefixes\n"));
            for (fam, lines) in prefixes {
                out.push_str(&format!("### {fam}\n"));
                for l in lines {
                    out.push_str(&l);
                    out.push('\n');
                }
            }
            out.push('\n');
        }
        if !suffixes.is_empty() {
            out.push_str(&format!("## {label} — Suffixes\n"));
            for (fam, lines) in suffixes {
                out.push_str(&format!("### {fam}\n"));
                for l in lines {
                    out.push_str(&l);
                    out.push('\n');
                }
            }
            out.push('\n');
        }
        if !other_mods.is_empty() {
            out.push_str(&format!("## {label}\n"));
            for (fam, lines) in other_mods {
                out.push_str(&format!("### {fam}\n"));
                for l in lines {
                    out.push_str(&l);
                    out.push('\n');
                }
            }
            out.push('\n');
        }
    }

    (title, out, total_mods)
}

fn clean_html_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    let mut prev_space = false;

    let normalized = input
        .replace("<br/>", "; ")
        .replace("<br />", "; ")
        .replace("<br>", "; ")
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#039;", "'")
        .replace('\u{2014}', "-")
        .replace('\u{2013}', "-");

    for ch in normalized.chars() {
        match ch {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => {
                if ch.is_whitespace() {
                    if !prev_space {
                        out.push(' ');
                        prev_space = true;
                    }
                } else {
                    out.push(ch);
                    prev_space = false;
                }
            }
            _ => {}
        }
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_slugs_and_cleans_modsview_html() {
        let html = r#"<a href="/us/Body_Armours_str#ModifiersCalc">Str</a><a href="/us/Rings#ModifiersCalc">Ring</a>"#;
        assert_eq!(
            extract_modifier_slugs(html),
            vec!["Body_Armours_str", "Rings"]
        );
        let cleaned = clean_html_text(
            "<span class='mod-value'>+(13<span class=\"ndash\">—</span>16)</span> to <span>Strength</span>",
        );
        assert_eq!(cleaned, "+(13-16) to Strength");
    }

    #[test]
    fn extracts_poe2db_unique_and_omen_cards() {
        let html = r#"
        <div class="col"><div class="d-flex border-top rounded">
          <div class="flex-shrink-0"><img src="x.webp" /></div>
          <div class="flex-grow-1 ms-2">
            <div><a href="/us/Winters_Bite"><span class="uniqueName">Winter's Bite</span> <span class="uniqueTypeLine">Glass Shank</span></a></div>
            <div>Daggers</div>
            <div class="requirements">Requires: <span class="colourDefault">Level 1</span></div>
            <div class="explicitMod">No <span>Physical</span> Damage</div>
            <div class="explicitMod">Adds <span class='mod-value'>(8<span class="ndash">—</span>10)</span> to <span class='mod-value'>(15<span class="ndash">—</span>18)</span> Cold Damage</div>
          </div>
        </div></div>
        "#;
        let cards = extract_poe2db_cards(html);
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].0, "Winter's Bite Glass Shank");
        assert!(cards[0].1.contains("Daggers"));
        assert!(cards[0].1.contains("Adds (8-10) to (15-18) Cold Damage"));
    }

    #[test]
    fn extracts_poe2db_html_tables() {
        let html = r#"
        <table><thead><tr><th>Name</th><th>Spirit</th><th>Description</th></tr></thead>
        <tbody><tr><td><a href="/us/Herald_of_Ice">Herald of Ice</a></td><td>30</td><td>Shattered enemies explode dealing Cold damage.</td></tr></tbody></table>
        "#;
        let rows = extract_poe2db_tables(html);
        assert_eq!(rows.len(), 1);
        assert!(rows[0].contains("**Herald of Ice**"));
        assert!(rows[0].contains("Spirit: 30"));
    }
}
