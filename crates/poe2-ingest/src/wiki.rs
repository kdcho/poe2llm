//! Polite client for `poe2wiki.net` MediaWiki API (`action=query`, `categorymembers`, and paginated `cargoquery`).

use std::collections::HashSet;
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result};
use poe2_kb::WikiPageRecord;
use serde_json::Value;

pub const POE2_WIKI_API: &str = "https://www.poe2wiki.net/w/api.php";

/// Core PoE2 mechanics & system articles always included in every crawl.
pub const STARTER_WIKI_PAGES: &[(&str, &str)] = &[
    ("Spirit", "Mechanics"),
    ("Skill gem", "Mechanics"),
    ("Support gem", "Mechanics"),
    ("Gem", "Mechanics"),
    ("Damage conversion", "Mechanics"),
    ("Damage", "Mechanics"),
    ("Hit", "Mechanics"),
    ("Critical hit", "Mechanics"),
    ("Armour", "Mechanics"),
    ("Evasion", "Mechanics"),
    ("Energy shield", "Mechanics"),
    ("Block", "Mechanics"),
    ("Resistance", "Mechanics"),
    ("Dodge roll", "Mechanics"),
    ("Ailment", "Mechanics"),
    ("Ignite", "Mechanics"),
    ("Freeze", "Mechanics"),
    ("Chill", "Mechanics"),
    ("Shock", "Mechanics"),
    ("Electrocute", "Mechanics"),
    ("Bleed", "Mechanics"),
    ("Poison", "Mechanics"),
    ("Stun", "Mechanics"),
    ("Heavy stun", "Mechanics"),
    ("Pin", "Mechanics"),
    ("Flask", "Mechanics"),
    ("Charm", "Mechanics"),
    ("Passive skill", "Mechanics"),
    ("Ascendancy class", "Mechanics"),
    ("Character class", "Mechanics"),
    ("Weapon set", "Mechanics"),
    ("Unique item", "Items"),
    ("Crafting", "Crafting"),
    ("Currency", "Items"),
    ("Rune", "Crafting"),
    ("Soul Core", "Crafting"),
    ("Omen", "Crafting"),
    ("Essence", "Crafting"),
    ("Atlas of Worlds", "Endgame"),
    ("Waystone", "Endgame"),
    ("Breach", "Endgame"),
    ("Delirium", "Endgame"),
    ("Ritual", "Endgame"),
    ("Expedition", "Endgame"),
    ("Trial of the Sekhemas", "Endgame"),
    ("Trial of Chaos", "Endgame"),
    ("Act 1", "Campaign"),
    ("Act 2", "Campaign"),
    ("Act 3", "Campaign"),
];

/// High-value PoE2 wiki categories for the deep targeted crawl (~200-400 articles).
pub const DEEP_CRAWL_CATEGORIES: &[(&str, &str)] = &[
    ("Category:Game mechanics", "Mechanics"),
    ("Category:Damage", "Mechanics"),
    ("Category:Defences", "Mechanics"),
    ("Category:Ailments", "Mechanics"),
    ("Category:Status effects", "Mechanics"),
    ("Category:Crafting", "Crafting"),
    ("Category:Currency", "Items"),
    ("Category:Ascendancy classes", "Classes"),
    ("Category:Character classes", "Classes"),
    ("Category:Endgame", "Endgame"),
    ("Category:Bosses", "Bosses"),
    ("Category:Pinnacle bosses", "Bosses"),
    ("Category:Acts", "Campaign"),
    ("Category:Quests", "Campaign"),
    ("Category:Lore", "Lore"),
    ("Category:League mechanics", "Endgame"),
    ("Category:Keystone passive skills", "Passives"),
];

pub struct WikiClient {
    http: reqwest::blocking::Client,
}

impl WikiClient {
    pub fn new() -> Result<Self> {
        let http = reqwest::blocking::Client::builder()
            .user_agent("poe2llm/0.1 (local Path of Exile 2 research tool; polite rate-limited)")
            .timeout(Duration::from_secs(30))
            .build()?;
        Ok(Self { http })
    }

    /// Lists main-namespace page titles belonging to a MediaWiki category.
    pub fn list_category_members(&self, category: &str, limit: usize) -> Result<Vec<String>> {
        let lim = limit.min(200).to_string();
        let resp: Value = self
            .http
            .get(POE2_WIKI_API)
            .query(&[
                ("action", "query"),
                ("format", "json"),
                ("formatversion", "2"),
                ("list", "categorymembers"),
                ("cmtitle", category),
                ("cmnamespace", "0"),
                ("cmtype", "page"),
                ("cmlimit", lim.as_str()),
            ])
            .send()
            .with_context(|| format!("Failed to list category `{category}`"))?
            .error_for_status()?
            .json()?;

        let mut titles = Vec::new();
        if let Some(arr) = resp
            .get("query")
            .and_then(|q| q.get("categorymembers"))
            .and_then(|m| m.as_array())
        {
            for item in arr {
                if let Some(t) = item.get("title").and_then(|v| v.as_str()) {
                    titles.push(t.to_string());
                }
            }
        }
        thread::sleep(Duration::from_millis(180));
        Ok(titles)
    }

    /// Paginates `list=allpages` (`apnamespace=0`, `apfilterredir=nonredirects`) to discover
    /// every real English article on `poe2wiki.net` (~6,500 articles), keeping `STARTER_WIKI_PAGES`
    /// prioritized with their curated categories.
    pub fn discover_all_articles(&self, max_articles: usize) -> Vec<(String, String)> {
        let mut seen: HashSet<String> = HashSet::new();
        let mut out: Vec<(String, String)> = Vec::new();

        for &(title, cat) in STARTER_WIKI_PAGES {
            if out.len() >= max_articles {
                break;
            }
            if seen.insert(title.to_ascii_lowercase()) {
                out.push((title.to_string(), cat.to_string()));
            }
        }

        let mut apcontinue: Option<String> = None;
        while out.len() < max_articles {
            let mut params: Vec<(&str, String)> = vec![
                ("action", "query".into()),
                ("format", "json".into()),
                ("formatversion", "2".into()),
                ("list", "allpages".into()),
                ("apnamespace", "0".into()),
                ("apfilterredir", "nonredirects".into()),
                ("aplimit", "500".into()),
            ];
            if let Some(ref cont) = apcontinue {
                params.push(("apcontinue", cont.clone()));
            }

            let resp: Value = match self
                .http
                .get(POE2_WIKI_API)
                .query(&params)
                .send()
                .and_then(|r| r.error_for_status())
                .and_then(|r| r.json())
            {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!("allpages pagination stopped early: {e}");
                    break;
                }
            };

            let Some(arr) = resp
                .get("query")
                .and_then(|q| q.get("allpages"))
                .and_then(|p| p.as_array())
            else {
                break;
            };

            for item in arr {
                if out.len() >= max_articles {
                    break;
                }
                let Some(title) = item.get("title").and_then(Value::as_str) else {
                    continue;
                };
                if title.starts_with("Version ") || title.ends_with("/history") {
                    // Still keep major patch notes like Version 0.1.0, skip minor hotfix stubs
                    if title.matches('.').count() >= 3 || title.contains("hotfix") {
                        continue;
                    }
                }
                if seen.insert(title.to_ascii_lowercase()) {
                    let cat = infer_wiki_category(title);
                    out.push((title.to_string(), cat.to_string()));
                }
            }

            apcontinue = resp
                .get("continue")
                .and_then(|c| c.get("apcontinue"))
                .and_then(Value::as_str)
                .map(str::to_string);
            if apcontinue.is_none() {
                break;
            }
            thread::sleep(Duration::from_millis(180));
        }

        out
    }

    /// Fetches full wikitext content for a batch of wiki page titles via MediaWiki `action=query`.
    pub fn fetch_pages(
        &self,
        patch_id: &str,
        titles_with_category: &[(String, String)],
    ) -> Result<Vec<WikiPageRecord>> {
        let mut results = Vec::new();
        let total_batches = titles_with_category.len().div_ceil(40);

        for (bi, chunk) in titles_with_category.chunks(40).enumerate() {
            let titles_param = chunk
                .iter()
                .map(|(t, _)| t.as_str())
                .collect::<Vec<_>>()
                .join("|");

            let resp_opt: Option<Value> = {
                let mut val = None;
                for attempt in 0..3 {
                    match self
                        .http
                        .get(POE2_WIKI_API)
                        .query(&[
                            ("action", "query"),
                            ("format", "json"),
                            ("formatversion", "2"),
                            ("redirects", "1"),
                            ("prop", "revisions"),
                            ("rvprop", "content"),
                            ("rvslots", "main"),
                            ("titles", titles_param.as_str()),
                        ])
                        .send()
                        .and_then(|r| r.error_for_status())
                        .and_then(|r| r.json::<Value>())
                    {
                        Ok(v) => {
                            val = Some(v);
                            break;
                        }
                        Err(e) => {
                            tracing::warn!(
                                "poe2wiki batch {}/{} attempt {} failed: {e}",
                                bi + 1,
                                total_batches,
                                attempt + 1
                            );
                            thread::sleep(Duration::from_millis(800 * (attempt as u64 + 1)));
                        }
                    }
                }
                val
            };
            let Some(resp) = resp_opt else {
                continue;
            };

            let Some(pages) = resp
                .get("query")
                .and_then(|q| q.get("pages"))
                .and_then(|p| p.as_array())
            else {
                continue;
            };

            for page in pages {
                if page.get("missing").and_then(|v| v.as_bool()).unwrap_or(false) {
                    continue;
                }
                let title = page
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Unknown")
                    .to_string();
                let raw_wikitext = page
                    .get("revisions")
                    .and_then(|r| r.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|rev| rev.get("slots"))
                    .and_then(|slots| slots.get("main"))
                    .and_then(|m| m.get("content"))
                    .and_then(|c| c.as_str())
                    .unwrap_or("");

                if raw_wikitext.is_empty() {
                    continue;
                }

                let category = chunk
                    .iter()
                    .find(|(t, _)| t.eq_ignore_ascii_case(&title))
                    .map(|(_, c)| c.as_str())
                    .unwrap_or("Wiki")
                    .to_string();

                let clean_text = strip_wikitext_light(raw_wikitext);
                if clean_text.len() < 40 {
                    continue;
                }
                let url = format!("https://www.poe2wiki.net/wiki/{}", title.replace(' ', "_"));

                results.push(WikiPageRecord {
                    patch_id: patch_id.to_string(),
                    title,
                    category,
                    url,
                    content: clean_text,
                    raw_json: None,
                });
            }

            if (bi + 1) % 25 == 0 || bi + 1 == total_batches {
                tracing::info!(
                    "poe2wiki.net fetch progress: batch {}/{} ({} clean articles collected)...",
                    bi + 1,
                    total_batches,
                    results.len()
                );
            }

            thread::sleep(Duration::from_millis(200));
        }

        Ok(results)
    }

    /// Paginates `action=cargoquery` to fetch Unique Items and Skill/Support Gems from `poe2wiki.net`.
    pub fn fetch_cargo_items(
        &self,
        patch_id: &str,
        where_clause: &str,
        category_label: &str,
        title_prefix: &str,
        max_rows: usize,
    ) -> Result<Vec<WikiPageRecord>> {
        let mut records = Vec::new();
        let mut offset = 0usize;
        let page_size = 250usize;

        while records.len() < max_rows {
            let take = page_size.min(max_rows - records.len());
            let limit_str = take.to_string();
            let offset_str = offset.to_string();

            let resp: Value = self
                .http
                .get(POE2_WIKI_API)
                .query(&[
                    ("action", "cargoquery"),
                    ("format", "json"),
                    ("tables", "items"),
                    ("fields", "name,class,rarity,drop_level,flavour_text,explicit_stat_text,implicit_stat_text"),
                    ("where", where_clause),
                    ("limit", limit_str.as_str()),
                    ("offset", offset_str.as_str()),
                ])
                .send()
                .context("Failed to call poe2wiki.net Cargo API")?
                .error_for_status()?
                .json()
                .context("Failed to parse Cargo JSON response")?;

            let Some(rows) = resp.get("cargoquery").and_then(|c| c.as_array()) else {
                break;
            };
            if rows.is_empty() {
                break;
            }
            let batch_len = rows.len();

            for row in rows {
                let Some(t) = row.get("title") else {
                    continue;
                };
                let name = t
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if name.is_empty() {
                    continue;
                }
                let class = t.get("class").and_then(|v| v.as_str()).unwrap_or("");
                let drop_level = t.get("drop level").and_then(|v| v.as_str()).unwrap_or("");
                let implicits = clean_cargo_html(
                    t.get("implicit stat text")
                        .and_then(|v| v.as_str())
                        .unwrap_or(""),
                );
                let explicits = clean_cargo_html(
                    t.get("explicit stat text")
                        .and_then(|v| v.as_str())
                        .unwrap_or(""),
                );
                let flavour = clean_cargo_html(
                    t.get("flavour text")
                        .and_then(|v| v.as_str())
                        .unwrap_or(""),
                );

                let mut parts = vec![format!("{title_prefix}{name} ({class}, drop level {drop_level})")];
                if !implicits.trim().is_empty() {
                    parts.push(format!("Implicit: {implicits}"));
                }
                if !explicits.trim().is_empty() {
                    parts.push(format!("Stats: {explicits}"));
                }
                if !flavour.trim().is_empty() {
                    parts.push(format!("Flavour: {flavour}"));
                }
                let content = parts.join("\n");
                let url = format!("https://www.poe2wiki.net/wiki/{}", name.replace(' ', "_"));

                records.push(WikiPageRecord {
                    patch_id: patch_id.to_string(),
                    title: format!("{title_prefix}{name}"),
                    category: category_label.to_string(),
                    url,
                    content,
                    raw_json: Some(serde_json::to_string(t)?),
                });
            }

            offset += batch_len;
            if batch_len < take {
                break;
            }
            thread::sleep(Duration::from_millis(220));
        }

        Ok(records)
    }

    /// Collects deduplicated titles from starter list + `DEEP_CRAWL_CATEGORIES` up to `max_articles`.
    pub fn discover_deep_titles(&self, max_articles: usize) -> Vec<(String, String)> {
        let mut seen: HashSet<String> = HashSet::new();
        let mut out: Vec<(String, String)> = Vec::new();

        for &(title, cat) in STARTER_WIKI_PAGES {
            if seen.insert(title.to_ascii_lowercase()) {
                out.push((title.to_string(), cat.to_string()));
            }
        }

        for &(cat_title, cat_label) in DEEP_CRAWL_CATEGORIES {
            if out.len() >= max_articles {
                break;
            }
            match self.list_category_members(cat_title, 45) {
                Ok(members) => {
                    for title in members {
                        if out.len() >= max_articles {
                            break;
                        }
                        if seen.insert(title.to_ascii_lowercase()) {
                            out.push((title, cat_label.to_string()));
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!("Skipping category `{cat_title}`: {e}");
                }
            }
        }

        out
    }
}

fn clean_cargo_html(s: &str) -> String {
    s.replace("&lt;br&gt;", "; ")
        .replace("&lt;br/&gt;", "; ")
        .replace("&lt;br /&gt;", "; ")
        .replace("<br>", "; ")
        .replace("<br/>", "; ")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#039;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
}

fn infer_wiki_category(title: &str) -> &'static str {
    let l = title.to_ascii_lowercase();
    if l.starts_with("version ") {
        "PatchNotes"
    } else if l.contains("support") {
        "SupportGem"
    } else if l.contains("orb") || l.contains("essence") || l.contains("omen") || l.contains("rune") {
        "Crafting"
    } else if l.contains("act ") || l.contains("quest") {
        "Campaign"
    } else {
        "Wiki"
    }
}

/// Lightweight wikitext cleanup preserving section headings (`== ... ==`), full paragraphs,
/// and inline display text from PoE Wiki templates (`{{il|Chaos Orb}}`, `{{sl|Fireball}}`,
/// `{{c|mod|+50 to Life}}`, `{{Passive skill|...}}`, `{{Keyword|...}}`).
fn strip_wikitext_light(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;

    while i < chars.len() {
        if i + 1 < chars.len() && chars[i] == '{' && chars[i + 1] == '{' {
            // Find matching closing `}}` tracking nested templates
            let mut depth = 1usize;
            let start = i + 2;
            let mut j = start;
            while j + 1 < chars.len() && depth > 0 {
                if chars[j] == '{' && chars[j + 1] == '{' {
                    depth += 1;
                    j += 2;
                } else if chars[j] == '}' && chars[j + 1] == '}' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    j += 2;
                } else {
                    j += 1;
                }
            }
            if depth == 0 {
                let inner: String = chars[start..j].iter().collect();
                if let Some(inline_text) = extract_inline_template_text(&inner) {
                    out.push_str(&inline_text);
                }
                i = j + 2;
                continue;
            }
            i += 2;
            continue;
        }

        // Strip HTML comments <!-- ... -->
        if i + 3 < chars.len()
            && chars[i] == '<'
            && chars[i + 1] == '!'
            && chars[i + 2] == '-'
            && chars[i + 3] == '-'
        {
            i += 4;
            while i + 2 < chars.len()
                && !(chars[i] == '-' && chars[i + 1] == '-' && chars[i + 2] == '>')
            {
                i += 1;
            }
            i = (i + 3).min(chars.len());
            continue;
        }

        // Strip MediaWiki <ref ...>...</ref> and <ref .../> citation footnotes
        if i + 3 < chars.len()
            && chars[i] == '<'
            && chars[i + 1].eq_ignore_ascii_case(&'r')
            && chars[i + 2].eq_ignore_ascii_case(&'e')
            && chars[i + 3].eq_ignore_ascii_case(&'f')
            && (i + 4 == chars.len()
                || chars[i + 4] == '>'
                || chars[i + 4] == '/'
                || chars[i + 4].is_whitespace())
        {
            i += 4;
            let mut self_closing = false;
            while i < chars.len() && chars[i] != '>' {
                if chars[i] == '/' && i + 1 < chars.len() && chars[i + 1] == '>' {
                    self_closing = true;
                }
                i += 1;
            }
            if i < chars.len() {
                i += 1;
            }
            if !self_closing {
                while i + 5 < chars.len() {
                    if chars[i] == '<'
                        && chars[i + 1] == '/'
                        && chars[i + 2].eq_ignore_ascii_case(&'r')
                        && chars[i + 3].eq_ignore_ascii_case(&'e')
                        && chars[i + 4].eq_ignore_ascii_case(&'f')
                        && chars[i + 5] == '>'
                    {
                        i += 6;
                        break;
                    }
                    i += 1;
                }
            }
            continue;
        }

        // Convert [[Target|Label]] -> Label and [[Target]] -> Target
        if i + 1 < chars.len() && chars[i] == '[' && chars[i + 1] == '[' {
            let start = i + 2;
            let mut end = start;
            while end + 1 < chars.len() && !(chars[end] == ']' && chars[end + 1] == ']') {
                end += 1;
            }
            if end + 1 < chars.len() {
                let inner: String = chars[start..end].iter().collect();
                if !inner.starts_with("File:")
                    && !inner.starts_with("Image:")
                    && !inner.starts_with("Category:")
                {
                    let display = inner.rsplit('|').next().unwrap_or(&inner);
                    out.push_str(display);
                }
                i = end + 2;
                continue;
            }
        }

        if chars[i] == '\'' && i + 1 < chars.len() && chars[i + 1] == '\'' {
            while i < chars.len() && chars[i] == '\'' {
                i += 1;
            }
            continue;
        }

        out.push(chars[i]);
        i += 1;
    }

    out.lines()
        .map(str::trim)
        .filter(|l| {
            !l.is_empty()
                && !l.starts_with("{|")
                && !l.starts_with("|}")
                && !l.starts_with("|-")
                && !l.starts_with("[[Category:")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Extracts readable inline prose from common PoE2 Wiki templates (`{{il|...}}`, `{{sl|...}}`,
/// `{{c|mod|...}}`, `{{Passive skill|...}}`, `{{Keyword|...}}`, etc.) while dropping infoboxes.
fn extract_inline_template_text(inner: &str) -> Option<String> {
    if inner.contains('\n') || inner.len() > 240 {
        return None;
    }
    let parts: Vec<&str> = inner.split('|').map(str::trim).collect();
    let name = parts.first()?.to_ascii_lowercase();
    match name.as_str() {
        "il" | "sl" | "ml" | "al" | "ql" | "passive skill" | "keyword" | "buff" | "key" => {
            // Check named `html=` or positional 2nd/1st argument
            for &p in parts.iter().skip(1) {
                if let Some(v) = p.strip_prefix("html=")
                    && !v.trim().is_empty()
                {
                    return Some(v.trim().to_string());
                }
            }
            let pos: Vec<&str> = parts
                .iter()
                .skip(1)
                .copied()
                .filter(|p| !p.contains('=') && !p.is_empty())
                .collect();
            pos.get(1)
                .or_else(|| pos.first())
                .map(|s| (*s).to_string())
        }
        "c" | "color" => {
            // `{{c|mod|+50 to maximum Life}}` -> `+50 to maximum Life`
            let pos: Vec<&str> = parts
                .iter()
                .skip(1)
                .copied()
                .filter(|p| !p.contains('=') && !p.is_empty())
                .collect();
            pos.get(1)
                .or_else(|| pos.first())
                .map(|s| (*s).to_string())
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_inline_poe_wiki_templates_and_drops_infoboxes() {
        let raw = "{{Item|name=Chaos Orb}}\nUsing a {{il|Chaos Orb}} removes a random modifier and adds {{c|mod|+50 to maximum Life}} when casting {{sl|Fireball}} with {{Passive skill|Chaos Inoculation}}.";
        let cleaned = strip_wikitext_light(raw);
        assert!(cleaned.contains("Using a Chaos Orb removes a random modifier"));
        assert!(cleaned.contains("+50 to maximum Life"));
        assert!(cleaned.contains("Fireball"));
        assert!(cleaned.contains("Chaos Inoculation"));
        assert!(!cleaned.contains("{{Item"));
    }
}
