//! Parser & formatter for Path of Exile 2 `Metadata/StatDescriptions/*.csd` (and `.txt`) files.
//!
//! Turns internal GGG stat IDs + numeric values (e.g. `base_maximum_life`, `[50]`) into clean,
//! official English in-game tooltip strings (e.g. `"+50 to maximum Life"`).
//! Strictly keeps only the default English translation blocks and ignores localized `lang "..."`
//! sections so non-English text never leaks into our knowledge base.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct StatRangeCond {
    pub min: Option<i64>,
    pub max: Option<i64>,
}

impl StatRangeCond {
    fn parse(token: &str) -> Self {
        let t = token.trim();
        if t == "#" || t == "!0" {
            return Self {
                min: None,
                max: None,
            };
        }
        if let Some((a, b)) = t.split_once('|') {
            let min = if a == "#" || a.is_empty() {
                None
            } else {
                a.parse::<i64>().ok()
            };
            let max = if b == "#" || b.is_empty() {
                None
            } else {
                b.parse::<i64>().ok()
            };
            Self { min, max }
        } else if let Ok(v) = t.parse::<i64>() {
            Self {
                min: Some(v),
                max: Some(v),
            }
        } else {
            Self {
                min: None,
                max: None,
            }
        }
    }

    fn matches(&self, val: i64) -> bool {
        if let Some(lo) = self.min
            && val < lo
        {
            return false;
        }
        if let Some(hi) = self.max
            && val > hi
        {
            return false;
        }
        true
    }
}

#[derive(Debug, Clone)]
pub enum StatModifier {
    Negate(usize),
    DivideBy(usize, f64),
    MultiplyBy(usize, f64),
    PerMinuteToPerSecond(usize),
    MillisecondsToSeconds(usize),
    PlusOne(usize),
    CanonicalLine,
}

#[derive(Debug, Clone)]
pub struct StatDescRule {
    pub conditions: Vec<StatRangeCond>,
    pub template: String,
    pub modifiers: Vec<StatModifier>,
}

#[derive(Debug, Clone)]
pub struct StatDescEntry {
    pub stat_ids: Vec<String>,
    pub rules: Vec<StatDescRule>,
}

#[derive(Debug, Default)]
pub struct StatDescMap {
    /// Lookup by exact stat ID tuple (1-stat or multi-stat key joined by `\0`)
    by_key: HashMap<String, StatDescEntry>,
    /// Lookup by first/single stat ID for quick single-stat formatting
    by_single: HashMap<String, StatDescEntry>,
    pub files_parsed: usize,
    pub entries_parsed: usize,
}

impl StatDescMap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Selects ONLY English `.csd` (or `statdescriptions/*.txt`) files anywhere in Bundles2.
    pub fn is_english_stat_desc_path(path: &str) -> bool {
        let lower = path.replace('\\', "/").to_ascii_lowercase();
        let is_csd = lower.ends_with(".csd");
        let is_stat_txt = lower.contains("statdescription") && lower.ends_with(".txt");
        if !(is_csd || is_stat_txt) {
            return false;
        }
        const BLOCKED_LANGS: &[&str] = &[
            "/french/",
            "/german/",
            "/spanish/",
            "/russian/",
            "/portuguese/",
            "/thai/",
            "/korean/",
            "/japanese/",
            "/traditional chinese/",
            "/simplified chinese/",
            "/chinese/",
            "_french.",
            "_german.",
            "_spanish.",
            "_russian.",
        ];
        !BLOCKED_LANGS.iter().any(|l| lower.contains(l))
    }

    /// Decodes UTF-16LE (with or without BOM) or UTF-8 `.csd` bytes and merges English rules.
    pub fn parse_bytes(&mut self, bytes: &[u8]) {
        let text = decode_csd_text(bytes);
        self.parse_text(&text);
        self.files_parsed += 1;
    }

    pub fn parse_text(&mut self, text: &str) {
        let lines: Vec<&str> = text.lines().collect();
        let mut i = 0usize;

        while i < lines.len() {
            let trimmed = lines[i].trim();
            if trimmed == "description" || trimmed.starts_with("description ") {
                i += 1;
                // Skip blank lines / comments
                while i < lines.len() && lines[i].trim().is_empty() {
                    i += 1;
                }
                if i >= lines.len() {
                    break;
                }

                // Header line: `<count> <stat_id_1> [<stat_id_2> ...]`
                let header_tokens: Vec<&str> = lines[i].split_whitespace().collect();
                let Ok(stat_count) = header_tokens
                    .first()
                    .copied()
                    .unwrap_or("")
                    .parse::<usize>()
                else {
                    continue;
                };
                if stat_count == 0 || header_tokens.len() < 1 + stat_count {
                    i += 1;
                    continue;
                }
                let stat_ids: Vec<String> = header_tokens[1..1 + stat_count]
                    .iter()
                    .map(|s| s.to_string())
                    .collect();
                i += 1;

                // Skip blank lines before rule count
                while i < lines.len() && lines[i].trim().is_empty() {
                    i += 1;
                }
                if i >= lines.len() {
                    break;
                }

                // Default (English) rule count
                let rule_count = lines[i].trim().parse::<usize>().unwrap_or(0);
                i += 1;

                let mut rules = Vec::with_capacity(rule_count);
                for _ in 0..rule_count {
                    if i >= lines.len() {
                        break;
                    }
                    let rule_line = lines[i].trim();
                    i += 1;
                    if let Some(rule) = parse_rule_line(rule_line, stat_count) {
                        rules.push(rule);
                    }
                }

                // Skip any localized `lang "..."` blocks following the English block
                while i < lines.len() {
                    let lt = lines[i].trim();
                    if lt.starts_with("lang ") {
                        i += 1;
                        if i < lines.len() {
                            let skip_n = lines[i].trim().parse::<usize>().unwrap_or(0);
                            i = (i + 1 + skip_n).min(lines.len());
                        }
                    } else if lt.is_empty() {
                        i += 1;
                    } else {
                        break;
                    }
                }

                if !rules.is_empty() {
                    let entry = StatDescEntry {
                        stat_ids: stat_ids.clone(),
                        rules,
                    };
                    let key = stat_ids.join("\0");
                    self.by_key.entry(key).or_insert_with(|| entry.clone());
                    if stat_ids.len() == 1 {
                        self.by_single
                            .entry(stat_ids[0].clone())
                            .or_insert(entry);
                    }
                    self.entries_parsed += 1;
                }
            } else {
                i += 1;
            }
        }
    }

    /// Formats a single stat with a single exact value (`val`) or a min..max range (`(min, max)`).
    pub fn format_single(&self, stat_id: &str, min_val: i64, max_val: i64) -> Option<String> {
        let entry = self.by_single.get(stat_id)?;
        let probe = if min_val != 0 { min_val } else { max_val };
        let rule = entry
            .rules
            .iter()
            .find(|r| r.conditions.first().is_none_or(|c| c.matches(probe)))
            .or_else(|| entry.rules.first())?;
        let rendered = render_template(&rule.template, &[(min_val, max_val)], &rule.modifiers);
        let cleaned = clean_poe_markup(&rendered);
        if cleaned.is_empty() {
            None
        } else {
            Some(cleaned)
        }
    }

    /// Formats a group of `(stat_id, min_val, max_val)` stats, merging multi-stat descriptions
    /// (such as min+max added damage) when a multi-stat `.csd` entry matches!
    pub fn format_stat_list(&self, stats: &[(String, i64, i64)]) -> Vec<String> {
        let mut out = Vec::new();
        let mut used = vec![false; stats.len()];

        // First try 2-stat adjacent or matching pairs (very common for min/max damage ranges)
        for i in 0..stats.len() {
            if used[i] {
                continue;
            }
            if i + 1 < stats.len() && !used[i + 1] {
                let key2 = format!("{}\0{}", stats[i].0, stats[i + 1].0);
                if let Some(entry) = self.by_key.get(&key2) {
                    let v0 = if stats[i].1 != 0 { stats[i].1 } else { stats[i].2 };
                    let v1 = if stats[i + 1].1 != 0 {
                        stats[i + 1].1
                    } else {
                        stats[i + 1].2
                    };
                    let rule = entry
                        .rules
                        .iter()
                        .find(|r| {
                            r.conditions.first().is_none_or(|c| c.matches(v0))
                                && r.conditions.get(1).is_none_or(|c| c.matches(v1))
                        })
                        .or_else(|| entry.rules.first());
                    if let Some(rule) = rule {
                        let rendered = render_template(
                            &rule.template,
                            &[(stats[i].1, stats[i].2), (stats[i + 1].1, stats[i + 1].2)],
                            &rule.modifiers,
                        );
                        let cleaned = clean_poe_markup(&rendered);
                        if !cleaned.is_empty() {
                            out.push(cleaned);
                            used[i] = true;
                            used[i + 1] = true;
                            continue;
                        }
                    }
                }
            }
        }

        // Remaining single stats
        for (i, (id, lo, hi)) in stats.iter().enumerate() {
            if used[i] || (*lo == 0 && *hi == 0) {
                continue;
            }
            if let Some(s) = self.format_single(id, *lo, *hi) {
                out.push(s);
            } else {
                let pretty_id = id.replace('_', " ");
                if lo == hi {
                    out.push(format!("{pretty_id}: {lo}"));
                } else {
                    out.push(format!("{pretty_id}: ({lo}-{hi})"));
                }
            }
        }

        out
    }
}

fn decode_csd_text(bytes: &[u8]) -> String {
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    // Heuristic: UTF-16LE without BOM has many zero odd bytes in ASCII text
    if bytes.len() >= 16 && bytes.len().is_multiple_of(2) {
        let zero_odd = bytes.iter().skip(1).step_by(2).take(64).filter(|&&b| b == 0).count();
        if zero_odd >= 48 {
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            return String::from_utf16_lossy(&units);
        }
    }
    String::from_utf8_lossy(bytes).into_owned()
}

fn parse_rule_line(line: &str, stat_count: usize) -> Option<StatDescRule> {
    let first_quote = line.find('"')?;
    let cond_part = line[..first_quote].trim();
    let rest = &line[first_quote + 1..];

    // Read quoted template respecting escaped `\"` and `\n`
    let mut template = String::new();
    let mut chars = rest.chars().peekable();
    let mut consumed = 0usize;
    let mut closed = false;
    while let Some(ch) = chars.next() {
        consumed += ch.len_utf8();
        if ch == '\\' {
            if let Some(next) = chars.next() {
                consumed += next.len_utf8();
                match next {
                    'n' => template.push_str("; "),
                    '"' => template.push('"'),
                    '\\' => template.push('\\'),
                    other => template.push(other),
                }
            }
        } else if ch == '"' {
            closed = true;
            break;
        } else {
            template.push(ch);
        }
    }
    if !closed {
        return None;
    }

    let conditions: Vec<StatRangeCond> = cond_part
        .split_whitespace()
        .take(stat_count)
        .map(StatRangeCond::parse)
        .collect();

    let tail_tokens: Vec<&str> = rest[consumed..].split_whitespace().collect();
    let mut modifiers = Vec::new();
    let mut ti = 0usize;
    while ti < tail_tokens.len() {
        let tok = tail_tokens[ti];
        let next_idx = || -> usize {
            tail_tokens
                .get(ti + 1)
                .and_then(|s| s.parse::<usize>().ok())
                .map(|n| n.saturating_sub(1))
                .unwrap_or(0)
        };
        match tok {
            "negate" => {
                modifiers.push(StatModifier::Negate(next_idx()));
                ti += 2;
            }
            "divide_by_ten" => {
                modifiers.push(StatModifier::DivideBy(next_idx(), 10.0));
                ti += 2;
            }
            "divide_by_hundred" | "divide_by_one_hundred" => {
                modifiers.push(StatModifier::DivideBy(next_idx(), 100.0));
                ti += 2;
            }
            "divide_by_one_hundred_2dp" | "divide_by_one_hundred_2dp_if_required" => {
                modifiers.push(StatModifier::DivideBy(next_idx(), 100.0));
                ti += 2;
            }
            "divide_by_one_thousand" => {
                modifiers.push(StatModifier::DivideBy(next_idx(), 1000.0));
                ti += 2;
            }
            "times_twenty" => {
                modifiers.push(StatModifier::MultiplyBy(next_idx(), 20.0));
                ti += 2;
            }
            "per_minute_to_per_second"
            | "per_minute_to_per_second_2dp"
            | "per_minute_to_per_second_2dp_if_required"
            | "per_minute_to_per_second_0dp" => {
                modifiers.push(StatModifier::PerMinuteToPerSecond(next_idx()));
                ti += 2;
            }
            "milliseconds_to_seconds"
            | "milliseconds_to_seconds_2dp"
            | "milliseconds_to_seconds_2dp_if_required"
            | "milliseconds_to_seconds_0dp" => {
                modifiers.push(StatModifier::MillisecondsToSeconds(next_idx()));
                ti += 2;
            }
            "plus_one" => {
                modifiers.push(StatModifier::PlusOne(next_idx()));
                ti += 2;
            }
            "canonical_line" => {
                modifiers.push(StatModifier::CanonicalLine);
                ti += 1;
            }
            _ => {
                ti += 1;
            }
        }
    }

    Some(StatDescRule {
        conditions,
        template,
        modifiers,
    })
}

fn render_template(
    template: &str,
    ranges: &[(i64, i64)],
    modifiers: &[StatModifier],
) -> String {
    let mut vals: Vec<(f64, f64)> = ranges.iter().map(|&(a, b)| (a as f64, b as f64)).collect();
    for m in modifiers {
        match *m {
            StatModifier::Negate(idx) => {
                if let Some((a, b)) = vals.get_mut(idx) {
                    *a = -*a;
                    *b = -*b;
                    if *a > *b {
                        std::mem::swap(a, b);
                    }
                }
            }
            StatModifier::DivideBy(idx, d) => {
                if let Some((a, b)) = vals.get_mut(idx) {
                    *a /= d;
                    *b /= d;
                }
            }
            StatModifier::MultiplyBy(idx, k) => {
                if let Some((a, b)) = vals.get_mut(idx) {
                    *a *= k;
                    *b *= k;
                }
            }
            StatModifier::PerMinuteToPerSecond(idx) => {
                if let Some((a, b)) = vals.get_mut(idx) {
                    *a /= 60.0;
                    *b /= 60.0;
                }
            }
            StatModifier::MillisecondsToSeconds(idx) => {
                if let Some((a, b)) = vals.get_mut(idx) {
                    *a /= 1000.0;
                    *b /= 1000.0;
                }
            }
            StatModifier::PlusOne(idx) => {
                if let Some((a, b)) = vals.get_mut(idx) {
                    *a += 1.0;
                    *b += 1.0;
                }
            }
            StatModifier::CanonicalLine => {}
        }
    }

    let mut out = String::with_capacity(template.len() + 16);
    let bytes = template.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{'
            && let Some(close_rel) = template[i + 1..].find('}')
        {
            let spec = &template[i + 1..i + 1 + close_rel];
            let (idx_str, fmt_spec) = spec.split_once(':').unwrap_or((spec, ""));
            if let Ok(idx) = idx_str.parse::<usize>()
                && let Some(&(lo, hi)) = vals.get(idx)
            {
                let force_plus = fmt_spec.contains('+');
                let fmt_num = |x: f64, plus: bool| -> String {
                    let sign = if plus && x > 0.0 { "+" } else { "" };
                    if (x - x.round()).abs() < 1e-4 {
                        format!("{sign}{}", x.round() as i64)
                    } else {
                        let s = format!("{x:.2}");
                        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
                        format!("{sign}{trimmed}")
                    }
                };
                if (lo - hi).abs() < 1e-4 {
                    out.push_str(&fmt_num(lo, force_plus));
                } else {
                    let sign = if force_plus && lo >= 0.0 { "+" } else { "" };
                    out.push_str(&format!(
                        "{sign}({}-{})",
                        fmt_num(lo, false),
                        fmt_num(hi, false)
                    ));
                }
                i += close_rel + 2;
                continue;
            }
        }
        let ch = template[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Cleans GGG tooltip markup like `[Damage|Fire Damage]` -> `Fire Damage` and `<size:28>{Text}` -> `Text`.
pub fn clean_poe_markup(input: &str) -> String {
    let mut s = input.to_string();

    // Unwrap PoE2 keyword brackets `[Keyword|Display Text]` -> `Display Text` and `[Keyword]` -> `Keyword`
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '['
            && let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == ']')
        {
            let inner: String = chars[i + 1..i + 1 + rel_end].iter().collect();
            let display = inner.rsplit('|').next().unwrap_or(&inner);
            out.push_str(display);
            i += rel_end + 2;
            continue;
        }
        if chars[i] == '<'
            && let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == '>')
        {
            i += rel_end + 2;
            continue;
        }
        if chars[i] == '{' || chars[i] == '}' {
            i += 1;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    s = out;
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_english_csd_and_skips_localized_blocks() {
        let sample = r#"
description
    1 base_maximum_life
    1
        # "{0:+d} to maximum [Life]"
    lang "French"
    1
        # "{0:+d} à la Vie maximale"

description
    2 local_minimum_added_fire_damage local_maximum_added_fire_damage
    1
        # # "Adds {0} to {1} [FireDamage|Fire Damage]"

description
    1 base_life_regeneration_rate_per_minute
    1
        1|# "Regenerate {0} Life per second" per_minute_to_per_second 1
"#;
        let mut map = StatDescMap::new();
        map.parse_text(sample);

        assert_eq!(
            map.format_single("base_maximum_life", 50, 75).as_deref(),
            Some("+(50-75) to maximum Life")
        );
        assert_eq!(
            map.format_single("base_life_regeneration_rate_per_minute", 1500, 1500)
                .as_deref(),
            Some("Regenerate 25 Life per second")
        );

        let lines = map.format_stat_list(&[
            ("local_minimum_added_fire_damage".into(), 10, 14),
            ("local_maximum_added_fire_damage".into(), 22, 28),
        ]);
        assert_eq!(lines, vec!["Adds (10-14) to (22-28) Fire Damage"]);
    }

    #[test]
    fn filters_localized_csd_paths() {
        assert!(StatDescMap::is_english_stat_desc_path(
            "metadata/statdescriptions/stat_descriptions.csd"
        ));
        assert!(!StatDescMap::is_english_stat_desc_path(
            "metadata/statdescriptions/french/stat_descriptions.csd"
        ));
    }
}
