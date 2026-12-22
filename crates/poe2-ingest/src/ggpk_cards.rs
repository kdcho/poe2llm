//! Foreign-key joiner that synthesizes clean, human-readable Path of Exile 2 reference cards
//! directly from decoded local `Content.ggpk` `.datc64` tables + `.csd` stat descriptions.
//!
//! Replaces opaque integer foreign keys (`Stat1: 563`, `BaseItemType: 489`) with real in-game
//! names, numbers, and official tooltip sentences stored cleanly in `wiki_pages`.

use std::collections::{BTreeMap, HashMap};

use poe2_kb::WikiPageRecord;
use serde_json::{Map, Value};

use crate::csd::{StatDescMap, clean_poe_markup};

pub type TableRows = HashMap<String, Vec<Map<String, Value>>>;

pub fn synthesize_ggpk_cards(
    patch_id: &str,
    tables: &TableRows,
    stat_descs: &StatDescMap,
) -> Vec<WikiPageRecord> {
    let mut docs = Vec::new();
    docs.extend(build_weapon_cards(patch_id, tables, stat_descs));
    docs.extend(build_armour_and_shield_cards(patch_id, tables, stat_descs));
    docs.extend(build_flask_cards(patch_id, tables));
    docs.extend(build_essence_cards(patch_id, tables, stat_descs));
    docs.extend(build_soul_core_cards(patch_id, tables, stat_descs));
    docs.extend(build_quest_reward_cards(patch_id, tables, stat_descs));
    docs.extend(build_monster_scaling_cards(patch_id, tables));
    docs.extend(build_gem_scaling_cards(patch_id, tables, stat_descs));
    docs.extend(build_incursion_and_atlas_cards(patch_id, tables, stat_descs));
    docs.extend(build_unique_and_recipe_cards(patch_id, tables, stat_descs));
    docs
}

fn table<'a>(tables: &'a TableRows, name: &str) -> &'a [Map<String, Value>] {
    tables
        .get(&name.to_ascii_lowercase())
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

fn row_at<'a>(rows: &'a [Map<String, Value>], idx: Option<usize>) -> Option<&'a Map<String, Value>> {
    rows.get(idx?)
}

fn get_str<'a>(row: &'a Map<String, Value>, key: &str) -> &'a str {
    row.get(key).and_then(Value::as_str).unwrap_or("").trim()
}

fn get_i64(row: &Map<String, Value>, key: &str) -> Option<i64> {
    row.get(key).and_then(Value::as_i64)
}

fn get_f64(row: &Map<String, Value>, key: &str) -> Option<f64> {
    row.get(key).and_then(Value::as_f64)
}

fn get_usize(row: &Map<String, Value>, key: &str) -> Option<usize> {
    row.get(key).and_then(Value::as_u64).map(|v| v as usize)
}

fn get_usize_vec(row: &Map<String, Value>, key: &str) -> Vec<usize> {
    row.get(key)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect()
        })
        .unwrap_or_default()
}

fn get_i64_vec(row: &Map<String, Value>, key: &str) -> Vec<i64> {
    row.get(key)
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default()
}

fn is_clean_name(s: &str) -> bool {
    let t = s.trim();
    !t.is_empty()
        && !t.contains("[DNT]")
        && !t.contains("[UNUSED]")
        && !t.contains("UNIMPLEMENTED")
        && !t.starts_with("Art/")
        && !t.starts_with("Metadata/")
}

fn stat_id_at(stats_rows: &[Map<String, Value>], idx: usize) -> Option<String> {
    let r = stats_rows.get(idx)?;
    let id = get_str(r, "Id");
    if id.is_empty() {
        None
    } else {
        Some(id.to_string())
    }
}

fn format_mod_row(
    mod_row: &Map<String, Value>,
    stats_rows: &[Map<String, Value>],
    stat_descs: &StatDescMap,
) -> Vec<String> {
    let mut stat_tuples = Vec::new();
    for k in 1..=8 {
        let stat_key = format!("Stat{k}");
        let val_key = format!("Stat{k}Value");
        if let Some(stat_idx) = get_usize(mod_row, &stat_key)
            && let Some(stat_id) = stat_id_at(stats_rows, stat_idx)
        {
            let (lo, hi) = match mod_row.get(&val_key).and_then(Value::as_array) {
                Some(arr) if arr.len() >= 2 => (
                    arr[0].as_i64().unwrap_or(0),
                    arr[1].as_i64().unwrap_or(0),
                ),
                _ => (0, 0),
            };
            if lo != 0 || hi != 0 {
                stat_tuples.push((stat_id, lo, hi));
            }
        }
    }
    stat_descs.format_stat_list(&stat_tuples)
}

fn format_base_implicits(
    base_row: &Map<String, Value>,
    mods_rows: &[Map<String, Value>],
    stats_rows: &[Map<String, Value>],
    stat_descs: &StatDescMap,
) -> Vec<String> {
    let mut out = Vec::new();
    for mod_idx in get_usize_vec(base_row, "Implicit_Mods") {
        if let Some(m) = mods_rows.get(mod_idx) {
            out.extend(format_mod_row(m, stats_rows, stat_descs));
        }
    }
    out
}

fn format_stat_pairs(
    stat_indices: &[usize],
    values: &[i64],
    stats_rows: &[Map<String, Value>],
    stat_descs: &StatDescMap,
) -> Vec<String> {
    let mut tuples = Vec::new();
    for (&s_idx, &val) in stat_indices.iter().zip(values.iter()) {
        if val == 0 {
            continue;
        }
        if let Some(stat_id) = stat_id_at(stats_rows, s_idx) {
            tuples.push((stat_id, val, val));
        }
    }
    stat_descs.format_stat_list(&tuples)
}

fn make_doc(patch_id: &str, category: &str, title: String, content: String) -> WikiPageRecord {
    WikiPageRecord {
        patch_id: patch_id.to_string(),
        title,
        category: category.to_string(),
        url: format!("ggpk://{category}"),
        content,
        raw_json: None,
    }
}

fn build_weapon_cards(
    patch_id: &str,
    tables: &TableRows,
    stat_descs: &StatDescMap,
) -> Vec<WikiPageRecord> {
    let weapons = table(tables, "WeaponTypes");
    let bases = table(tables, "BaseItemTypes");
    let classes = table(tables, "ItemClasses");
    let mods = table(tables, "Mods");
    let stats = table(tables, "Stats");
    if weapons.is_empty() || bases.is_empty() {
        return Vec::new();
    }

    let mut by_class: BTreeMap<String, Vec<(i64, String)>> = BTreeMap::new();
    for w in weapons {
        let Some(base) = row_at(bases, get_usize(w, "BaseItemType")) else {
            continue;
        };
        let name = get_str(base, "Name");
        if !is_clean_name(name) {
            continue;
        }
        let class_name = row_at(classes, get_usize(base, "ItemClass"))
            .map(|c| get_str(c, "Name"))
            .filter(|s| !s.is_empty())
            .unwrap_or("Weapons")
            .to_string();
        let drop_lvl = get_i64(base, "DropLevel").unwrap_or(1);
        let dmin = get_i64(w, "DamageMin").unwrap_or(0);
        let dmax = get_i64(w, "DamageMax").unwrap_or(0);
        let crit_pct = get_i64(w, "CritChance").unwrap_or(0) as f64 / 100.0;
        let speed_ms = get_i64(w, "Speed").unwrap_or(0);
        let aps = if speed_ms > 0 {
            1000.0 / speed_ms as f64
        } else {
            0.0
        };
        let range = get_i64(w, "RangeMax").unwrap_or(0);
        let reload_ms = get_i64(w, "ReloadTime").unwrap_or(0);

        let mut parts = vec![format!("- **{name}** (Req/Drop Lvl {drop_lvl})")];
        if dmax > 0 {
            parts.push(format!("Physical Damage: {dmin}-{dmax}"));
        }
        if crit_pct > 0.0 {
            parts.push(format!("Crit: {crit_pct:.2}%"));
        }
        if aps > 0.0 {
            parts.push(format!("APS: {aps:.2}"));
        }
        if range > 0 {
            parts.push(format!("Range: {range}"));
        }
        if reload_ms > 0 {
            parts.push(format!("Reload: {:.2}s", reload_ms as f64 / 1000.0));
        }
        let impls = format_base_implicits(base, mods, stats, stat_descs);
        if !impls.is_empty() {
            parts.push(format!("Implicit: {}", impls.join("; ")));
        }
        by_class
            .entry(class_name)
            .or_default()
            .push((drop_lvl, parts.join(" | ")));
    }

    let mut docs = Vec::new();
    for (class_name, mut lines) in by_class {
        lines.sort_by_key(|(lvl, _)| *lvl);
        let body = format!(
            "Path of Exile 2 official client base weapon stats for {class_name} (from Content.ggpk):\n\n{}",
            lines
                .into_iter()
                .map(|(_, l)| l)
                .collect::<Vec<_>>()
                .join("\n")
        );
        docs.push(make_doc(
            patch_id,
            "ggpk:BaseWeapons",
            format!("GGPK Base Weapons: {class_name}"),
            body,
        ));
    }
    docs
}

fn build_armour_and_shield_cards(
    patch_id: &str,
    tables: &TableRows,
    stat_descs: &StatDescMap,
) -> Vec<WikiPageRecord> {
    let armours = table(tables, "ArmourTypes");
    let shields = table(tables, "ShieldTypes");
    let bases = table(tables, "BaseItemTypes");
    let classes = table(tables, "ItemClasses");
    let mods = table(tables, "Mods");
    let stats = table(tables, "Stats");
    if (armours.is_empty() && shields.is_empty()) || bases.is_empty() {
        return Vec::new();
    }

    let mut shield_block_by_base: HashMap<usize, i64> = HashMap::new();
    for sh in shields {
        if let (Some(b), Some(blk)) = (get_usize(sh, "BaseItemType"), get_i64(sh, "Block")) {
            shield_block_by_base.insert(b, blk);
        }
    }

    let mut by_class: BTreeMap<String, Vec<(i64, String)>> = BTreeMap::new();
    let mut seen_bases: HashMap<usize, bool> = HashMap::new();

    for a in armours {
        let Some(base_idx) = get_usize(a, "BaseItemType") else {
            continue;
        };
        let Some(base) = bases.get(base_idx) else {
            continue;
        };
        let name = get_str(base, "Name");
        if !is_clean_name(name) {
            continue;
        }
        seen_bases.insert(base_idx, true);
        let class_name = row_at(classes, get_usize(base, "ItemClass"))
            .map(|c| get_str(c, "Name"))
            .filter(|s| !s.is_empty())
            .unwrap_or("Armour")
            .to_string();
        let drop_lvl = get_i64(base, "DropLevel").unwrap_or(1);
        let ar = get_i64(a, "Armour").unwrap_or(0);
        let ev = get_i64(a, "Evasion").unwrap_or(0);
        let es = get_i64(a, "EnergyShield").unwrap_or(0);
        let wd = get_i64(a, "Ward").unwrap_or(0);
        let ms = get_i64(a, "IncreasedMovementSpeed").unwrap_or(0);

        let mut parts = vec![format!("- **{name}** (Drop Lvl {drop_lvl})")];
        if let Some(&blk) = shield_block_by_base.get(&base_idx)
            && blk > 0
        {
            parts.push(format!("Block: {blk}%"));
        }
        if ar > 0 {
            parts.push(format!("Armour: {ar}"));
        }
        if ev > 0 {
            parts.push(format!("Evasion: {ev}"));
        }
        if es > 0 {
            parts.push(format!("Energy Shield: {es}"));
        }
        if wd > 0 {
            parts.push(format!("Ward: {wd}"));
        }
        if ms != 0 {
            parts.push(format!("Movement Speed: {ms:+}%"));
        }
        let impls = format_base_implicits(base, mods, stats, stat_descs);
        if !impls.is_empty() {
            parts.push(format!("Implicit: {}", impls.join("; ")));
        }
        by_class
            .entry(class_name)
            .or_default()
            .push((drop_lvl, parts.join(" | ")));
    }

    // Any shields not listed in ArmourTypes
    for (&base_idx, &blk) in &shield_block_by_base {
        if seen_bases.contains_key(&base_idx) {
            continue;
        }
        let Some(base) = bases.get(base_idx) else {
            continue;
        };
        let name = get_str(base, "Name");
        if !is_clean_name(name) {
            continue;
        }
        let class_name = row_at(classes, get_usize(base, "ItemClass"))
            .map(|c| get_str(c, "Name"))
            .filter(|s| !s.is_empty())
            .unwrap_or("Shields")
            .to_string();
        let drop_lvl = get_i64(base, "DropLevel").unwrap_or(1);
        let line = format!("- **{name}** (Drop Lvl {drop_lvl}) | Block: {blk}%");
        by_class.entry(class_name).or_default().push((drop_lvl, line));
    }

    let mut docs = Vec::new();
    for (class_name, mut lines) in by_class {
        lines.sort_by_key(|(lvl, _)| *lvl);
        let body = format!(
            "Path of Exile 2 official client base defence stats for {class_name} (from Content.ggpk):\n\n{}",
            lines
                .into_iter()
                .map(|(_, l)| l)
                .collect::<Vec<_>>()
                .join("\n")
        );
        docs.push(make_doc(
            patch_id,
            "ggpk:BaseArmours",
            format!("GGPK Base Defences: {class_name}"),
            body,
        ));
    }
    docs
}

fn build_flask_cards(patch_id: &str, tables: &TableRows) -> Vec<WikiPageRecord> {
    let flasks = table(tables, "Flasks");
    let bases = table(tables, "BaseItemTypes");
    if flasks.is_empty() || bases.is_empty() {
        return Vec::new();
    }
    let mut lines: Vec<(i64, String)> = Vec::new();
    for fl in flasks {
        let Some(base) = row_at(bases, get_usize(fl, "BaseItemType")) else {
            continue;
        };
        let name = get_str(fl, "Name");
        let display = if is_clean_name(name) {
            name
        } else {
            get_str(base, "Name")
        };
        if !is_clean_name(display) {
            continue;
        }
        let drop_lvl = get_i64(base, "DropLevel").unwrap_or(1);
        let life = get_i64(fl, "LifePerUse").unwrap_or(0);
        let mana = get_i64(fl, "ManaPerUse").unwrap_or(0);
        let rec_ds = get_i64(fl, "RecoveryTime").unwrap_or(0);
        let mut parts = vec![format!("- **{display}** (Drop Lvl {drop_lvl})")];
        if life > 0 {
            parts.push(format!("Recovers {life} Life"));
        }
        if mana > 0 {
            parts.push(format!("Recovers {mana} Mana"));
        }
        if rec_ds > 0 {
            parts.push(format!("over {:.1}s", rec_ds as f64 / 10.0));
        }
        lines.push((drop_lvl, parts.join(" | ")));
    }
    if lines.is_empty() {
        return Vec::new();
    }
    lines.sort_by_key(|(lvl, _)| *lvl);
    vec![make_doc(
        patch_id,
        "ggpk:BaseFlasks",
        "GGPK Base Flasks (Life & Mana Recovery)".to_string(),
        format!(
            "Path of Exile 2 official client Flask stats (from Content.ggpk):\n\n{}",
            lines
                .into_iter()
                .map(|(_, l)| l)
                .collect::<Vec<_>>()
                .join("\n")
        ),
    )]
}

fn build_essence_cards(
    patch_id: &str,
    tables: &TableRows,
    stat_descs: &StatDescMap,
) -> Vec<WikiPageRecord> {
    let emods = table(tables, "EssenceMods");
    let essences = table(tables, "Essences");
    let bases = table(tables, "BaseItemTypes");
    let cats = table(tables, "EssenceTargetItemCategories");
    let mods = table(tables, "Mods");
    let stats = table(tables, "Stats");
    if emods.is_empty() || essences.is_empty() || bases.is_empty() {
        return Vec::new();
    }

    let mut by_essence: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for em in emods {
        let Some(ess) = row_at(essences, get_usize(em, "Essence")) else {
            continue;
        };
        let Some(base) = row_at(bases, get_usize(ess, "BaseItemType")) else {
            continue;
        };
        let ess_name = get_str(base, "Name");
        if !is_clean_name(ess_name) {
            continue;
        }
        let target_cat = row_at(cats, get_usize(em, "TargetItemCategory"))
            .map(|c| {
                let t = get_str(c, "Text");
                if !t.is_empty() { t } else { get_str(c, "Id") }
            })
            .unwrap_or("Items");
        let custom_text = clean_poe_markup(get_str(em, "Text"));
        let mod_row = row_at(mods, get_usize(em, "DisplayMod"))
            .or_else(|| row_at(mods, get_usize(em, "Mod")));
        let rendered = if !custom_text.is_empty() {
            custom_text
        } else if let Some(m) = mod_row {
            format_mod_row(m, stats, stat_descs).join("; ")
        } else {
            String::new()
        };
        if rendered.is_empty() {
            continue;
        }
        by_essence
            .entry(ess_name.to_string())
            .or_default()
            .push(format!("- **{target_cat}:** {rendered}"));
    }

    if by_essence.is_empty() {
        return Vec::new();
    }

    let mut body = String::from(
        "Path of Exile 2 official client Essence guaranteed modifiers by item slot (from Content.ggpk):\n\n",
    );
    for (name, lines) in by_essence {
        body.push_str(&format!("== {name} ==\n"));
        for l in lines {
            body.push_str(&l);
            body.push('\n');
        }
        body.push('\n');
    }
    vec![make_doc(
        patch_id,
        "ggpk:EssenceEffects",
        "GGPK Essence Crafting Effects by Item Slot".to_string(),
        body,
    )]
}

fn build_soul_core_cards(
    patch_id: &str,
    tables: &TableRows,
    stat_descs: &StatDescMap,
) -> Vec<WikiPageRecord> {
    let sc_stats = table(tables, "SoulCoreStats");
    let scs = table(tables, "SoulCores");
    let bases = table(tables, "BaseItemTypes");
    let cats = table(tables, "SoulCoreStatCategories");
    let stats = table(tables, "Stats");
    if sc_stats.is_empty() || scs.is_empty() || bases.is_empty() {
        return Vec::new();
    }

    let mut by_core: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for row in sc_stats {
        let Some(sc) = row_at(scs, get_usize(row, "SoulCore")) else {
            continue;
        };
        let Some(base) = row_at(bases, get_usize(sc, "BaseItemType")) else {
            continue;
        };
        let name = get_str(base, "Name");
        if !is_clean_name(name) {
            continue;
        }
        let slot = row_at(cats, get_usize(row, "StatCategory"))
            .map(|c| {
                let d = get_str(c, "Display");
                if !d.is_empty() { d } else { get_str(c, "Id") }
            })
            .unwrap_or("Socketed");
        let main_effects = format_stat_pairs(
            &get_usize_vec(row, "Stats"),
            &get_i64_vec(row, "StatsValues"),
            stats,
            stat_descs,
        );
        let bonded_effects = format_stat_pairs(
            &get_usize_vec(row, "BondedStats"),
            &get_i64_vec(row, "BondedStatsValues"),
            stats,
            stat_descs,
        );
        if main_effects.is_empty() && bonded_effects.is_empty() {
            continue;
        }
        let mut line = format!("- **{slot}:** {}", main_effects.join("; "));
        if !bonded_effects.is_empty() {
            line.push_str(&format!(" | Bonded: {}", bonded_effects.join("; ")));
        }
        by_core.entry(name.to_string()).or_default().push(line);
    }

    if by_core.is_empty() {
        return Vec::new();
    }

    let mut body = String::from(
        "Path of Exile 2 official client Runes, Soul Cores & Socketable Augments by item slot (from Content.ggpk):\n\n",
    );
    for (name, lines) in by_core {
        body.push_str(&format!("== {name} ==\n"));
        for l in lines {
            body.push_str(&l);
            body.push('\n');
        }
        body.push('\n');
    }
    vec![make_doc(
        patch_id,
        "ggpk:SoulCoreEffects",
        "GGPK Runes, Soul Cores & Augments Effects".to_string(),
        body,
    )]
}

fn build_quest_reward_cards(
    patch_id: &str,
    tables: &TableRows,
    stat_descs: &StatDescMap,
) -> Vec<WikiPageRecord> {
    let qsr = table(tables, "QuestStaticRewards");
    let quests = table(tables, "Quest");
    let stats = table(tables, "Stats");
    let cstrings = table(tables, "ClientStrings");
    if qsr.is_empty() {
        return Vec::new();
    }

    let mut lines = Vec::new();
    for r in qsr {
        let (quest_name, act) = row_at(quests, get_usize(r, "QuestKey"))
            .map(|q| (get_str(q, "Name"), get_i64(q, "Act").unwrap_or(0)))
            .unwrap_or(("Campaign Reward", 0));
        let wp = get_i64(r, "WeaponPassives").unwrap_or(0);
        let reward_stats = format_stat_pairs(
            &get_usize_vec(r, "RewardStats"),
            &get_i64_vec(r, "RewardStatsValues"),
            stats,
            stat_descs,
        );
        let msg = row_at(cstrings, get_usize(r, "Message"))
            .map(|c| clean_poe_markup(get_str(c, "Text")))
            .unwrap_or_default();
        if wp == 0 && reward_stats.is_empty() && msg.is_empty() {
            continue;
        }
        let mut parts = Vec::new();
        if act > 0 {
            parts.push(format!("Act {act} — {quest_name}"));
        } else if !quest_name.is_empty() {
            parts.push(quest_name.to_string());
        }
        if wp > 0 {
            parts.push(format!("+{wp} Weapon Set Passive Skill Points"));
        }
        if !reward_stats.is_empty() {
            parts.push(reward_stats.join("; "));
        }
        if !msg.is_empty() {
            parts.push(msg);
        }
        lines.push(format!("- {}", parts.join(" | ")));
    }
    if lines.is_empty() {
        return Vec::new();
    }
    vec![make_doc(
        patch_id,
        "ggpk:QuestRewards",
        "GGPK Permanent Campaign Quest Rewards".to_string(),
        format!(
            "Path of Exile 2 official client permanent campaign quest rewards (from Content.ggpk):\n\n{}",
            lines.join("\n")
        ),
    )]
}

fn build_monster_scaling_cards(patch_id: &str, tables: &TableRows) -> Vec<WikiPageRecord> {
    let dms = table(tables, "DefaultMonsterStats");
    let boss = table(tables, "BossLifeScalingPerLevel");
    if dms.is_empty() {
        return Vec::new();
    }
    let mut boss_mult: HashMap<i64, i64> = HashMap::new();
    for b in boss {
        if let (Some(lvl), Some(mult)) = (get_i64(b, "MonsterLevel"), get_i64(b, "LifeMultiplier")) {
            boss_mult.insert(lvl, mult);
        }
    }

    let mut lines = Vec::new();
    for r in dms {
        let lvl_str = get_str(r, "DisplayLevel");
        if lvl_str.is_empty() {
            continue;
        }
        let lvl_num = lvl_str.parse::<i64>().unwrap_or(-1);
        let life = get_i64(r, "MonsterLife").unwrap_or(0);
        let dmg = get_f64(r, "Damage").unwrap_or(0.0);
        let ar = get_i64(r, "Armour").unwrap_or(0);
        let ev = get_i64(r, "Evasion").unwrap_or(0);
        let acc = get_i64(r, "Accuracy").unwrap_or(0);
        let ailment = get_i64(r, "AilmentThreshold").unwrap_or(0);
        let poise = get_i64(r, "PoiseThreshold").unwrap_or(0);
        let xp = get_i64(r, "Experience").unwrap_or(0);
        let mut line = format!(
            "- Lvl {lvl_str}: Life={life}, BaseDmg={dmg:.1}, Armour={ar}, Evasion={ev}, Accuracy={acc}, AilmentThresh={ailment}, Stun/Poise={poise}, XP={xp}"
        );
        if let Some(&bm) = boss_mult.get(&lvl_num) {
            line.push_str(&format!(", BossLifeMult={bm}%"));
        }
        lines.push(line);
    }
    if lines.is_empty() {
        return Vec::new();
    }
    vec![make_doc(
        patch_id,
        "ggpk:MonsterScaling",
        "GGPK Monster & Boss Level Scaling Table (Levels 1-100)".to_string(),
        format!(
            "Path of Exile 2 official client baseline monster stats per area level (from Content.ggpk DefaultMonsterStats & BossLifeScalingPerLevel):\n\n{}",
            lines.join("\n")
        ),
    )]
}

fn build_gem_scaling_cards(
    patch_id: &str,
    tables: &TableRows,
    stat_descs: &StatDescMap,
) -> Vec<WikiPageRecord> {
    let ges = table(tables, "GrantedEffects");
    let ge_lvl = table(tables, "GrantedEffectsPerLevel");
    let stat_sets = table(tables, "GrantedEffectStatSets");
    let ss_lvl = table(tables, "GrantedEffectStatSetsPerLevel");
    let qual = table(tables, "GrantedEffectQualityStats");
    let active_skills = table(tables, "ActiveSkills");
    let gem_effects = table(tables, "GemEffects");
    let stats = table(tables, "Stats");
    if ges.is_empty() || ge_lvl.is_empty() {
        return Vec::new();
    }

    // Map GrantedEffect index -> GemEffect display name/support text
    let mut ge_display: HashMap<usize, (String, String)> = HashMap::new();
    for g in gem_effects {
        if let Some(ge_idx) = get_usize(g, "GrantedEffect") {
            let name = get_str(g, "Name");
            let sup_name = get_str(g, "SupportName");
            let sup_text = clean_poe_markup(get_str(g, "SupportText"));
            let label = if is_clean_name(name) {
                name
            } else if is_clean_name(sup_name) {
                sup_name
            } else {
                ""
            };
            if !label.is_empty() {
                ge_display
                    .entry(ge_idx)
                    .or_insert((label.to_string(), sup_text));
            }
        }
    }

    // Group GrantedEffectsPerLevel by GrantedEffect index
    let mut levels_by_ge: HashMap<usize, Vec<&Map<String, Value>>> = HashMap::new();
    for row in ge_lvl {
        if let Some(ge_idx) = get_usize(row, "GrantedEffect") {
            levels_by_ge.entry(ge_idx).or_default().push(row);
        }
    }

    // Group StatSetsPerLevel by StatSet index
    let mut ss_levels_by_set: HashMap<usize, Vec<&Map<String, Value>>> = HashMap::new();
    for row in ss_lvl {
        if let Some(ss_idx) = get_usize(row, "StatSet") {
            ss_levels_by_set.entry(ss_idx).or_default().push(row);
        }
    }

    // Group Quality stats by GrantedEffect index
    let mut qual_by_ge: HashMap<usize, Vec<String>> = HashMap::new();
    for row in qual {
        if let Some(ge_idx) = get_usize(row, "GrantedEffect") {
            let stat_ids = get_usize_vec(row, "Stats");
            let permilles = get_i64_vec(row, "StatsValuesPermille");
            // Value at 20% quality = permille * 20 / 1000 = permille / 50
            let q20_vals: Vec<i64> = permilles.iter().map(|&p| (p * 20) / 1000).collect();
            let lines = format_stat_pairs(&stat_ids, &q20_vals, stats, stat_descs);
            if !lines.is_empty() {
                qual_by_ge.entry(ge_idx).or_default().extend(lines);
            }
        }
    }

    let mut skill_sections: BTreeMap<String, String> = BTreeMap::new();

    for (ge_idx, ge) in ges.iter().enumerate() {
        let is_support = ge.get("IsSupport").and_then(Value::as_bool).unwrap_or(false);
        let active = row_at(active_skills, get_usize(ge, "ActiveSkill"));
        let active_name = active.map(|a| get_str(a, "DisplayedName")).unwrap_or("");
        let active_desc = active
            .map(|a| clean_poe_markup(get_str(a, "Description")))
            .unwrap_or_default();

        let (display_name, extra_desc) = if let Some((n, d)) = ge_display.get(&ge_idx) {
            (n.as_str(), d.as_str())
        } else if is_clean_name(active_name) {
            (active_name, active_desc.as_str())
        } else {
            continue; // Skip monster/internal unnamed GrantedEffects
        };

        if !is_clean_name(display_name) {
            continue;
        }

        let mut lines = Vec::new();
        let kind = if is_support { "Support Gem" } else { "Active Skill" };
        let cast_ms = get_i64(ge, "CastTime").unwrap_or(0);
        let mut header = format!("Type: {kind}");
        if cast_ms > 0 {
            header.push_str(&format!(" | Base Cast Time: {:.2}s", cast_ms as f64 / 1000.0));
        }
        lines.push(header);

        let desc = if !active_desc.is_empty() {
            active_desc.as_str()
        } else {
            extra_desc
        };
        if !desc.is_empty() {
            lines.push(format!("Description: {desc}"));
        }

        // Sample key levels (1, 10, 20) from GrantedEffectsPerLevel
        if let Some(lvls) = levels_by_ge.get(&ge_idx) {
            for target_lvl in [1i64, 10, 20] {
                if let Some(lr) = lvls.iter().find(|r| get_i64(r, "Level") == Some(target_lvl)) {
                    let mut p = Vec::new();
                    let cost_mult = get_i64(lr, "CostMultiplier").unwrap_or(100);
                    if cost_mult != 100 && cost_mult > 0 {
                        p.push(format!("CostMult={cost_mult}%"));
                    }
                    let costs = get_i64_vec(lr, "CostAmounts");
                    if !costs.is_empty() && costs.iter().any(|&c| c > 0) {
                        p.push(format!("Cost={:?}", costs));
                    }
                    let res = get_i64(lr, "Reservation").unwrap_or(0);
                    if res > 0 {
                        p.push(format!("SpiritReservation={res}"));
                    }
                    let cd = get_i64(lr, "Cooldown").unwrap_or(0);
                    if cd > 0 {
                        p.push(format!("Cooldown={:.2}s", cd as f64 / 1000.0));
                    }
                    let atk_mult = get_i64(lr, "AttackSpeedMultiplier").unwrap_or(0);
                    if atk_mult != 0 && atk_mult != 100 {
                        p.push(format!("AttackSpeedMult={atk_mult}%"));
                    }
                    if !p.is_empty() {
                        lines.push(format!("Level {target_lvl}: {}", p.join(", ")));
                    }
                }
            }
        }

        // Constant stats + Level 1 / 20 StatSet stats
        if let Some(ss_idx) = get_usize(ge, "StatSet") {
            if let Some(ss) = stat_sets.get(ss_idx) {
                let const_lines = format_stat_pairs(
                    &get_usize_vec(ss, "ConstantStats"),
                    &get_i64_vec(ss, "ConstantStatsValues"),
                    stats,
                    stat_descs,
                );
                if !const_lines.is_empty() {
                    lines.push(format!("Constant Stats: {}", const_lines.join("; ")));
                }
            }
            if let Some(ss_lvls) = ss_levels_by_set.get(&ss_idx) {
                for target_lvl in [1i64, 20] {
                    if let Some(sl) = ss_lvls
                        .iter()
                        .find(|r| get_i64(r, "GemLevel") == Some(target_lvl))
                    {
                        let mut p = Vec::new();
                        let scrit = get_i64(sl, "SpellCritChance").unwrap_or(0);
                        if scrit > 0 {
                            p.push(format!("SpellCrit={:.2}%", scrit as f64 / 100.0));
                        }
                        let bm = get_i64(sl, "BaseMultiplier").unwrap_or(0);
                        if bm != 0 && bm != 10000 {
                            p.push(format!("DamageMult={:.1}%", bm as f64 / 100.0));
                        }
                        let add_lines = format_stat_pairs(
                            &get_usize_vec(sl, "AdditionalStats"),
                            &get_i64_vec(sl, "AdditionalStatsValues"),
                            stats,
                            stat_descs,
                        );
                        if !add_lines.is_empty() {
                            p.push(add_lines.join("; "));
                        }
                        if !p.is_empty() {
                            lines.push(format!("Gem Lvl {target_lvl} Stats: {}", p.join(" | ")));
                        }
                    }
                }
            }
        }

        if let Some(q_lines) = qual_by_ge.get(&ge_idx) {
            lines.push(format!("At 20% Quality: {}", q_lines.join("; ")));
        }

        if lines.len() >= 2 {
            skill_sections
                .entry(display_name.to_string())
                .or_insert_with(|| lines.join("\n"));
        }
    }

    // Pack cleanly into alphabetical chunks (~30 skills per doc) so Hybrid Search + Corpus stay sharp
    let entries: Vec<(String, String)> = skill_sections.into_iter().collect();
    let mut docs = Vec::new();
    for (ci, chunk) in entries.chunks(25).enumerate() {
        let first = chunk.first().map(|(n, _)| n.as_str()).unwrap_or("");
        let last = chunk.last().map(|(n, _)| n.as_str()).unwrap_or("");
        let mut body = String::from(
            "Path of Exile 2 official client Skill & Support Gem scaling (from Content.ggpk):\n\n",
        );
        for (name, txt) in chunk {
            body.push_str(&format!("== {name} ==\n{txt}\n\n"));
        }
        docs.push(make_doc(
            patch_id,
            "ggpk:GemScaling",
            format!("GGPK Gem Scaling ({first} – {last}, #{})", ci + 1),
            body,
        ));
    }
    docs
}

fn build_incursion_and_atlas_cards(
    patch_id: &str,
    tables: &TableRows,
    stat_descs: &StatDescMap,
) -> Vec<WikiPageRecord> {
    let mut docs = Vec::new();
    let stats = table(tables, "Stats");
    let mods = table(tables, "Mods");

    // 1. Incursion2 rooms per level + medallions
    let inc_rooms = table(tables, "Incursion2RoomPerLevel");
    let inc_meds = table(tables, "Incursion2Medallions");
    if !inc_rooms.is_empty() || !inc_meds.is_empty() {
        let mut body = String::from(
            "Path of Exile 2 official client Vaal Temple / Incursion2 Rooms & Medallions (from Content.ggpk):\n\n",
        );
        for r in inc_rooms {
            let name = get_str(r, "Name");
            if !is_clean_name(name) {
                continue;
            }
            let lvl = get_i64(r, "Level").unwrap_or(1);
            let desc = clean_poe_markup(get_str(r, "Description"));
            let desc2 = clean_poe_markup(get_str(r, "Description2"));
            let mod_txt = row_at(mods, get_usize(r, "Mod"))
                .map(|m| format_mod_row(m, stats, stat_descs).join("; "))
                .unwrap_or_default();
            body.push_str(&format!("- **{name} (Tier {lvl})**: {desc}"));
            if !desc2.is_empty() {
                body.push_str(&format!(" | {desc2}"));
            }
            if !mod_txt.is_empty() {
                body.push_str(&format!(" | Mod: {mod_txt}"));
            }
            body.push('\n');
        }
        for m in inc_meds {
            let name = get_str(m, "Name");
            if !is_clean_name(name) {
                continue;
            }
            let desc = clean_poe_markup(get_str(m, "Description"));
            body.push_str(&format!("- **Medallion — {name}**: {desc}\n"));
        }
        if body.lines().count() > 3 {
            docs.push(make_doc(
                patch_id,
                "ggpk:EndgameMechanics",
                "GGPK Incursion2 Rooms & Medallions".to_string(),
                body,
            ));
        }
    }

    // 2. Atlas Class Passives
    let atlas_cp = table(tables, "AtlasClassPassives");
    if !atlas_cp.is_empty() {
        let mut lines = Vec::new();
        for r in atlas_cp {
            let name = get_str(r, "Name");
            if !is_clean_name(name) {
                continue;
            }
            let eff = format_stat_pairs(
                &get_usize_vec(r, "Stats"),
                &get_i64_vec(r, "StatValues"),
                stats,
                stat_descs,
            );
            if !eff.is_empty() {
                lines.push(format!("- **{name}**: {}", eff.join("; ")));
            }
        }
        if !lines.is_empty() {
            docs.push(make_doc(
                patch_id,
                "ggpk:EndgameMechanics",
                "GGPK Atlas Class Passives".to_string(),
                format!(
                    "Path of Exile 2 official client Atlas Class Passives (from Content.ggpk):\n\n{}",
                    lines.join("\n")
                ),
            ));
        }
    }

    docs
}

fn build_unique_and_recipe_cards(
    patch_id: &str,
    tables: &TableRows,
    stat_descs: &StatDescMap,
) -> Vec<WikiPageRecord> {
    let mut docs = Vec::new();
    let bases = table(tables, "BaseItemTypes");
    let stats = table(tables, "Stats");

    // 1. 3-to-1 Vendor / Reforging recipes
    let recipes = table(tables, "ThreeToOneRecipes");
    if !recipes.is_empty() && !bases.is_empty() {
        let mut lines = Vec::new();
        for r in recipes {
            let inp = row_at(bases, get_usize(r, "InputBaseItem"))
                .map(|b| get_str(b, "Name"))
                .unwrap_or("");
            let outp = row_at(bases, get_usize(r, "OutputBaseItem"))
                .map(|b| get_str(b, "Name"))
                .unwrap_or("");
            if is_clean_name(inp) && is_clean_name(outp) {
                lines.push(format!("- 3x **{inp}** -> 1x **{outp}**"));
            }
        }
        if !lines.is_empty() {
            docs.push(make_doc(
                patch_id,
                "ggpk:Recipes",
                "GGPK 3-to-1 Reforging Upgrade Recipes".to_string(),
                format!(
                    "Path of Exile 2 official client 3-to-1 upgrade recipes (from Content.ggpk):\n\n{}",
                    lines.join("\n")
                ),
            ));
        }
    }

    // 2. Unique Maps + Jewel Limits + Mage's Legacy
    let umaps = table(tables, "UniqueMaps");
    let areas = table(tables, "WorldAreas");
    let ulimits = table(tables, "UniqueJewelLimits");
    let words = table(tables, "Words");
    let mlegacy = table(tables, "UniqueMagesLegacy");

    let mut lines = Vec::new();
    for um in umaps {
        let name = get_str(um, "Name");
        let area = row_at(areas, get_usize(um, "WorldAreasKey"))
            .map(|a| get_str(a, "Name"))
            .unwrap_or("");
        let label = if is_clean_name(name) { name } else { area };
        if is_clean_name(label) {
            lines.push(format!("- Unique Map: **{label}** (Area: {area})"));
        }
    }
    for ul in ulimits {
        let jname = row_at(words, get_usize(ul, "JewelName"))
            .map(|w| get_str(w, "Text"))
            .unwrap_or("");
        let lim = get_i64(ul, "Limit").unwrap_or(1);
        if is_clean_name(jname) {
            lines.push(format!("- Unique Jewel Limit: **{jname}** — Limited to {lim}"));
        }
    }
    for ml in mlegacy {
        let name = get_str(ml, "Name");
        let disp = clean_poe_markup(get_str(ml, "DisplayText"));
        let eff = format_stat_pairs(
            &get_usize_vec(ml, "Stats"),
            &get_i64_vec(ml, "StatValues"),
            stats,
            stat_descs,
        );
        if is_clean_name(name) {
            lines.push(format!("- **{name}**: {disp} {}", eff.join("; ")));
        }
    }
    if !lines.is_empty() {
        docs.push(make_doc(
            patch_id,
            "ggpk:UniqueInfo",
            "GGPK Unique Maps & Unique Jewel Limits".to_string(),
            format!(
                "Path of Exile 2 official client Unique Maps and Jewel Limits (from Content.ggpk):\n\n{}",
                lines.join("\n")
            ),
        ));
    }

    docs
}
