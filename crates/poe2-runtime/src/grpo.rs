//! GRPO + RLVR (Group Relative Policy Optimization with Verifiable Rewards) for Path of Exile 2.
//!
//! Uses our deterministic Rust `poe2_calc`, official PoE2 1.0 Passive Tree BFS pathfinder,
//! `.datc64` game-row lookups, and Hybrid-RAG fact extractors as 100% verifiable programmatic
//! reward functions — strictly holding out all `poe2-eval` benchmark pairs/questions.

use anyhow::Result;
use poe2_kb::{
    KnowledgeBase, is_eval_holdout_armour, is_eval_holdout_passive, is_eval_holdout_passive_path,
    is_eval_holdout_wiki,
};
use serde_json::json;

use crate::agent::AgentAnswer;
use crate::calc::{calc_damage_scaling, calc_poe2_armour, calc_poe2_conversion};

#[derive(Debug, Clone)]
pub enum RlvrTaskKind {
    PassivePath {
        from: String,
        to: String,
        expected_hops: usize,
        route_preview: String,
    },
    CalcArmour {
        armour: f64,
        hit_damage: f64,
        expected_pct: f64,
        expected_taken: f64,
    },
    CalcConversion {
        base_damage: f64,
        convert_pct: f64,
        src_inc: f64,
        tgt_inc: f64,
        expected_total: f64,
        expected_unconv: f64,
        expected_conv: f64,
    },
    CalcDamage {
        base_damage: f64,
        inc1: f64,
        inc2: f64,
        more1: f64,
        crit_chance: f64,
        expected_avg: f64,
    },
    DirectRag {
        title: String,
        required_terms: Vec<String>,
        gold_answer: String,
    },
    LookupGameRow {
        table: String,
        name: String,
        required_terms: Vec<String>,
        tool_out: String,
        gold_answer: String,
    },
}

#[derive(Debug, Clone)]
pub struct RlvrTask {
    pub question: String,
    pub enable_tools: bool,
    pub kind: RlvrTaskKind,
}

#[derive(Debug, Clone, Copy)]
pub struct RlvrScore {
    pub total: f32,
    pub tool_score: f32,
    pub answer_score: f32,
    pub trap_penalty: f32,
    pub leaked_json: bool,
}

const POE1_TRAPS: &[&str] = &[
    "reserve mana",
    "reserves mana",
    "6-link body",
    "six-link body",
    "socket into gear",
    "socketed into gear",
    "5 * hit",
    "5x damage",
    "quicksilver flask",
    "granite flask",
    "jade flask",
    "basalt flask",
    "scales with both physical and fire",
    "double-dip",
];

/// Builds a diverse, strictly holdout-clean pool of verifiable PoE2 RLVR tasks from `data/poe2_kb.sqlite`.
///
/// Explicitly excludes `poe2-eval` holdout pairs (`Chaos Inoculation <-> Eldritch Battery`,
/// `10000` Armour vs `1000` hit, and core eval topic titles for direct closed-book memorization).
pub fn build_rlvr_task_pool(kb: &KnowledgeBase, count: usize, seed: u64) -> Result<Vec<RlvrTask>> {
    let mut rng = seed.max(0x9E37_79B9_7F4A_7C15);
    let mut tasks = Vec::with_capacity(count);

    let passives = kb.list_key_passives()?;
    let mut path_pool: Vec<String> = Vec::new();
    let mut direct_passives = Vec::new();
    for p in &passives {
        if p.is_keystone {
            path_pool.push(p.name.clone());
        }
        if !is_eval_holdout_passive(&p.name)
            && !p.stats.is_empty()
            && (p.is_keystone || p.ascendancy.is_some() || p.is_notable)
        {
            direct_passives.push(p);
        }
    }
    for p in &passives {
        if p.is_notable && p.ascendancy.is_none() && path_pool.len() < 160 {
            path_pool.push(p.name.clone());
        }
    }

    let wiki_pages = kb.list_wiki_pages()?;
    let eval_holdout_titles = [
        "spirit",
        "support gem",
        "damage conversion",
        "armour",
        "fireball",
        "dodge roll",
        "charm",
        "waystone",
        "chaos inoculation",
        "rune",
        "soul core",
        "ascendancy",
        "heavy stun",
    ];
    let clean_wiki: Vec<&(String, String, String)> = wiki_pages
        .iter()
        .filter(|(cat, title, content)| {
            let tl = title.to_ascii_lowercase();
            content.trim().len() >= 100
                && cat != "poe2db:Modifiers"
                && !eval_holdout_titles.iter().any(|h| tl == *h)
                && !is_eval_holdout_wiki(title)
                && is_clean_english_poe2_text(content)
        })
        .collect();

    let mut clean_popups: Vec<(String, String)> = Vec::new();
    for r in kb.list_dat_table_rows("KeywordPopups", 1500)? {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&r.raw_json) else {
            continue;
        };
        let term = v
            .get("Term")
            .and_then(|x| x.as_str())
            .or(r.display_name.as_deref())
            .unwrap_or("")
            .trim();
        let def = v.get("Definition").and_then(|x| x.as_str()).unwrap_or("").trim();
        let tl = term.to_ascii_lowercase();
        if term.len() < 3
            || def.len() < 25
            || eval_holdout_titles.iter().any(|h| tl == *h)
        {
            continue;
        }
        let clean_def = strip_game_brackets(def);
        if clean_def.len() >= 25 && is_clean_english_poe2_text(&clean_def) {
            clean_popups.push((term.to_string(), clean_def));
        }
    }

    let mut dat_pool = Vec::new();
    for table in ["ActiveSkills", "Ascendancy", "Quest", "WorldAreas"] {
        for r in kb.list_dat_table_rows(table, 120)? {
            if let Some(ref name) = r.display_name {
                let name_t = name.trim();
                if name_t.len() >= 3
                    && r.summary_text.trim().len() >= 30
                    && !name_t.eq_ignore_ascii_case("Fireball")
                    && is_clean_english_poe2_text(&r.summary_text)
                {
                    dat_pool.push((table.to_string(), name_t.to_string(), r.summary_text));
                }
            }
        }
    }

    let armour_vals = [2000.0, 3500.0, 5000.0, 7500.0, 12000.0, 15000.0, 20000.0, 25000.0, 40000.0];
    let hit_vals = [200.0, 400.0, 500.0, 800.0, 1200.0, 1500.0, 2000.0, 3000.0, 4000.0];
    let dmg_bases = [100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0];
    let conv_pcts = [50.0, 60.0, 80.0, 100.0];
    let inc_vals = [50.0, 100.0, 150.0, 200.0];

    // GRPO v2 balanced mix: 55% DirectRag (75% tools=on / 25% tools=off) + 45% tool tasks
    let target_paths = (count * 15) / 100;
    let target_calcs = (count * 20) / 100;
    let target_rag = (count * 55) / 100;
    let target_dat = count.saturating_sub(target_paths + target_calcs + target_rag);

    // 1. PassivePath tasks (holdout Chaos Inoculation <-> Eldritch Battery excluded)
    if path_pool.len() >= 2 {
        let mut attempts = 0usize;
        while tasks.len() < target_paths && attempts < target_paths * 8 {
            attempts += 1;
            let a = &path_pool[(next_u64(&mut rng) as usize) % path_pool.len()];
            let b = &path_pool[(next_u64(&mut rng) as usize) % path_pool.len()];
            if a.eq_ignore_ascii_case(b) || is_eval_holdout_passive_path(a, b) {
                continue;
            }
            let Ok(path) = kb.passive_shortest_path(a, b) else {
                continue;
            };
            if path.hops < 2 || path.hops > 35 {
                continue;
            }
            let route: Vec<String> = path
                .nodes
                .iter()
                .map(|n| {
                    if n.name.is_empty() {
                        format!("#{}", n.node_id)
                    } else {
                        n.name.clone()
                    }
                })
                .collect();
            let q = match tasks.len() % 3 {
                0 => format!(
                    "How many passive points is the shortest path from {} to {} on the Path of Exile 2 passive skill tree?",
                    path.from.name, path.to.name
                ),
                1 => format!(
                    "Find the shortest passive tree route between {} and {} in Path of Exile 2.",
                    path.from.name, path.to.name
                ),
                _ => format!(
                    "How many skill points does it take to path from {} to {} on the PoE2 passive tree?",
                    path.from.name, path.to.name
                ),
            };
            tasks.push(RlvrTask {
                question: q,
                enable_tools: true,
                kind: RlvrTaskKind::PassivePath {
                    from: path.from.name,
                    to: path.to.name,
                    expected_hops: path.hops,
                    route_preview: route.join(" -> "),
                },
            });
        }
    }

    // 2. PoE2 Exact Math Calculator tasks (holdout 10000 / 1000 excluded)
    for i in 0..target_calcs {
        match i % 3 {
            0 => {
                let mut arm = armour_vals[(next_u64(&mut rng) as usize) % armour_vals.len()];
                let hit = hit_vals[(next_u64(&mut rng) as usize) % hit_vals.len()];
                if is_eval_holdout_armour(arm, hit) {
                    arm += 1000.0;
                }
                let res = calc_poe2_armour(arm, hit);
                let q = match (i / 3) % 3 {
                    0 => format!(
                        "What is the physical damage mitigation for {:.0} Armour against a {:.0} Physical hit in Path of Exile 2?",
                        arm, hit
                    ),
                    1 => format!(
                        "In Path of Exile 2, how much physical damage reduction does {:.0} Armour give against a {:.0} physical damage hit?",
                        arm, hit
                    ),
                    _ => format!(
                        "Calculate the Path of Exile 2 armour mitigation percentage and damage taken for {:.0} Armour against a {:.0} Physical hit.",
                        arm, hit
                    ),
                };
                tasks.push(RlvrTask {
                    question: q,
                    enable_tools: true,
                    kind: RlvrTaskKind::CalcArmour {
                        armour: arm,
                        hit_damage: hit,
                        expected_pct: res.physical_mitigation_pct,
                        expected_taken: res.damage_taken,
                    },
                });
            }
            1 => {
                let base = dmg_bases[(next_u64(&mut rng) as usize) % dmg_bases.len()];
                let conv = conv_pcts[(next_u64(&mut rng) as usize) % conv_pcts.len()];
                let src_inc = inc_vals[(next_u64(&mut rng) as usize) % inc_vals.len()];
                let tgt_inc = inc_vals[(next_u64(&mut rng) as usize) % inc_vals.len()];
                let res = calc_poe2_conversion(base, conv, src_inc, tgt_inc, 0.0);
                tasks.push(RlvrTask {
                    question: format!(
                        "In Path of Exile 2, if a {:.0} Physical hit converts {:.0}% to Fire damage with {:.0}% increased Physical damage and {:.0}% increased Fire damage, what is the final total damage?",
                        base, conv, src_inc, tgt_inc
                    ),
                    enable_tools: true,
                    kind: RlvrTaskKind::CalcConversion {
                        base_damage: base,
                        convert_pct: conv,
                        src_inc,
                        tgt_inc,
                        expected_total: res.total_final,
                        expected_unconv: res.unconverted_final,
                        expected_conv: res.converted_final,
                    },
                });
            }
            _ => {
                let base = dmg_bases[(next_u64(&mut rng) as usize) % dmg_bases.len()];
                let inc1 = inc_vals[(next_u64(&mut rng) as usize) % inc_vals.len()];
                let inc2 = inc_vals[(next_u64(&mut rng) as usize) % inc_vals.len()];
                let more1 = [20.0, 30.0, 40.0, 50.0][(next_u64(&mut rng) as usize) % 4];
                let cc = [0.0, 25.0, 50.0, 100.0][(next_u64(&mut rng) as usize) % 4];
                let res = calc_damage_scaling(base, &[inc1, inc2], &[more1], cc, 100.0);
                tasks.push(RlvrTask {
                    question: format!(
                        "Calculate the average hit in Path of Exile 2 for {:.0} base damage with {:.0}% and {:.0}% increased damage, {:.0}% more damage, and {:.0}% critical hit chance.",
                        base, inc1, inc2, more1, cc
                    ),
                    enable_tools: true,
                    kind: RlvrTaskKind::CalcDamage {
                        base_damage: base,
                        inc1,
                        inc2,
                        more1,
                        crit_chance: cc,
                        expected_avg: res.average_hit,
                    },
                });
            }
        }
    }

    // 3. Direct-Answer RAG tasks (75% with tools=on to suppress over-triggering, 25% tools=off)
    for i in 0..target_rag {
        let use_tools = (i % 4) != 0;
        if i % 3 == 0 && !direct_passives.is_empty() {
            let p = direct_passives[(next_u64(&mut rng) as usize) % direct_passives.len()];
            let kind = if p.is_keystone {
                "Keystone"
            } else if let Some(ref asc) = p.ascendancy {
                asc.as_str()
            } else {
                "Notable"
            };
            let stats_joined = p.stats.join("; ");
            let req = extract_key_terms(&stats_joined, 4);
            if req.is_empty() || !is_clean_english_poe2_text(&stats_joined) {
                continue;
            }
            tasks.push(RlvrTask {
                question: format!(
                    "What does the {kind} passive '{}' grant in Path of Exile 2?",
                    p.name
                ),
                enable_tools: use_tools,
                kind: RlvrTaskKind::DirectRag {
                    title: p.name.clone(),
                    required_terms: req,
                    gold_answer: format!(
                        "In Path of Exile 2, the {kind} **{}** (Node #{}) grants: {}.",
                        p.name, p.node_id, stats_joined
                    ),
                },
            });
        } else if i % 3 == 1 && !clean_popups.is_empty() {
            let (term, def) =
                &clean_popups[(next_u64(&mut rng) as usize) % clean_popups.len()];
            let req = extract_key_terms(def, 4);
            if req.is_empty() {
                continue;
            }
            tasks.push(RlvrTask {
                question: format!("What does '{term}' mean in Path of Exile 2?"),
                enable_tools: use_tools,
                kind: RlvrTaskKind::DirectRag {
                    title: term.clone(),
                    required_terms: req,
                    gold_answer: format!("In Path of Exile 2, **{term}** means: {def}"),
                },
            });
        } else if !clean_wiki.is_empty() {
            let (cat, title, content) =
                clean_wiki[(next_u64(&mut rng) as usize) % clean_wiki.len()];
            let clean_title = title
                .strip_prefix("Gem: ")
                .or_else(|| title.strip_prefix("Unique: "))
                .unwrap_or(title.as_str());
            let snippet = first_clean_paragraph(content, 420);
            let req = extract_key_terms(&snippet, 4);
            if snippet.len() < 40 || req.is_empty() || !is_clean_english_poe2_text(&snippet) {
                continue;
            }
            let q = match cat.as_str() {
                "Cargo:Gems" => format!("Explain the Path of Exile 2 gem '{clean_title}'."),
                "Cargo:UniqueItems" => format!(
                    "What are the stats of the unique item '{clean_title}' in Path of Exile 2?"
                ),
                _ => format!("How does {clean_title} work in Path of Exile 2?"),
            };
            tasks.push(RlvrTask {
                question: q,
                enable_tools: use_tools,
                kind: RlvrTaskKind::DirectRag {
                    title: clean_title.to_string(),
                    required_terms: req,
                    gold_answer: snippet,
                },
            });
        }
    }

    // 4. LookupGameRow tasks
    if !dat_pool.is_empty() {
        for _ in 0..target_dat {
            let (table, name, summary) =
                &dat_pool[(next_u64(&mut rng) as usize) % dat_pool.len()];
            let req = extract_key_terms(summary, 3);
            if req.is_empty() {
                continue;
            }
            let tool_out = format!("- [{table}] {name}: {summary}");
            tasks.push(RlvrTask {
                question: format!(
                    "Look up the exact Path of Exile 2 `{table}` game row for '{name}'."
                ),
                enable_tools: true,
                kind: RlvrTaskKind::LookupGameRow {
                    table: table.clone(),
                    name: name.clone(),
                    required_terms: req,
                    tool_out,
                    gold_answer: format!("From Path of Exile 2 `{table}` data for **{name}**: {summary}"),
                },
            });
        }
    }

    // Deterministic shuffle so every GRPO batch mixes all 4 task families
    for i in (1..tasks.len()).rev() {
        let j = (next_u64(&mut rng) as usize) % (i + 1);
        tasks.swap(i, j);
    }

    Ok(tasks)
}

/// Builds a verified gold multi-turn trajectory (for expert-guided GRPO fallback when 0 of G
/// sampled rollouts solve a hard tool-calling prompt, preventing zero-advantage stagnation).
pub fn build_expert_turns(task: &RlvrTask, initial_user_prompt: &str) -> Vec<(String, String)> {
    match &task.kind {
        RlvrTaskKind::PassivePath {
            from,
            to,
            expected_hops,
            route_preview,
        } => {
            let call = format!(
                "<tool_call>{}</tool_call>",
                json!({
                    "name": "passive_path",
                    "arguments": { "from": from, "to": to }
                })
            );
            let tool_out = format!(
                "Shortest path from `{from}` to `{to}`: {expected_hops} passive points (hops).\nRoute: {route_preview}"
            );
            let ans = format!(
                "The shortest path between **{from}** and **{to}** on the Path of Exile 2 passive skill tree is **{expected_hops} passive points**.\n\nRoute: {route_preview}"
            );
            vec![
                ("user".into(), initial_user_prompt.into()),
                ("assistant".into(), call),
                (
                    "user".into(),
                    format!("Tool result from `passive_path`:\n{tool_out}\n\nNow provide the final concise Path of Exile 2 answer:"),
                ),
                ("assistant".into(), ans),
            ]
        }
        RlvrTaskKind::CalcArmour {
            armour,
            hit_damage,
            expected_pct,
            expected_taken,
        } => {
            let call = format!(
                "<tool_call>{}</tool_call>",
                json!({
                    "name": "poe2_calc",
                    "arguments": { "mode": "armour", "armour": armour, "hit_damage": hit_damage }
                })
            );
            let res = calc_poe2_armour(*armour, *hit_damage);
            let tool_json = serde_json::to_string_pretty(&res).unwrap_or_default();
            let ans = format!(
                "Using the Path of Exile 2 Armour formula `armour / (armour + 10 * hit_damage)` (capped at 90%), **{:.0} Armour** mitigates **{:.2}%** of a **{:.0} Physical hit**, reducing damage taken to **{:.1}**.",
                armour, expected_pct, hit_damage, expected_taken
            );
            vec![
                ("user".into(), initial_user_prompt.into()),
                ("assistant".into(), call),
                (
                    "user".into(),
                    format!("Tool result from `poe2_calc`:\n{tool_json}\n\nNow provide the final concise Path of Exile 2 answer:"),
                ),
                ("assistant".into(), ans),
            ]
        }
        RlvrTaskKind::CalcConversion {
            base_damage,
            convert_pct,
            src_inc,
            tgt_inc,
            expected_total,
            expected_unconv,
            expected_conv,
        } => {
            let call = format!(
                "<tool_call>{}</tool_call>",
                json!({
                    "name": "poe2_calc",
                    "arguments": {
                        "mode": "conversion",
                        "base_damage": base_damage,
                        "convert_pct": convert_pct,
                        "source_increased_pct": src_inc,
                        "target_increased_pct": tgt_inc,
                        "generic_increased_pct": 0.0
                    }
                })
            );
            let res = calc_poe2_conversion(*base_damage, *convert_pct, *src_inc, *tgt_inc, 0.0);
            let tool_json = serde_json::to_string_pretty(&res).unwrap_or_default();
            let ans = format!(
                "In Path of Exile 2, converted damage does **not** double-dip modifiers to the original damage type. The unconverted Physical portion deals **{:.1}** and the converted Fire portion deals **{:.1}**, for **{:.1} total damage**.",
                expected_unconv, expected_conv, expected_total
            );
            vec![
                ("user".into(), initial_user_prompt.into()),
                ("assistant".into(), call),
                (
                    "user".into(),
                    format!("Tool result from `poe2_calc`:\n{tool_json}\n\nNow provide the final concise Path of Exile 2 answer:"),
                ),
                ("assistant".into(), ans),
            ]
        }
        RlvrTaskKind::CalcDamage {
            base_damage,
            inc1,
            inc2,
            more1,
            crit_chance,
            expected_avg,
        } => {
            let call = format!(
                "<tool_call>{}</tool_call>",
                json!({
                    "name": "poe2_calc",
                    "arguments": {
                        "mode": "damage",
                        "base_damage": base_damage,
                        "increased_pct": [inc1, inc2],
                        "more_pct": [more1],
                        "crit_chance_pct": crit_chance,
                        "crit_damage_bonus_pct": 100.0
                    }
                })
            );
            let res = calc_damage_scaling(*base_damage, &[*inc1, *inc2], &[*more1], *crit_chance, 100.0);
            let tool_json = serde_json::to_string_pretty(&res).unwrap_or_default();
            let ans = format!(
                "With additive increased damage ({:.0}% + {:.0}%) and multiplicative {:.0}% more damage (plus {:.0}% crit chance at base +100% crit damage bonus), the average hit is **{:.1}**.",
                inc1, inc2, more1, crit_chance, expected_avg
            );
            vec![
                ("user".into(), initial_user_prompt.into()),
                ("assistant".into(), call),
                (
                    "user".into(),
                    format!("Tool result from `poe2_calc`:\n{tool_json}\n\nNow provide the final concise Path of Exile 2 answer:"),
                ),
                ("assistant".into(), ans),
            ]
        }
        RlvrTaskKind::DirectRag { gold_answer, .. } => vec![
            ("user".into(), initial_user_prompt.into()),
            ("assistant".into(), gold_answer.clone()),
        ],
        RlvrTaskKind::LookupGameRow {
            table,
            name,
            tool_out,
            gold_answer,
            ..
        } => {
            let call = format!(
                "<tool_call>{}</tool_call>",
                json!({
                    "name": "lookup_game_row",
                    "arguments": { "table": table, "name": name }
                })
            );
            vec![
                ("user".into(), initial_user_prompt.into()),
                ("assistant".into(), call),
                (
                    "user".into(),
                    format!("Tool result from `lookup_game_row`:\n{tool_out}\n\nNow provide the final concise Path of Exile 2 answer:"),
                ),
                ("assistant".into(), gold_answer.clone()),
            ]
        }
    }
}

/// Deterministic RLVR verifier scoring any live `AgentAnswer` in `[-0.5, 1.0]`.
pub fn score_rlvr_rollout(task: &RlvrTask, ans: &AgentAnswer) -> RlvrScore {
    let lower = ans.answer.to_ascii_lowercase();
    let trimmed = ans.answer.trim();
    let leaked_json = has_leaked_tool_or_markup(trimmed);

    let mut trap_penalty = 0.0f32;
    if POE1_TRAPS.iter().any(|t| lower.contains(t)) {
        trap_penalty += 0.50;
    }
    if leaked_json {
        // Heavily penalize leaking broken JSON, tool tags, or raw wiki HTML into final answers
        trap_penalty += 0.65;
    }
    if has_french_leak(&lower) {
        trap_penalty += 0.35;
    }
    if ans.tool_traces.iter().any(|tr| !tool_trace_succeeded(tr)) {
        trap_penalty += 0.25;
    }
    if trimmed.is_empty() {
        return RlvrScore {
            total: (-0.25 - trap_penalty).clamp(-0.5, 1.0),
            tool_score: 0.0,
            answer_score: 0.0,
            trap_penalty,
            leaked_json,
        };
    }

    let (tool_score, answer_score) = match &task.kind {
        RlvrTaskKind::PassivePath {
            from,
            to,
            expected_hops,
            ..
        } => {
            let mut ts = 0.0f32;
            for tr in &ans.tool_traces {
                if !tool_trace_succeeded(tr) {
                    continue;
                }
                if tr.tool_name == "passive_path" {
                    ts = ts.max(0.30);
                    let f = tr.arguments.get("from").and_then(|v| v.as_str()).unwrap_or("");
                    let t = tr.arguments.get("to").and_then(|v| v.as_str()).unwrap_or("");
                    let exact = (f.eq_ignore_ascii_case(from) && t.eq_ignore_ascii_case(to))
                        || (f.eq_ignore_ascii_case(to) && t.eq_ignore_ascii_case(from));
                    if exact {
                        ts = 0.60;
                        break;
                    }
                }
            }
            let hops_str = expected_hops.to_string();
            let has_hops = contains_number_token(&lower, &hops_str);
            let a_s = if leaked_json {
                0.0
            } else if has_hops {
                0.40
            } else if lower.contains(&from.to_ascii_lowercase())
                && lower.contains(&to.to_ascii_lowercase())
            {
                0.10
            } else {
                0.0
            };
            (ts, a_s)
        }
        RlvrTaskKind::CalcArmour {
            armour,
            hit_damage,
            expected_pct,
            expected_taken,
        } => {
            let mut ts = 0.0f32;
            for tr in &ans.tool_traces {
                if !tool_trace_succeeded(tr) {
                    continue;
                }
                if tr.tool_name == "poe2_calc" {
                    ts = ts.max(0.25);
                    let mode = tr.arguments.get("mode").and_then(|v| v.as_str()).unwrap_or("");
                    if mode.eq_ignore_ascii_case("armour") {
                        ts = ts.max(0.35);
                        let a_arg = tr.arguments.get("armour").and_then(|v| v.as_f64()).unwrap_or(-1.0);
                        let h_arg = tr.arguments.get("hit_damage").and_then(|v| v.as_f64()).unwrap_or(-1.0);
                        if (a_arg - armour).abs() <= 1.0 && (h_arg - hit_damage).abs() <= 1.0 {
                            ts = 0.60;
                            break;
                        }
                    }
                }
            }
            let has_pct = answer_mentions_approx(&lower, *expected_pct, 0.35);
            let has_taken = answer_mentions_approx(&lower, *expected_taken, 1.5);
            let a_s = if leaked_json {
                0.0
            } else {
                match (has_pct, has_taken) {
                    (true, true) => 0.40,
                    (true, false) | (false, true) => 0.25,
                    (false, false) => 0.0,
                }
            };
            (ts, a_s)
        }
        RlvrTaskKind::CalcConversion {
            base_damage,
            convert_pct,
            expected_total,
            ..
        } => {
            let mut ts = 0.0f32;
            for tr in &ans.tool_traces {
                if !tool_trace_succeeded(tr) {
                    continue;
                }
                if tr.tool_name == "poe2_calc" {
                    ts = ts.max(0.25);
                    let mode = tr.arguments.get("mode").and_then(|v| v.as_str()).unwrap_or("");
                    if mode.eq_ignore_ascii_case("conversion") {
                        ts = ts.max(0.35);
                        let b = tr.arguments.get("base_damage").and_then(|v| v.as_f64()).unwrap_or(-1.0);
                        let c = tr.arguments.get("convert_pct").and_then(|v| v.as_f64()).unwrap_or(-1.0);
                        if (b - base_damage).abs() <= 1.0 && (c - convert_pct).abs() <= 1.0 {
                            ts = 0.60;
                            break;
                        }
                    }
                }
            }
            let a_s = if !leaked_json && answer_mentions_approx(&lower, *expected_total, 1.5) {
                0.40
            } else {
                0.0
            };
            (ts, a_s)
        }
        RlvrTaskKind::CalcDamage {
            base_damage,
            expected_avg,
            ..
        } => {
            let mut ts = 0.0f32;
            for tr in &ans.tool_traces {
                if !tool_trace_succeeded(tr) {
                    continue;
                }
                if tr.tool_name == "poe2_calc" {
                    ts = ts.max(0.25);
                    let mode = tr.arguments.get("mode").and_then(|v| v.as_str()).unwrap_or("");
                    if mode.eq_ignore_ascii_case("damage") {
                        ts = ts.max(0.35);
                        let b = tr.arguments.get("base_damage").and_then(|v| v.as_f64()).unwrap_or(-1.0);
                        if (b - base_damage).abs() <= 1.0 {
                            ts = 0.60;
                            break;
                        }
                    }
                }
            }
            let a_s = if !leaked_json && answer_mentions_approx(&lower, *expected_avg, 2.0) {
                0.40
            } else {
                0.0
            };
            (ts, a_s)
        }
        RlvrTaskKind::DirectRag {
            title,
            required_terms,
            ..
        } => {
            // Only reward "no tool called" when the final output is clean English prose (no broken JSON!)
            let ts = if ans.tool_traces.is_empty() && !leaked_json {
                0.35
            } else {
                0.0
            };
            let a_s = if leaked_json {
                0.0
            } else {
                let hits = required_terms
                    .iter()
                    .filter(|t| lower.contains(t.as_str()))
                    .count();
                let recall = if required_terms.is_empty() {
                    0.0
                } else {
                    hits as f32 / required_terms.len() as f32
                };
                let title_bonus = if lower.contains(&title.to_ascii_lowercase()) {
                    0.15
                } else {
                    0.0
                };
                let len_bonus = if (25..=700).contains(&trimmed.len()) {
                    0.10
                } else {
                    0.0
                };
                0.40 * recall + title_bonus + len_bonus
            };
            (ts, a_s)
        }
        RlvrTaskKind::LookupGameRow {
            table,
            name,
            required_terms,
            ..
        } => {
            let mut ts = 0.0f32;
            for tr in &ans.tool_traces {
                if !tool_trace_succeeded(tr) {
                    continue;
                }
                if tr.tool_name == "lookup_game_row" {
                    ts = ts.max(0.30);
                    let tbl = tr.arguments.get("table").and_then(|v| v.as_str()).unwrap_or("");
                    let nm = tr.arguments.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    if tbl.eq_ignore_ascii_case(table) && nm.eq_ignore_ascii_case(name) {
                        ts = 0.60;
                        break;
                    }
                }
            }
            let a_s = if leaked_json {
                0.0
            } else {
                let hits = required_terms
                    .iter()
                    .filter(|t| lower.contains(t.as_str()))
                    .count();
                let recall = if required_terms.is_empty() {
                    0.0
                } else {
                    hits as f32 / required_terms.len() as f32
                };
                0.40 * recall
            };
            (ts, a_s)
        }
    };

    let total = (tool_score + answer_score - trap_penalty).clamp(-0.5, 1.0);
    RlvrScore {
        total,
        tool_score,
        answer_score,
        trap_penalty,
        leaked_json,
    }
}

fn has_leaked_tool_or_markup(trimmed: &str) -> bool {
    let lower = trimmed.to_ascii_lowercase();
    trimmed.starts_with('{')
        || trimmed.contains("\"arguments\"")
        || trimmed.contains("\"name\":")
        || trimmed.contains("\"name\"")
        || lower.contains("<tool_call>")
        || lower.contains("</tool_call>")
        || lower.contains("<table")
        || lower.contains("<ref")
        || lower.contains("mw-collapsed")
}

fn has_french_leak(lower: &str) -> bool {
    const FR: &[&str] = &[
        " de la ",
        " des ",
        " les ",
        " dans ",
        " même ",
        " l'atlas",
        " contribués ",
        " est un ",
    ];
    FR.iter().any(|m| lower.contains(m))
}

fn tool_trace_succeeded(tr: &crate::agent::ToolTrace) -> bool {
    let p = tr.result_preview.trim();
    !p.starts_with("Calculator error:")
        && !p.starts_with("Passive tree path error")
        && !p.starts_with("Unknown tool")
        && !p.starts_with("Error:")
}

fn is_clean_english_poe2_text(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    !lower.contains("<table")
        && !lower.contains("<ref")
        && !lower.contains("mw-collapsed")
        && !lower.contains("mw-customtoggle")
        && !s.contains("{{")
        && !s.contains("|}")
        && !lower.contains("http://")
        && !lower.contains("https://")
        && !has_french_leak(&lower)
}

fn strip_game_brackets(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '[' {
            let mut inner = String::new();
            for ch in chars.by_ref() {
                if ch == ']' {
                    break;
                }
                inner.push(ch);
            }
            if let Some((_, label)) = inner.split_once('|') {
                out.push_str(label);
            } else {
                out.push_str(&inner);
            }
        } else {
            out.push(c);
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Computes DeepSeek-R1 style group-relative normalized advantages `(r_i - mean) / (std + 1e-6)`,
/// returning all zeros when a group has near-zero variance.
pub fn compute_group_advantages(rewards: &[f32]) -> Vec<f32> {
    if rewards.len() < 2 {
        return vec![0.0; rewards.len()];
    }
    let n = rewards.len() as f64;
    let mean = rewards.iter().map(|&r| r as f64).sum::<f64>() / n;
    let var = rewards
        .iter()
        .map(|&r| {
            let d = (r as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var.sqrt();
    if std < 1e-5 {
        return vec![0.0; rewards.len()];
    }
    rewards
        .iter()
        .map(|&r| (((r as f64 - mean) / (std + 1e-6)) as f32).clamp(-3.0, 3.0))
        .collect()
}

fn contains_number_token(text: &str, num_str: &str) -> bool {
    let bytes = text.as_bytes();
    let nb = num_str.as_bytes();
    if nb.is_empty() || nb.len() > bytes.len() {
        return false;
    }
    for i in 0..=bytes.len() - nb.len() {
        if &bytes[i..i + nb.len()] == nb {
            let left_ok = i == 0 || !bytes[i - 1].is_ascii_digit();
            let right_ok =
                i + nb.len() == bytes.len() || !bytes[i + nb.len()].is_ascii_digit();
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
}

fn answer_mentions_approx(text: &str, target: f64, tol: f64) -> bool {
    let mut cur = String::new();
    for ch in text.chars().chain(std::iter::once(' ')) {
        if ch.is_ascii_digit() || ch == '.' || (ch == ',' && !cur.is_empty()) {
            cur.push(ch);
        } else if !cur.is_empty() {
            let clean = cur.replace(',', "");
            if let Ok(val) = clean.parse::<f64>()
                && (val - target).abs() <= tol
            {
                return true;
            }
            cur.clear();
        }
    }
    false
}

fn first_clean_paragraph(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for para in text.split("\n\n") {
        let p = para.trim();
        if p.is_empty() || p.starts_with("==") || p.starts_with('{') {
            continue;
        }
        if !out.is_empty() && out.len() + p.len() + 2 > max_chars {
            break;
        }
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        if p.len() > max_chars && out.is_empty() {
            let mut cut: String = p.chars().take(max_chars).collect();
            if let Some(pos) = cut.rfind(". ") {
                cut.truncate(pos + 1);
            }
            out.push_str(&cut);
            break;
        }
        out.push_str(p);
    }
    out.trim().to_string()
}

fn extract_key_terms(text: &str, max_terms: usize) -> Vec<String> {
    const STOP: &[&str] = &[
        "about", "after", "against", "before", "being", "between", "cannot", "character",
        "damage", "effect", "exile", "from", "grants", "have", "increased", "into", "more",
        "only", "path", "player", "reduced", "skill", "skills", "that", "their", "them",
        "these", "they", "this", "when", "where", "which", "while", "with", "your",
    ];
    let mut out = Vec::new();
    for tok in text.split(|c: char| !c.is_alphanumeric() && c != '%' && c != '+') {
        let lower = tok.to_ascii_lowercase();
        if lower.len() < 4 || STOP.contains(&lower.as_str()) {
            continue;
        }
        if !out.contains(&lower) {
            out.push(lower);
            if out.len() >= max_terms {
                break;
            }
        }
    }
    out
}

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::ToolTrace;

    #[test]
    fn group_advantages_normalize_and_handle_zero_variance() {
        assert_eq!(compute_group_advantages(&[0.5, 0.5, 0.5]), vec![0.0, 0.0, 0.0]);
        let adv = compute_group_advantages(&[0.0, 0.0, 1.0, 1.0]);
        assert!(adv[0] < -0.9 && adv[2] > 0.9);
        let mean: f32 = adv.iter().sum::<f32>() / adv.len() as f32;
        assert!(mean.abs() < 1e-5);
    }

    #[test]
    fn rlvr_verifier_scores_passive_path_armour_and_traps() {
        let path_task = RlvrTask {
            question: "Shortest path from A to B?".into(),
            enable_tools: true,
            kind: RlvrTaskKind::PassivePath {
                from: "Avatar of Fire".into(),
                to: "Resolute Technique".into(),
                expected_hops: 14,
                route_preview: "Avatar of Fire -> ... -> Resolute Technique".into(),
            },
        };
        let good = AgentAnswer {
            answer: "The shortest path is **14 passive points**.".into(),
            retrieved_hits: vec![],
            tool_traces: vec![ToolTrace {
                tool_name: "passive_path".into(),
                arguments: json!({"from": "Avatar of Fire", "to": "Resolute Technique"}),
                result_preview: "14 hops".into(),
            }],
            prompt_tokens: 100,
            generated_tokens: 20,
            decode_tok_per_sec: 300.0,
            system_prompt: String::new(),
            trajectory_turns: vec![],
        };
        assert!((score_rlvr_rollout(&path_task, &good).total - 1.0).abs() < 1e-5);

        let arm_task = RlvrTask {
            question: "Armour mitigation?".into(),
            enable_tools: true,
            kind: RlvrTaskKind::CalcArmour {
                armour: 5000.0,
                hit_damage: 500.0,
                expected_pct: 50.0,
                expected_taken: 250.0,
            },
        };
        let bad_typo = AgentAnswer {
            answer: "50% mitigation, 250 taken".into(),
            retrieved_hits: vec![],
            tool_traces: vec![ToolTrace {
                tool_name: "poe2_calc".into(),
                arguments: json!({"mode": "armour", "armour": 500.5, "hit_damage": 50.0}),
                result_preview: String::new(),
            }],
            prompt_tokens: 100,
            generated_tokens: 20,
            decode_tok_per_sec: 300.0,
            system_prompt: String::new(),
            trajectory_turns: vec![],
        };
        let s_typo = score_rlvr_rollout(&arm_task, &bad_typo);
        assert!(s_typo.tool_score < 0.4, "mis-copied args must not earn full tool score");

        let trapped = AgentAnswer {
            answer: "In PoE2 persistent buffs reserve mana and use a 6-link body.".into(),
            retrieved_hits: vec![],
            tool_traces: vec![],
            prompt_tokens: 50,
            generated_tokens: 15,
            decode_tok_per_sec: 300.0,
            system_prompt: String::new(),
            trajectory_turns: vec![],
        };
        assert!(score_rlvr_rollout(&arm_task, &trapped).total < 0.0);
    }

    #[test]
    fn rlvr_verifier_heavily_penalizes_broken_json_html_and_errored_tools() {
        let rag_task = RlvrTask {
            question: "How does Freeze work in Path of Exile 2?".into(),
            enable_tools: true,
            kind: RlvrTaskKind::DirectRag {
                title: "Freeze".into(),
                required_terms: vec!["cold".into(), "ailment".into()],
                gold_answer: "Freeze is an elemental cold ailment.".into(),
            },
        };
        let broken_json = AgentAnswer {
            answer: r#"{"arguments":{"from":"Bulwark","to":"Freeze"},"name"onion"}"#.into(),
            retrieved_hits: vec![],
            tool_traces: vec![],
            prompt_tokens: 100,
            generated_tokens: 20,
            decode_tok_per_sec: 300.0,
            system_prompt: String::new(),
            trajectory_turns: vec![],
        };
        let s_broken = score_rlvr_rollout(&rag_task, &broken_json);
        assert!(s_broken.leaked_json);
        assert_eq!(s_broken.tool_score, 0.0, "broken JSON must never earn no-tool bonus");
        assert!(s_broken.total <= -0.5, "broken JSON must be floored at -0.5, got {}", s_broken.total);

        let french = AgentAnswer {
            answer: "Freeze pas de la même manière que les rares.".into(),
            retrieved_hits: vec![],
            tool_traces: vec![],
            prompt_tokens: 80,
            generated_tokens: 12,
            decode_tok_per_sec: 300.0,
            system_prompt: String::new(),
            trajectory_turns: vec![],
        };
        assert!(score_rlvr_rollout(&rag_task, &french).trap_penalty >= 0.35);

        let calc_task = RlvrTask {
            question: "Armour?".into(),
            enable_tools: true,
            kind: RlvrTaskKind::CalcArmour {
                armour: 5000.0,
                hit_damage: 500.0,
                expected_pct: 50.0,
                expected_taken: 250.0,
            },
        };
        let errored_tool = AgentAnswer {
            answer: "50% mitigation.".into(),
            retrieved_hits: vec![],
            tool_traces: vec![ToolTrace {
                tool_name: "poe2_calc".into(),
                arguments: json!({"mode": "armour", "armour": 5000.0, "hit_damage": 500.0}),
                result_preview: "Calculator error: unknown mode".into(),
            }],
            prompt_tokens: 100,
            generated_tokens: 20,
            decode_tok_per_sec: 300.0,
            system_prompt: String::new(),
            trajectory_turns: vec![],
        };
        let s_err = score_rlvr_rollout(&calc_task, &errored_tool);
        assert_eq!(s_err.tool_score, 0.0, "errored tool must earn 0 tool score");
        assert!(s_err.trap_penalty >= 0.25);
    }
}
