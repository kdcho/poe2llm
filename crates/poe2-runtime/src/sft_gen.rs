//! Ground-truth Path of Exile 2 Instruction & Tool-Calling SFT dataset generator.
//!
//! Synthesizes 100% factually grounded, zero-hallucination chat & multi-hop tool trajectories
//! directly from `data/poe2_kb.sqlite`, the official PoE2 1.0 Passive Tree BFS graph,
//! `poe2db.tw` modifier pools, GGPK `KeywordPopups`/skills/lore, and exact `poe2_calc`.
//!
//! Uses the exact same system prompt and `<tool_call>` syntax as `poe2-runtime::agent`
//! while keeping `poe2-eval` test pairs held out so benchmark scores measure real generalization.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};
use poe2_engine::sft::{SftExample, SftTurn};
use poe2_kb::{
    KnowledgeBase, is_eval_holdout_armour, is_eval_holdout_passive, is_eval_holdout_passive_path,
    is_eval_holdout_wiki,
};
use serde_json::json;

use crate::calc::{calc_damage_scaling, calc_poe2_armour, calc_poe2_conversion};

const SYSTEM_RAG: &str = "You are a concise, accurate Path of Exile 2 expert assistant. Use the retrieved Path of Exile 2 excerpts carefully and never confuse Path of Exile 1 mechanics with Path of Exile 2.";

const SYSTEM_TOOLS: &str = "You are an accurate Path of Exile 2 expert assistant. Never confuse Path of Exile 1 mechanics with Path of Exile 2 (e.g. PoE2 uses Spirit for persistent buffs/minions, support gems socket into skill gems, damage conversion does not double-dip source modifiers, armour uses armour/(armour + 10*hit)).\n\
You have tools when retrieved excerpts lack an exact calculation, passive tree path, or game row:\n\
- hybrid_search: {\"query\": \"...\"}\n\
- lookup_game_row: {\"table\": \"ActiveSkills|SkillGems|BaseItemTypes|Mods|Quest|WorldAreas\", \"name\": \"...\"}\n\
- search_passives: {\"query\": \"...\"}\n\
- passive_path: {\"from\": \"Node A\", \"to\": \"Node B\"}\n\
- poe2_calc: {\"mode\": \"damage|conversion|armour\", \"armour\": 10000, \"hit_damage\": 1000}\n\
To call a tool, output ONLY: <tool_call>{\"name\": \"tool_name\", \"arguments\": {...}}</tool_call>\n\
Example: <tool_call>{\"name\": \"poe2_calc\", \"arguments\": {\"mode\": \"armour\", \"armour\": 5000, \"hit_damage\": 500}}</tool_call>\n\
If the retrieved excerpts already answer the question completely, answer directly without calling a tool.";

#[derive(Debug, Clone)]
pub struct SftBuildReport {
    pub wiki_qa: usize,
    pub multi_chunk_rag: usize,
    pub keyword_glossary: usize,
    pub passive_qa: usize,
    pub tool_passive_path: usize,
    pub tool_poe2_calc: usize,
    pub tool_dat_lookup: usize,
    pub poe2db_crafting: usize,
    pub multi_turn_chat: usize,
    pub total_examples: usize,
}

pub fn build_poe2_sft_jsonl(
    kb: &KnowledgeBase,
    out_path: impl AsRef<Path>,
    seed: u64,
) -> Result<SftBuildReport> {
    let out_path = out_path.as_ref();
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let mut examples: Vec<SftExample> = Vec::with_capacity(20_000);
    let mut rng = seed.max(0x9E37_79B9_7F4A_7C15);

    // 1. Wiki, Cargo Gems, Cargo Uniques & poe2db Crafting Q&A (both closed-book and RAG-grounded)
    //    Alternate SYSTEM_RAG and SYSTEM_TOOLS on RAG examples so models learn to answer directly
    //    without calling tools when retrieved excerpts already contain the answer!
    let mut wiki_qa = 0usize;
    let mut poe2db_crafting = 0usize;
    let mut rag_pool: Vec<(String, String, String, String, String)> = Vec::new(); // (cat, title, excerpt, question, answer)
    let wiki_pages = kb.list_wiki_pages()?;
    for (cat, title, content) in &wiki_pages {
        let trimmed = content.trim();
        if trimmed.len() < 40 || is_eval_holdout_wiki(title) {
            continue;
        }
        if cat == "poe2db:Modifiers" {
            // Split into prefix/suffix/special crafting sections so answers fit cleanly in 512 tokens
            for section in trimmed.split("\n## ").skip(1).take(6) {
                let mut lines = section.lines();
                let heading = lines.next().unwrap_or("Modifiers").trim();
                let body_lines: Vec<&str> = lines.take(18).collect();
                let excerpt = body_lines.join("\n");
                if excerpt.trim().len() < 40 {
                    continue;
                }
                let item_label = title
                    .strip_prefix("PoE2DB Modifiers: ")
                    .unwrap_or(title.as_str());
                let q = format!(
                    "What are some {heading} available on {item_label} in Path of Exile 2?"
                );
                let user_rag = format!(
                    "Retrieved Path of Exile 2 ground-truth excerpts:\n[1] (poe2wiki | poe2db:Modifiers) {title}:\n## {heading}\n{excerpt}\n\nQuestion:\n{q}"
                );
                let ans = format!(
                    "For **{item_label}** in Path of Exile 2, the **{heading}** pool includes:\n{excerpt}"
                );
                let sys = if poe2db_crafting % 2 == 0 { SYSTEM_RAG } else { SYSTEM_TOOLS };
                examples.push(SftExample {
                    system: sys.into(),
                    turns: vec![
                        SftTurn { role: "user".into(), content: user_rag },
                        SftTurn { role: "assistant".into(), content: ans },
                    ],
                    category: "poe2db_crafting".into(),
                });
                poe2db_crafting += 1;
            }
            continue;
        }

        // Extract clean concise answer (first 1-3 readable paragraphs, <= 650 chars)
        let summary = take_clean_summary(trimmed, 650);
        if summary.len() < 35 {
            continue;
        }

        let clean_title = title
            .strip_prefix("Gem: ")
            .or_else(|| title.strip_prefix("Unique: "))
            .unwrap_or(title.as_str());

        // Alternate between closed-book and RAG-grounded phrasing
        let q = match cat.as_str() {
            "Cargo:Gems" => format!("Explain the Path of Exile 2 gem '{clean_title}'."),
            "Cargo:UniqueItems" => format!("What are the properties of the unique item '{clean_title}' in Path of Exile 2?"),
            "Bosses" => format!("Tell me about the boss {clean_title} in Path of Exile 2."),
            "Endgame" => format!("How does {clean_title} work in the Path of Exile 2 endgame?"),
            "Crafting" => format!("How does {clean_title} work for crafting in Path of Exile 2?"),
            _ => format!("How does {clean_title} work in Path of Exile 2?"),
        };

        // Always include a RAG-grounded example (50% SYSTEM_RAG, 50% SYSTEM_TOOLS for direct-answer balance)
        let rag_excerpt = take_clean_summary(trimmed, 820);
        let user_rag = format!(
            "Retrieved Path of Exile 2 ground-truth excerpts:\n[1] (poe2wiki | {cat}) {title}:\n{rag_excerpt}\n\nQuestion:\n{q}"
        );
        let rag_sys = if wiki_qa % 2 == 0 { SYSTEM_RAG } else { SYSTEM_TOOLS };
        examples.push(SftExample {
            system: rag_sys.into(),
            turns: vec![
                SftTurn { role: "user".into(), content: user_rag },
                SftTurn { role: "assistant".into(), content: summary.clone() },
            ],
            category: "wiki_rag".into(),
        });
        wiki_qa += 1;

        rag_pool.push((cat.clone(), title.clone(), rag_excerpt, q.clone(), summary.clone()));

        // Also add a direct closed-book example for core mechanics/gems/uniques
        if matches!(
            cat.as_str(),
            "Mechanics" | "Endgame" | "Crafting" | "Bosses" | "Lore" | "Cargo:Gems" | "Cargo:UniqueItems"
        ) {
            examples.push(SftExample {
                system: SYSTEM_RAG.into(),
                turns: vec![
                    SftTurn { role: "user".into(), content: q },
                    SftTurn { role: "assistant".into(), content: summary },
                ],
                category: "wiki_direct".into(),
            });
            wiki_qa += 1;
        }
    }

    // 1b. Multi-Chunk Distractor RAG Examples (3 excerpts: 1 gold + 2 distractors in random slot [1..=3])
    //     Teaches selective reading comprehension for seq_len=1024 AND teaches SYSTEM_TOOLS not to
    //     call a tool unnecessarily when one of the retrieved excerpts already answers the question!
    let mut multi_chunk_rag = 0usize;
    if rag_pool.len() >= 10 {
        let target_multi = rag_pool.len().min(1600);
        for idx in 0..target_multi {
            let gold = &rag_pool[idx];
            let mut d1 = (next_u64(&mut rng) as usize) % rag_pool.len();
            if d1 == idx {
                d1 = (d1 + 1) % rag_pool.len();
            }
            let mut d2 = (next_u64(&mut rng) as usize) % rag_pool.len();
            while d2 == idx || d2 == d1 {
                d2 = (d2 + 1) % rag_pool.len();
            }

            let mut slots = [gold, &rag_pool[d1], &rag_pool[d2]];
            let gold_slot = (next_u64(&mut rng) as usize) % 3;
            slots.swap(0, gold_slot);

            let mut user_multi = String::from("Retrieved Path of Exile 2 ground-truth excerpts:\n");
            for (s_i, item) in slots.iter().enumerate() {
                let compact: String = item.2.chars().take(520).collect();
                user_multi.push_str(&format!(
                    "[{}] (poe2wiki | {}) {}:\n{}\n\n",
                    s_i + 1,
                    item.0,
                    item.1,
                    compact
                ));
            }
            user_multi.push_str(&format!("Question:\n{}", gold.3));

            let sys = if multi_chunk_rag % 2 == 0 {
                SYSTEM_TOOLS
            } else {
                SYSTEM_RAG
            };
            examples.push(SftExample {
                system: sys.into(),
                turns: vec![
                    SftTurn { role: "user".into(), content: user_multi },
                    SftTurn { role: "assistant".into(), content: gold.4.clone() },
                ],
                category: "multi_chunk_rag".into(),
            });
            multi_chunk_rag += 1;
        }
    }

    // 2. Official GGG KeywordPopups Glossary Q&A
    let mut keyword_glossary = 0usize;
    let popups = kb.list_dat_table_rows("KeywordPopups", 2000)?;
    for row in popups {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&row.raw_json) else {
            continue;
        };
        let term = v
            .get("Term")
            .and_then(|x| x.as_str())
            .or(row.display_name.as_deref())
            .unwrap_or("")
            .trim();
        let def = v
            .get("Definition")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim();
        if term.len() < 2 || def.len() < 20 {
            continue;
        }
        let clean_def = clean_game_markup(def);
        if clean_def.len() < 20 {
            continue;
        }
        let q = format!("What does '{term}' mean in Path of Exile 2?");
        let ans = format!("In Path of Exile 2, **{term}** means: {clean_def}");
        examples.push(SftExample {
            system: SYSTEM_RAG.into(),
            turns: vec![
                SftTurn { role: "user".into(), content: q },
                SftTurn { role: "assistant".into(), content: ans },
            ],
            category: "keyword_glossary".into(),
        });
        keyword_glossary += 1;
    }

    // 3. Passive Skill Tree Keystones, Notables & Ascendancies Q&A
    let mut passive_qa = 0usize;
    let passives = kb.list_key_passives()?;
    let mut keystones_for_paths = Vec::new();
    let mut notables_for_paths = Vec::new();
    for p in &passives {
        let kind = if p.is_keystone {
            keystones_for_paths.push(p.name.clone());
            "Keystone"
        } else if let Some(ref asc) = p.ascendancy {
            if p.is_notable {
                &format!("{asc} Ascendancy Notable")
            } else {
                &format!("{asc} Ascendancy Passive")
            }
        } else {
            if p.is_notable && p.ascendancy.is_none() {
                notables_for_paths.push(p.name.clone());
            }
            "Notable"
        };
        let stats_joined = p.stats.join("; ");
        if is_eval_holdout_passive(&p.name) {
            continue;
        }
        let q = format!(
            "What does the {kind} passive '{}' do in Path of Exile 2?",
            p.name
        );
        let ans = format!(
            "In Path of Exile 2, the {kind} **{}** (Node #{}) grants: {}.",
            p.name, p.node_id, stats_joined
        );
        examples.push(SftExample {
            system: SYSTEM_RAG.into(),
            turns: vec![
                SftTurn { role: "user".into(), content: q.clone() },
                SftTurn { role: "assistant".into(), content: ans.clone() },
            ],
            category: "passive_direct".into(),
        });
        passive_qa += 1;

        // Also add RAG-grounded passive lookup for Keystones and Ascendancy nodes (50% SYSTEM_TOOLS!)
        if p.is_keystone || p.ascendancy.is_some() {
            let user_rag = format!(
                "Retrieved Path of Exile 2 ground-truth excerpts:\n[1] (passive_tree | {kind}) {} #{}:\nPassive {kind} — {} [node #{}]: {}\n\nQuestion:\n{q}",
                p.name, p.node_id, p.name, p.node_id, stats_joined
            );
            let sys = if passive_qa % 2 == 0 { SYSTEM_TOOLS } else { SYSTEM_RAG };
            examples.push(SftExample {
                system: sys.into(),
                turns: vec![
                    SftTurn { role: "user".into(), content: user_rag },
                    SftTurn { role: "assistant".into(), content: ans },
                ],
                category: "passive_rag".into(),
            });
            passive_qa += 1;
        }
    }

    // 4. Multi-Hop Exact BFS `passive_path` Tool-Calling Trajectories
    //    Explicitly exclude all `poe2-eval` holdout pairs AND wrap 60% with distractor RAG
    //    excerpts so models learn to call `passive_path` even when RAG context is present!
    let mut tool_passive_path = 0usize;
    let mut pool = keystones_for_paths;
    pool.extend(notables_for_paths.into_iter().take(120));
    if pool.len() >= 2 {
        for _ in 0..750 {
            let a = &pool[(next_u64(&mut rng) as usize) % pool.len()];
            let b = &pool[(next_u64(&mut rng) as usize) % pool.len()];
            if a == b || is_eval_holdout_passive_path(a, b) {
                continue;
            }
            let Ok(path) = kb.passive_shortest_path(a, b) else {
                continue;
            };
            if path.hops == 0 || path.hops > 45 {
                continue;
            }
            let names: Vec<String> = path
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
            let tool_out = format!(
                "Shortest path from `{}` to `{}`: {} passive points (hops).\nRoute: {}",
                path.from.name,
                path.to.name,
                path.hops,
                names.join(" -> ")
            );
            let q = match tool_passive_path % 3 {
                0 => format!(
                    "How many passive points is the shortest path between {} and {} on the Path of Exile 2 passive skill tree?",
                    path.from.name, path.to.name
                ),
                1 => format!(
                    "Find the shortest passive tree route from {} to {} in Path of Exile 2.",
                    path.from.name, path.to.name
                ),
                _ => format!(
                    "How many skill points does it take to path from {} to {} on the PoE2 passive tree?",
                    path.from.name, path.to.name
                ),
            };
            let user_q = maybe_wrap_with_distractor_rag(&rag_pool, &mut rng, &q, 60);
            let tool_call = format!(
                "<tool_call>{}</tool_call>",
                json!({
                    "name": "passive_path",
                    "arguments": { "from": path.from.name, "to": path.to.name }
                })
            );
            let final_ans = format!(
                "The shortest path between **{}** and **{}** on the Path of Exile 2 passive skill tree is **{} passive points**.\n\nRoute: {}",
                path.from.name,
                path.to.name,
                path.hops,
                names.join(" -> ")
            );
            examples.push(SftExample {
                system: SYSTEM_TOOLS.into(),
                turns: vec![
                    SftTurn { role: "user".into(), content: user_q },
                    SftTurn { role: "assistant".into(), content: tool_call },
                    SftTurn {
                        role: "user".into(),
                        content: format!(
                            "Tool result from `passive_path`:\n{tool_out}\n\nNow provide the final concise Path of Exile 2 answer:"
                        ),
                    },
                    SftTurn { role: "assistant".into(), content: final_ans },
                ],
                category: "tool_passive_path".into(),
            });
            tool_passive_path += 1;
        }
    }

    // 5. Exact `poe2_calc` Tool-Calling Trajectories (Armour 10x, Non-Double-Dipping Conversion, Damage Scaling)
    //    Strictly exclude all `poe2-eval` holdout pairs AND wrap 60% with distractor RAG excerpts!
    let mut tool_poe2_calc = 0usize;
    let armour_vals = [2500.0, 4000.0, 6000.0, 8000.0, 12000.0, 14000.0, 16000.0, 20000.0, 28000.0, 45000.0];
    let hit_vals = [250.0, 450.0, 750.0, 1100.0, 1400.0, 2000.0, 3200.0, 5000.0];
    for _ in 0..400 {
        let arm = armour_vals[(next_u64(&mut rng) as usize) % armour_vals.len()];
        let hit = hit_vals[(next_u64(&mut rng) as usize) % hit_vals.len()];
        if is_eval_holdout_armour(arm, hit) {
            continue;
        }
        let res = calc_poe2_armour(arm, hit);
        let q = if tool_poe2_calc % 2 == 0 {
            format!(
                "What is the physical damage mitigation for {} Armour against a {} Physical hit in Path of Exile 2?",
                format_with_commas(arm as i64),
                format_with_commas(hit as i64)
            )
        } else {
            format!(
                "What is the physical damage mitigation for {:.0} Armour against a {:.0} Physical hit in Path of Exile 2?",
                arm, hit
            )
        };
        let user_q = maybe_wrap_with_distractor_rag(&rag_pool, &mut rng, &q, 60);
        let call = format!(
            "<tool_call>{}</tool_call>",
            json!({
                "name": "poe2_calc",
                "arguments": { "mode": "armour", "armour": arm, "hit_damage": hit }
            })
        );
        let tool_json = serde_json::to_string_pretty(&res)?;
        let ans = format!(
            "Using the Path of Exile 2 Armour formula `armour / (armour + 10 * hit_damage)` (capped at 90%), **{:.0} Armour** mitigates **{:.2}%** of a **{:.0} Physical hit**, reducing damage taken to **{:.1}**.",
            arm, res.physical_mitigation_pct, hit, res.damage_taken
        );
        examples.push(SftExample {
            system: SYSTEM_TOOLS.into(),
            turns: vec![
                SftTurn { role: "user".into(), content: user_q },
                SftTurn { role: "assistant".into(), content: call },
                SftTurn {
                    role: "user".into(),
                    content: format!("Tool result from `poe2_calc`:\n{tool_json}\n\nNow provide the final concise Path of Exile 2 answer:"),
                },
                SftTurn { role: "assistant".into(), content: ans },
            ],
            category: "tool_calc_armour".into(),
        });
        tool_poe2_calc += 1;
    }

    let dmg_bases = [100.0, 200.0, 250.0, 400.0, 500.0];
    let conv_pcts = [50.0, 60.0, 80.0, 100.0];
    let inc_vals = [50.0, 100.0, 150.0, 200.0];
    for _ in 0..240 {
        let base = dmg_bases[(next_u64(&mut rng) as usize) % dmg_bases.len()];
        let conv = conv_pcts[(next_u64(&mut rng) as usize) % conv_pcts.len()];
        let src_inc = inc_vals[(next_u64(&mut rng) as usize) % inc_vals.len()];
        let tgt_inc = inc_vals[(next_u64(&mut rng) as usize) % inc_vals.len()];
        let res = calc_poe2_conversion(base, conv, src_inc, tgt_inc, 0.0);
        let q = format!(
            "In Path of Exile 2, if a {:.0} Physical hit converts {:.0}% to Fire damage and you have {:.0}% increased Physical damage and {:.0}% increased Fire damage, what is the final total damage?",
            base, conv, src_inc, tgt_inc
        );
        let user_q = maybe_wrap_with_distractor_rag(&rag_pool, &mut rng, &q, 60);
        let call = format!(
            "<tool_call>{}</tool_call>",
            json!({
                "name": "poe2_calc",
                "arguments": {
                    "mode": "conversion",
                    "base_damage": base,
                    "convert_pct": conv,
                    "source_increased_pct": src_inc,
                    "target_increased_pct": tgt_inc,
                    "generic_increased_pct": 0.0
                }
            })
        );
        let tool_json = serde_json::to_string_pretty(&res)?;
        let ans = format!(
            "In Path of Exile 2, converted damage does **not** double-dip modifiers to the original damage type (increased Physical does not scale the converted Fire portion). The unconverted Physical portion deals **{:.1}** and the converted Fire portion deals **{:.1}**, for **{:.1} total damage**.",
            res.unconverted_final, res.converted_final, res.total_final
        );
        examples.push(SftExample {
            system: SYSTEM_TOOLS.into(),
            turns: vec![
                SftTurn { role: "user".into(), content: user_q },
                SftTurn { role: "assistant".into(), content: call },
                SftTurn {
                    role: "user".into(),
                    content: format!("Tool result from `poe2_calc`:\n{tool_json}\n\nNow provide the final concise Path of Exile 2 answer:"),
                },
                SftTurn { role: "assistant".into(), content: ans },
            ],
            category: "tool_calc_conversion".into(),
        });
        tool_poe2_calc += 1;
    }

    for _ in 0..200 {
        let base = dmg_bases[(next_u64(&mut rng) as usize) % dmg_bases.len()];
        let inc1 = inc_vals[(next_u64(&mut rng) as usize) % inc_vals.len()];
        let inc2 = inc_vals[(next_u64(&mut rng) as usize) % inc_vals.len()];
        let more1 = [20.0, 30.0, 40.0, 50.0][(next_u64(&mut rng) as usize) % 4];
        let cc = [0.0, 25.0, 50.0, 100.0][(next_u64(&mut rng) as usize) % 4];
        let res = calc_damage_scaling(base, &[inc1, inc2], &[more1], cc, 100.0);
        let q = format!(
            "Calculate the average hit in Path of Exile 2 for {:.0} base damage with {:.0}% and {:.0}% increased damage, {:.0}% more damage, and {:.0}% critical hit chance (base +100% crit damage bonus).",
            base, inc1, inc2, more1, cc
        );
        let user_q = maybe_wrap_with_distractor_rag(&rag_pool, &mut rng, &q, 60);
        let call = format!(
            "<tool_call>{}</tool_call>",
            json!({
                "name": "poe2_calc",
                "arguments": {
                    "mode": "damage",
                    "base_damage": base,
                    "increased_pct": [inc1, inc2],
                    "more_pct": [more1],
                    "crit_chance_pct": cc,
                    "crit_bonus_pct": 100.0
                }
            })
        );
        let tool_json = serde_json::to_string_pretty(&res)?;
        let ans = format!(
            "Increased modifiers sum additively (+{:.0}%) while More modifiers multiply (x{:.2}). Non-crit hit is **{:.1}**, critical hit is **{:.1}**, and average hit at {:.0}% crit chance is **{:.1}**.",
            res.total_increased_pct,
            res.total_more_multiplier,
            res.non_crit_hit,
            res.crit_hit,
            cc,
            res.average_hit
        );
        examples.push(SftExample {
            system: SYSTEM_TOOLS.into(),
            turns: vec![
                SftTurn { role: "user".into(), content: user_q },
                SftTurn { role: "assistant".into(), content: call },
                SftTurn {
                    role: "user".into(),
                    content: format!("Tool result from `poe2_calc`:\n{tool_json}\n\nNow provide the final concise Path of Exile 2 answer:"),
                },
                SftTurn { role: "assistant".into(), content: ans },
            ],
            category: "tool_calc_damage".into(),
        });
        tool_poe2_calc += 1;
    }

    // 6. Structured `lookup_game_row` Tool-Calling Trajectories (ActiveSkills, WorldAreas, Ascendancy, Quest)
    let mut tool_dat_lookup = 0usize;
    for table in ["ActiveSkills", "WorldAreas", "Ascendancy", "Quest"] {
        let rows = kb.list_dat_table_rows(table, 220)?;
        for row in rows {
            let Some(name) = row.display_name.as_deref() else {
                continue;
            };
            let name = name.trim();
            if name.len() < 3 || row.summary_text.trim().len() < 25 || is_eval_holdout_wiki(name) {
                continue;
            }
            let summary = clean_game_markup(&row.summary_text);
            let q = format!("Look up the exact Path of Exile 2 `{table}` data for '{name}'.");
            let user_q = maybe_wrap_with_distractor_rag(&rag_pool, &mut rng, &q, 60);
            let call = format!(
                "<tool_call>{}</tool_call>",
                json!({
                    "name": "lookup_game_row",
                    "arguments": { "table": table, "name": name }
                })
            );
            let tool_out = format!("- [{table}] {name}: {summary}");
            let ans = format!("From Path of Exile 2 `{table}` data for **{name}**: {summary}");
            examples.push(SftExample {
                system: SYSTEM_TOOLS.into(),
                turns: vec![
                    SftTurn { role: "user".into(), content: user_q },
                    SftTurn { role: "assistant".into(), content: call },
                    SftTurn {
                        role: "user".into(),
                        content: format!("Tool result from `lookup_game_row`:\n{tool_out}\n\nNow provide the final concise Path of Exile 2 answer:"),
                    },
                    SftTurn { role: "assistant".into(), content: ans },
                ],
                category: "tool_dat_lookup".into(),
            });
            tool_dat_lookup += 1;
        }
    }

    // 7. True Multi-Turn Back-and-Forth PoE2 Conversations (for 1024 -> 4096+ chat memory!)
    let mut multi_turn_chat = 0usize;

    // 7a. 900 2-to-3-turn clean multi-turn comparison & memory-recall conversations
    //     Matches `agent.rs` multi-turn history format (prior user turns have NO old RAG dumps;
    //     only the latest user turn carries fresh RAG excerpts, 75% SYSTEM_TOOLS direct answers!).
    if rag_pool.len() >= 10 {
        for idx in 0..900usize {
            let a = &rag_pool[(next_u64(&mut rng) as usize) % rag_pool.len()];
            let mut b_idx = (next_u64(&mut rng) as usize) % rag_pool.len();
            if a.1 == rag_pool[b_idx].1 {
                b_idx = (b_idx + 1) % rag_pool.len();
            }
            let b = &rag_pool[b_idx];
            let a_short: String = a.4.chars().take(280).collect();
            let b_short: String = b.4.chars().take(280).collect();
            let b_exc: String = b.2.chars().take(420).collect();

            let mut turns = vec![
                SftTurn { role: "user".into(), content: a.3.clone() },
                SftTurn { role: "assistant".into(), content: a_short.clone() },
                SftTurn {
                    role: "user".into(),
                    content: format!(
                        "Retrieved Path of Exile 2 ground-truth excerpts:\n[1] (poe2wiki | {}) {}:\n{}\n\nQuestion:\nThanks! Now explain '{}', and briefly remind me what topic we discussed first.",
                        b.0, b.1, b_exc, b.1
                    ),
                },
                SftTurn {
                    role: "assistant".into(),
                    content: format!(
                        "First we covered **{}**.\n\nFor **{}**: {}",
                        a.1, b.1, b_short
                    ),
                },
            ];
            if idx % 3 == 0 {
                turns.push(SftTurn {
                    role: "user".into(),
                    content: "Quick recap: what two Path of Exile 2 topics did we just go over in this chat?".into(),
                });
                turns.push(SftTurn {
                    role: "assistant".into(),
                    content: format!(
                        "We covered two Path of Exile 2 topics in this conversation:\n1. **{}**\n2. **{}**",
                        a.1, b.1
                    ),
                });
            }
            let sys = if idx % 4 == 0 { SYSTEM_RAG } else { SYSTEM_TOOLS };
            examples.push(SftExample {
                system: sys.into(),
                turns,
                category: "multi_turn_rag".into(),
            });
            multi_turn_chat += 1;
        }
    }

    // 7b. 200 2-turn iterative Armour build math follow-ups (clean Turn 1 matching `agent.rs` history!)
    for _ in 0..200 {
        let arm = armour_vals[(next_u64(&mut rng) as usize) % armour_vals.len()];
        let h1 = hit_vals[(next_u64(&mut rng) as usize) % hit_vals.len()];
        let mut h2 = hit_vals[(next_u64(&mut rng) as usize) % hit_vals.len()];
        if (h1 - h2).abs() < 1.0 {
            h2 = h1 + 500.0;
        }
        if is_eval_holdout_armour(arm, h1) || is_eval_holdout_armour(arm, h2) {
            continue;
        }
        let r1 = calc_poe2_armour(arm, h1);
        let r2 = calc_poe2_armour(arm, h2);
        let q1 = format!(
            "My character has {} Armour in Path of Exile 2. How much of a {} Physical hit does that mitigate?",
            format_with_commas(arm as i64),
            format_with_commas(h1 as i64)
        );
        let a1 = format!(
            "With **{} Armour** against a **{} Physical hit**, PoE2 mitigates **{:.2}%** ({:.1} damage taken).",
            format_with_commas(arm as i64), format_with_commas(h1 as i64), r1.physical_mitigation_pct, r1.damage_taken
        );
        let q2 = format!(
            "Using that same Armour value from earlier, what is my mitigation if a boss hits me for {} Physical damage instead?",
            format_with_commas(h2 as i64)
        );
        let u2 = maybe_wrap_with_distractor_rag(&rag_pool, &mut rng, &q2, 60);
        let c2 = format!(
            "<tool_call>{}</tool_call>",
            json!({ "name": "poe2_calc", "arguments": { "mode": "armour", "armour": arm, "hit_damage": h2 } })
        );
        let a2 = format!(
            "Keeping your **{} Armour** against a **{} Physical hit**, mitigation is **{:.2}%** ({:.1} damage taken).",
            format_with_commas(arm as i64), format_with_commas(h2 as i64), r2.physical_mitigation_pct, r2.damage_taken
        );
        examples.push(SftExample {
            system: SYSTEM_TOOLS.into(),
            turns: vec![
                SftTurn { role: "user".into(), content: q1 },
                SftTurn { role: "assistant".into(), content: a1 },
                SftTurn { role: "user".into(), content: u2 },
                SftTurn { role: "assistant".into(), content: c2 },
                SftTurn {
                    role: "user".into(),
                    content: format!("Tool result from `poe2_calc`:\n{}\n\nNow provide the final concise Path of Exile 2 answer:", serde_json::to_string_pretty(&r2)?),
                },
                SftTurn { role: "assistant".into(), content: a2 },
            ],
            category: "multi_turn_calc".into(),
        });
        multi_turn_chat += 1;
    }

    // 7c. 180 2-turn multi-stop Passive Tree pathing follow-ups (clean Turn 1 matching `agent.rs` history!)
    if pool.len() >= 3 {
        for _ in 0..180 {
            let a = &pool[(next_u64(&mut rng) as usize) % pool.len()];
            let b = &pool[(next_u64(&mut rng) as usize) % pool.len()];
            let c = &pool[(next_u64(&mut rng) as usize) % pool.len()];
            if a == b || b == c || a == c
                || is_eval_holdout_passive_path(a, b)
                || is_eval_holdout_passive_path(b, c)
            {
                continue;
            }
            let (Ok(p1), Ok(p2)) = (kb.passive_shortest_path(a, b), kb.passive_shortest_path(b, c)) else {
                continue;
            };
            if p1.hops == 0 || p1.hops > 35 || p2.hops == 0 || p2.hops > 35 {
                continue;
            }
            let q1 = format!(
                "I'm starting at {} and pathing to {} on the Path of Exile 2 passive skill tree.",
                p1.from.name, p1.to.name
            );
            let a1 = format!("The shortest path from **{}** to **{}** takes **{} passive points**.", p1.from.name, p1.to.name, p1.hops);
            let q2 = format!(
                "From that destination node I just reached, how many more passive points is it to {}?",
                p2.to.name
            );
            let u2 = maybe_wrap_with_distractor_rag(&rag_pool, &mut rng, &q2, 60);
            let c2 = format!(
                "<tool_call>{}</tool_call>",
                json!({ "name": "passive_path", "arguments": { "from": p2.from.name, "to": p2.to.name } })
            );
            let out2 = format!("Shortest path from `{}` to `{}`: {} passive points (hops).", p2.from.name, p2.to.name, p2.hops);
            let a2 = format!(
                "Continuing from **{}** to **{}** takes **{} more passive points** ({} points total for both legs).",
                p2.from.name, p2.to.name, p2.hops, p1.hops + p2.hops
            );
            examples.push(SftExample {
                system: SYSTEM_TOOLS.into(),
                turns: vec![
                    SftTurn { role: "user".into(), content: q1 },
                    SftTurn { role: "assistant".into(), content: a1 },
                    SftTurn { role: "user".into(), content: u2 },
                    SftTurn { role: "assistant".into(), content: c2 },
                    SftTurn { role: "user".into(), content: format!("Tool result from `passive_path`:\n{out2}\n\nNow provide the final concise Path of Exile 2 answer:") },
                    SftTurn { role: "assistant".into(), content: a2 },
                ],
                category: "multi_turn_path".into(),
            });
            multi_turn_chat += 1;
        }
    }

    // Write all SFT examples to JSONL
    let file = File::create(out_path)
        .with_context(|| format!("Failed to create SFT JSONL {}", out_path.display()))?;
    let mut w = BufWriter::with_capacity(4 << 20, file);
    for ex in &examples {
        writeln!(w, "{}", serde_json::to_string(ex)?)?;
    }
    w.flush()?;

    Ok(SftBuildReport {
        wiki_qa,
        multi_chunk_rag,
        keyword_glossary,
        passive_qa,
        tool_passive_path,
        tool_poe2_calc,
        tool_dat_lookup,
        poe2db_crafting,
        multi_turn_chat,
        total_examples: examples.len(),
    })
}

/// Wraps a tool-requiring question inside 2 realistic distractor RAG excerpts `prob_pct`% of the time,
/// preventing models from learning the shortcut "RAG excerpts present => never emit <tool_call>".
fn maybe_wrap_with_distractor_rag(
    rag_pool: &[(String, String, String, String, String)],
    rng: &mut u64,
    question: &str,
    prob_pct: u64,
) -> String {
    if rag_pool.len() < 4 || (next_u64(rng) % 100) >= prob_pct {
        return question.to_string();
    }
    let i1 = (next_u64(rng) as usize) % rag_pool.len();
    let mut i2 = (next_u64(rng) as usize) % rag_pool.len();
    if i2 == i1 {
        i2 = (i2 + 1) % rag_pool.len();
    }
    let e1: String = rag_pool[i1].2.chars().take(300).collect();
    let e2: String = rag_pool[i2].2.chars().take(300).collect();
    format!(
        "Retrieved Path of Exile 2 ground-truth excerpts:\n[1] (poe2wiki | {}) {}:\n{}\n\n[2] (poe2wiki | {}) {}:\n{}\n\nQuestion:\n{}",
        rag_pool[i1].0, rag_pool[i1].1, e1, rag_pool[i2].0, rag_pool[i2].1, e2, question
    )
}

fn take_clean_summary(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for para in text.split("\n\n") {
        let p = para.trim();
        if p.is_empty() || p.starts_with("==") || p.starts_with("[[") || p.starts_with('{') {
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
    clean_game_markup(&out)
}

fn clean_game_markup(input: &str) -> String {
    // Strip PoE2 client inline tooltip brackets like `[Armour|Armour]` -> `Armour` or `[Spirit]` -> `Spirit`
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '[' {
            let mut inner = String::new();
            let mut closed = false;
            for c in chars.by_ref() {
                if c == ']' {
                    closed = true;
                    break;
                }
                inner.push(c);
            }
            if closed {
                if let Some((_, display)) = inner.split_once('|') {
                    out.push_str(display);
                } else {
                    out.push_str(&inner);
                }
            } else {
                out.push('[');
                out.push_str(&inner);
            }
        } else {
            out.push(ch);
        }
    }
    out.trim().to_string()
}

fn format_with_commas(n: i64) -> String {
    let s = n.abs().to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    if n < 0 {
        out.push('-');
    }
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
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
