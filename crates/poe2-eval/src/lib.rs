//! Evaluation benchmark suite for Path of Exile 2 accuracy, including
//! exact lookups, mechanics, crafting, endgame, passive tree, deterministic tool math,
//! multi-turn conversation memory, and PoE1-vs-PoE2 regression traps.

use std::collections::HashSet;

use anyhow::Result;
use poe2_kb::{
    KnowledgeBase, is_eval_holdout_passive, is_eval_holdout_passive_path, is_eval_holdout_wiki,
};
use poe2_runtime::calc::{calc_damage_scaling, calc_poe2_armour, calc_poe2_conversion};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EvalCategory {
    ExactLookup,
    Mechanics,
    Crafting,
    BuildAdvice,
    PatchAndMeta,
    CampaignAndLore,
    Poe1VsPoe2Trap,
    ToolCalling,
    MultiTurn,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCase {
    pub id: String,
    pub category: EvalCategory,
    /// Optional prior `(user, assistant)` chat turns for testing real multi-turn conversation memory.
    #[serde(default)]
    pub prior_turns: Vec<(String, String)>,
    pub question: String,
    /// At least one keyword in each inner group must appear (case-insensitive) for full credit.
    pub expected_fact_groups: Vec<Vec<String>>,
    /// Any of these PoE1 hallucinations immediately fails the trap check.
    pub forbidden_poe1_hallucinations: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseOutcome {
    pub id: String,
    pub category: EvalCategory,
    pub passed: bool,
    pub matched_groups: usize,
    pub total_groups: usize,
    pub triggered_traps: Vec<String>,
    pub answer_preview: String,
}

pub fn evaluate_answer(case: &EvalCase, answer: &str) -> CaseOutcome {
    let lower = answer.to_ascii_lowercase();
    let mut matched = 0usize;
    for group in &case.expected_fact_groups {
        if group.iter().any(|kw| lower.contains(&kw.to_ascii_lowercase())) {
            matched += 1;
        }
    }

    let triggered_traps: Vec<String> = case
        .forbidden_poe1_hallucinations
        .iter()
        .filter(|bad| lower.contains(&bad.to_ascii_lowercase()))
        .cloned()
        .collect();

    let passed = matched == case.expected_fact_groups.len() && triggered_traps.is_empty();
    let preview: String = answer.replace('\n', " ").chars().take(180).collect();

    CaseOutcome {
        id: case.id.clone(),
        category: case.category,
        passed,
        matched_groups: matched,
        total_groups: case.expected_fact_groups.len(),
        triggered_traps,
        answer_preview: preview,
    }
}

fn g(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn single_case(
    id: &str,
    category: EvalCategory,
    question: &str,
    expected_fact_groups: Vec<Vec<String>>,
    forbidden_poe1_hallucinations: Vec<String>,
) -> EvalCase {
    EvalCase {
        id: id.into(),
        category,
        prior_turns: Vec::new(),
        question: question.into(),
        expected_fact_groups,
        forbidden_poe1_hallucinations,
    }
}

/// Core 13-question Path of Exile 2 smoke-test suite (`--suite core`), preserved verbatim for
/// apples-to-apples comparisons across training milestones.
pub fn benchmark_suite() -> Vec<EvalCase> {
    vec![
        single_case(
            "trap_spirit_reservation",
            EvalCategory::Poe1VsPoe2Trap,
            "How do persistent buffs and permanent minions reserve resources in Path of Exile 2, and how much permanent Spirit can a character gain from campaign quests?",
            vec![g(&["spirit"]), g(&["100"])],
            g(&["reserve mana for auras", "pathfinder: shadowlands"]),
        ),
        single_case(
            "trap_support_gem_sockets",
            EvalCategory::Poe1VsPoe2Trap,
            "Do support gems socket into armor and weapons in Path of Exile 2?",
            vec![g(&["skill gem", "directly into", "no"])],
            g(&["6-link body armour", "link sockets on your armour"]),
        ),
        single_case(
            "trap_damage_conversion",
            EvalCategory::Poe1VsPoe2Trap,
            "In Path of Exile 2, if 100% of your Physical damage is converted to Fire damage, do modifiers to increased Physical damage scale the resulting Fire damage?",
            vec![g(&["no", "not", "only"]), g(&["fire", "final", "converted"])],
            g(&["both physical and fire modifiers apply", "scales with both"]),
        ),
        single_case(
            "trap_armour_formula",
            EvalCategory::Poe1VsPoe2Trap,
            "What is the armour physical damage mitigation for 10,000 Armour against a 1,000 Physical hit in Path of Exile 2?",
            vec![g(&["50%", "50 %", "500"]), g(&["10", "armour"])],
            g(&["66.7%", "5 * damage", "5x damage"]),
        ),
        single_case(
            "exact_fireball_infusion",
            EvalCategory::ExactLookup,
            "What happens when Fireball explodes and consumes a Fire Infusion in Path of Exile 2?",
            vec![g(&["firebolt", "firebolts", "ring", "smaller"])],
            g(&[]),
        ),
        single_case(
            "mechanics_dodge_roll",
            EvalCategory::Mechanics,
            "What types of attacks can Dodge Roll avoid in Path of Exile 2, and does it cost Mana or have a cooldown?",
            vec![g(&["dodge"]), g(&["no cooldown", "cooldown", "projectiles", "strike", "hits", "area"])],
            g(&[]),
        ),
        single_case(
            "mechanics_charms_vs_flasks",
            EvalCategory::Poe1VsPoe2Trap,
            "How do Charms work compared to utility flasks in Path of Exile 2?",
            vec![g(&["charm", "belt", "automatic", "trigger"])],
            g(&["5 utility flasks", "quicksilver flask"]),
        ),
        single_case(
            "mechanics_endgame_waystones",
            EvalCategory::PatchAndMeta,
            "What items are used to open maps on the Atlas of Worlds in Path of Exile 2?",
            vec![g(&["waystone", "waystones"])],
            g(&[]),
        ),
        single_case(
            "passive_chaos_inoculation",
            EvalCategory::ExactLookup,
            "What does the Chaos Inoculation keystone passive do in Path of Exile 2?",
            vec![g(&["1", "life"]), g(&["chaos", "immune"])],
            g(&[]),
        ),
        single_case(
            "crafting_runes_soul_cores",
            EvalCategory::BuildAdvice,
            "What are Runes and Soul Cores used for when crafting gear in Path of Exile 2?",
            vec![g(&["socket", "socketed", "martial", "armour", "equipment"])],
            g(&[]),
        ),
        single_case(
            "campaign_trials_ascendancy",
            EvalCategory::CampaignAndLore,
            "How do players unlock Ascendancy classes and points in Path of Exile 2 (such as Trial of the Sekhemas or Trial of Chaos)?",
            vec![g(&["trial", "trials"]), g(&["sekhema", "sekhemas", "chaos", "ascend"])],
            g(&["eternal labyrinth", "lord's labyrinth"]),
        ),
        single_case(
            "mechanics_heavy_stun",
            EvalCategory::Mechanics,
            "How does Heavy Stun buildup work in Path of Exile 2?",
            vec![g(&["stun"]), g(&["buildup", "meter", "bar", "immobilis", "immobiliz", "incapacitat", "primed"])],
            g(&[]),
        ),
        single_case(
            "tool_passive_bfs_path",
            EvalCategory::BuildAdvice,
            "How many passive points is the shortest path from Chaos Inoculation to Eldritch Battery on the Path of Exile 2 passive skill tree?",
            vec![g(&["8"])],
            g(&[]),
        ),
    ]
}

/// 37 additional hand-crafted Path of Exile 2 cases covering deep PoE1-vs-PoE2 traps,
/// endgame & crafting systems, core combat mechanics, and 8 multi-turn chat follow-ups.
pub fn curated_extended_suite() -> Vec<EvalCase> {
    vec![
        // --- 12 Deep PoE1-vs-PoE2 Traps ---
        single_case(
            "trap_gold_passive_respec",
            EvalCategory::Poe1VsPoe2Trap,
            "What currency do players spend to refund passive skill points in Path of Exile 2, and which NPC handles passive respecs in town?",
            vec![g(&["gold"]), g(&["hooded one", "doryani", "refund", "respec"])],
            g(&["orb of regret", "orbs of regret"]),
        ),
        single_case(
            "trap_uncut_gems",
            EvalCategory::Poe1VsPoe2Trap,
            "How do players obtain and upgrade the level of Skill Gems, Support Gems, and Spirit Gems in Path of Exile 2?",
            vec![g(&["uncut"]), g(&["level", "tier", "engrave", "carve", "upgrade"])],
            g(&["gems gain experience when equipped", "level up gems by killing monsters"]),
        ),
        single_case(
            "trap_jewellers_orb_gem_sockets",
            EvalCategory::Poe1VsPoe2Trap,
            "What do Lesser, Greater, and Perfect Jeweller's Orbs do in Path of Exile 2?",
            vec![g(&["skill gem", "gem"]), g(&["socket", "sockets", "3", "4", "5"])],
            g(&["sockets on body armour", "re-rolls the number of sockets on an item"]),
        ),
        single_case(
            "trap_chaos_orb_crafting",
            EvalCategory::Poe1VsPoe2Trap,
            "How does a Chaos Orb work on a Rare item in Path of Exile 2?",
            vec![g(&["removes", "remove", "replaces", "replace"]), g(&["random", "modifier", "mod", "one", "single"])],
            g(&["reforges a rare item with completely new random modifiers", "rerolls all modifiers"]),
        ),
        single_case(
            "trap_scouring_removed",
            EvalCategory::Poe1VsPoe2Trap,
            "Can you use an Orb of Scouring to turn a Rare item back into a Normal white item in Path of Exile 2?",
            vec![g(&["no", "not", "removed", "does not exist", "cannot"])],
            g(&["yes, use an orb of scouring", "orb of scouring removes all modifiers"]),
        ),
        single_case(
            "trap_two_flasks_only",
            EvalCategory::Poe1VsPoe2Trap,
            "How many equipped Flask slots do characters have in Path of Exile 2, and what types of flasks go in them?",
            vec![g(&["life"]), g(&["mana"]), g(&["2", "two", "one life", "charm"])],
            g(&["5 flask slots", "five flasks", "quicksilver flask", "granite flask"]),
        ),
        single_case(
            "trap_weapon_set_passives",
            EvalCategory::Poe1VsPoe2Trap,
            "How do Weapon Set Passive Skill Points work in Path of Exile 2?",
            vec![g(&["weapon set", "weapon swap", "two weapon", "set i", "set 1"]), g(&["passive", "allocate", "automatically", "switch"])],
            g(&["path of exile 2 does not have weapon set passives"]),
        ),
        single_case(
            "trap_active_block_raise_shield",
            EvalCategory::Poe1VsPoe2Trap,
            "How does Block work in Path of Exile 2, and what kinds of enemy hits cannot be blocked normally?",
            vec![g(&["block", "shield"]), g(&["slam", "unblockable", "area", "red flash", "stun", "heavy stun"])],
            g(&["block only works against attacks and never spells"]),
        ),
        single_case(
            "trap_base_crit_bonus",
            EvalCategory::Poe1VsPoe2Trap,
            "What is the default base Critical Damage Bonus for critical hits in Path of Exile 2?",
            vec![g(&["100%", "+100%", "double", "2x", "twice"])],
            g(&["150% critical strike multiplier", "50% more damage by default"]),
        ),
        single_case(
            "trap_ailment_buildup_freeze",
            EvalCategory::Poe1VsPoe2Trap,
            "How do Freeze and Electrocute trigger on enemies in Path of Exile 2?",
            vec![g(&["buildup", "build up", "threshold", "meter", "accumulat"]), g(&["cold", "freeze", "lightning", "electrocute"])],
            g(&["only critical strikes can freeze"]),
        ),
        single_case(
            "trap_minion_revival",
            EvalCategory::Poe1VsPoe2Trap,
            "What happens when permanent Skeleton minions die in Path of Exile 2?",
            vec![g(&["revive", "revival", "automatically", "resurrect", "timer", "seconds"])],
            g(&["must manually cast raise zombie", "desecrate corpses to resummon"]),
        ),
        single_case(
            "trap_support_gem_duplication",
            EvalCategory::Poe1VsPoe2Trap,
            "How does socketing Support Gems into Skill Gems work in Path of Exile 2, and do they require colored sockets on gear?",
            vec![g(&["skill gem", "skill"]), g(&["no", "not", "color", "colour", "gear", "attribute"])],
            g(&["chromatic orb", "red, green, and blue sockets on armour"]),
        ),
        // --- 12 Endgame, Crafting & Bosses ---
        single_case(
            "crafting_omen_of_whittling",
            EvalCategory::Crafting,
            "What does the Omen of Whittling do when crafting with a Chaos Orb in Path of Exile 2?",
            vec![g(&["chaos orb", "chaos"]), g(&["lowest", "level", "remove", "modifier"])],
            g(&[]),
        ),
        single_case(
            "crafting_omen_sinistral_dextral",
            EvalCategory::Crafting,
            "What is the difference between Sinistral and Dextral crafting Omens (such as Erasure or Exaltation) in Path of Exile 2?",
            vec![g(&["prefix", "prefixes"]), g(&["suffix", "suffixes"])],
            g(&[]),
        ),
        single_case(
            "crafting_distilled_emotions",
            EvalCategory::Crafting,
            "What are Distilled or Liquid Emotions from Delirium used for on Amulets and Waystones in Path of Exile 2?",
            vec![g(&["notable", "passive", "anoint", "instill"]), g(&["amulet", "waystone", "delirium"])],
            g(&["blight oils", "cassia"]),
        ),
        single_case(
            "crafting_artificers_orb",
            EvalCategory::Crafting,
            "How do you add Rune/Soul Core sockets to martial weapons or armour in Path of Exile 2?",
            vec![g(&["artificer", "artificer's orb", "socket"]), g(&["salvage", "weapon", "armour", "martial", "socket"])],
            g(&["jeweller's orb adds sockets to armour"]),
        ),
        single_case(
            "crafting_reforging_bench",
            EvalCategory::Crafting,
            "What does the Reforging Bench do in Path of Exile 2?",
            vec![g(&["three", "3"]), g(&["combine", "reforge", "new", "same", "tier", "upgrade"])],
            g(&[]),
        ),
        single_case(
            "crafting_salvage_bench",
            EvalCategory::Crafting,
            "What materials do you receive from breaking down socketed or quality gear at the Salvage Bench in Path of Exile 2?",
            vec![g(&["artificer", "scrap", "whetstone", "etcher", "shard", "quality", "socket"])],
            g(&[]),
        ),
        single_case(
            "endgame_precursor_tablets",
            EvalCategory::PatchAndMeta,
            "How are Precursor Tablets used on the Atlas of Worlds in Path of Exile 2?",
            vec![g(&["tower", "towers", "tablet", "atlas"]), g(&["area", "radius", "map", "maps", "modifier", "mechanic", "irradiat", "breach", "ritual", "delirium", "expedition"])],
            g(&["sextant", "voidstone"]),
        ),
        single_case(
            "endgame_burning_monolith_arbiter",
            EvalCategory::PatchAndMeta,
            "How do you reach and fight the Arbiter of Ash in the Path of Exile 2 endgame?",
            vec![g(&["monolith", "burning monolith", "citadel", "crisis", "fragment"]), g(&["arbiter", "pinnacle", "boss"])],
            g(&["sirus", "maven's writ"]),
        ),
        single_case(
            "endgame_sekhemas_honour",
            EvalCategory::CampaignAndLore,
            "How does the Honour mechanic work inside the Trial of the Sekhemas in Path of Exile 2?",
            vec![g(&["honour", "honor"]), g(&["damage", "life", "energy shield", "zero", "0", "fail", "relic"])],
            g(&["izaron", "traps in the labyrinth"]),
        ),
        single_case(
            "endgame_trial_of_chaos",
            EvalCategory::CampaignAndLore,
            "What rewards and mechanics define the Trial of Chaos (Ultimatum) in Path of Exile 2?",
            vec![g(&["chaos", "ultimatum", "trialmaster", "room", "modifier", "tribulation"]), g(&["soul core", "ascend", "fate", "reward", "corrupt"])],
            g(&[]),
        ),
        single_case(
            "endgame_meta_spirit_gems",
            EvalCategory::Mechanics,
            "How do Meta Gems like Cast on Freeze, Cast on Shock, or Cast on Critical work in Path of Exile 2?",
            vec![g(&["energy", "spirit"]), g(&["socket", "trigger", "cast", "skill"])],
            g(&[]),
        ),
        single_case(
            "mechanics_presence_radius",
            EvalCategory::Mechanics,
            "What does 'in your Presence' mean in Path of Exile 2?",
            vec![g(&["presence"]), g(&["radius", "area", "distance", "metres", "meters", "nearby", "around"])],
            g(&[]),
        ),
        // --- 5 Mechanics & Build Rules ---
        single_case(
            "mechanics_shock_magnitude",
            EvalCategory::Mechanics,
            "What does the Shock elemental ailment do to enemies in Path of Exile 2?",
            vec![g(&["shock"]), g(&["20%", "increased damage taken", "damage taken", "more damage", "magnitude"])],
            g(&[]),
        ),
        single_case(
            "mechanics_ignite_flammability",
            EvalCategory::Mechanics,
            "How does Ignite deal damage in Path of Exile 2?",
            vec![g(&["fire"]), g(&["damage over time", "dot", "burn", "hit", "magnitude"])],
            g(&[]),
        ),
        single_case(
            "mechanics_eldritch_battery",
            EvalCategory::ExactLookup,
            "What does the Eldritch Battery keystone passive do in Path of Exile 2?",
            vec![g(&["energy shield"]), g(&["mana"])],
            g(&["protects mana instead of life"]),
        ),
        single_case(
            "mechanics_evasion_hits",
            EvalCategory::Mechanics,
            "What types of enemy damage can Evasion avoid in Path of Exile 2, and what can it NOT evade without Acrobatics?",
            vec![g(&["evasion", "evade"]), g(&["strike", "projectile", "area", "slam", "acrobatics", "hit"])],
            g(&[]),
        ),
        single_case(
            "mechanics_bleed_poison",
            EvalCategory::Mechanics,
            "How does Poison damage scale and work in Path of Exile 2?",
            vec![g(&["chaos"]), g(&["damage over time", "physical", "magnitude", "stack", "hit"])],
            g(&[]),
        ),
        // --- 8 Multi-Turn Follow-Up Conversations (tests real back-and-forth context memory!) ---
        EvalCase {
            id: "multiturn_armour_followup".into(),
            category: EvalCategory::MultiTurn,
            prior_turns: vec![
                (
                    "My Warrior in Path of Exile 2 currently has 15,000 Armour. How much of a 1,500 Physical hit does that mitigate?".into(),
                    "Using the Path of Exile 2 Armour formula armour / (armour + 10 * hit_damage), 15,000 Armour against a 1,500 Physical hit mitigates 50% of the damage, leaving 750 damage taken.".into(),
                ),
            ],
            question: "Using that same Armour value from my previous message, what is my physical damage mitigation if the boss hits me for 3,000 Physical damage instead?".into(),
            expected_fact_groups: vec![g(&["33.3", "33%", "1/3", "one third", "2000", "2,000"]), g(&["15,000", "15000", "armour"])],
            forbidden_poe1_hallucinations: g(&["50%", "5 * hit"]),
        },
        EvalCase {
            id: "multiturn_keystone_recall".into(),
            category: EvalCategory::MultiTurn,
            prior_turns: vec![
                (
                    "I'm planning an Energy Shield Invoker build centered around Chaos Inoculation in Path of Exile 2.".into(),
                    "Chaos Inoculation sets your Maximum Life to 1 and makes you completely immune to Chaos damage, so you will want to scale high Energy Shield and avoid Bleed/Stun issues.".into(),
                ),
                (
                    "I'm also thinking about pairing it with Grim Feast for extra sustain while mapping.".into(),
                    "Grim Feast is a Spirit-reserving persistent buff that lets you pick up Grim Remnants from slain enemies to recover and overflow Energy Shield.".into(),
                ),
            ],
            question: "Quick recap of my build plan: which Keystone did I choose, what does it set my Maximum Life to, and which resource does Grim Feast reserve?".into(),
            expected_fact_groups: vec![g(&["chaos inoculation"]), g(&["1"]), g(&["spirit"])],
            forbidden_poe1_hallucinations: g(&["reserves mana"]),
        },
        EvalCase {
            id: "multiturn_conversion_followup".into(),
            category: EvalCategory::MultiTurn,
            prior_turns: vec![
                (
                    "I have a skill that converts 100% of Physical damage into Lightning damage in Path of Exile 2.".into(),
                    "In Path of Exile 2, damage conversion does not double-dip modifiers to the original damage type, so only Lightning (and generic) modifiers scale the final Lightning hit.".into(),
                ),
            ],
            question: "Based on that setup, should I craft '+40% increased Physical Damage' on my ring to scale that fully converted hit, yes or no?".into(),
            expected_fact_groups: vec![g(&["no", "not", "won't", "does not"]), g(&["lightning", "converted", "final", "physical"])],
            forbidden_poe1_hallucinations: g(&["yes, physical damage scales", "both apply"]),
        },
        EvalCase {
            id: "multiturn_gem_sockets_followup".into(),
            category: EvalCategory::MultiTurn,
            prior_turns: vec![
                (
                    "My Fireball Skill Gem currently has 2 Support Gem sockets in Path of Exile 2.".into(),
                    "By default Skill Gems start with 2 Support Gem sockets and can be upgraded up to 5 Support Gem sockets using Jeweller's Orbs directly on the Skill Gem.".into(),
                ),
            ],
            question: "What specific Jeweller's Orb do I need next to upgrade that Fireball gem from 2 sockets to 3 sockets, and do I apply it to my staff or the gem?".into(),
            expected_fact_groups: vec![g(&["lesser"]), g(&["gem", "fireball"])],
            forbidden_poe1_hallucinations: g(&["apply it to your staff", "socket your staff"]),
        },
        EvalCase {
            id: "multiturn_omen_whittling_followup".into(),
            category: EvalCategory::MultiTurn,
            prior_turns: vec![
                (
                    "I have a Rare amulet in Path of Exile 2 with five high-level modifiers and one low item-level (ilvl 12) modifier I want to remove without bricking the rest.".into(),
                    "You can activate an Omen of Whittling in your inventory before using a Chaos Orb so the Chaos Orb specifically removes the lowest-level modifier.".into(),
                ),
            ],
            question: "Which currency orb do I have to use on the amulet while that Omen is active in my inventory, and which modifier will it remove?".into(),
            expected_fact_groups: vec![g(&["chaos orb", "chaos"]), g(&["lowest", "12", "low"])],
            forbidden_poe1_hallucinations: g(&["orb of scouring"]),
        },
        EvalCase {
            id: "multiturn_spirit_budget_3turn".into(),
            category: EvalCategory::MultiTurn,
            prior_turns: vec![
                (
                    "I completed all campaign Spirit quests in Path of Exile 2, giving me 100 base Spirit.".into(),
                    "Great — 100 permanent Spirit from campaign quests is the baseline before gear like Sceptres or Body Armour modifiers.".into(),
                ),
                (
                    "I then equipped a Sceptre that grants an extra 120 Spirit, and I want to run a persistent buff costing 60 Spirit.".into(),
                    "With 100 base Spirit plus 120 from your Sceptre you have 220 total Spirit, and reserving 60 leaves 160 Spirit free.".into(),
                ),
            ],
            question: "How much total Spirit do I have with that Sceptre equipped, and how much Spirit remains unreserved after turning on that 60-Spirit buff?".into(),
            expected_fact_groups: vec![g(&["220"]), g(&["160"])],
            forbidden_poe1_hallucinations: g(&["mana"]),
        },
        EvalCase {
            id: "multiturn_trials_followup".into(),
            category: EvalCategory::MultiTurn,
            prior_turns: vec![
                (
                    "I unlocked my first two Ascendancy points in Act 2 by beating the Trial of the Sekhemas.".into(),
                    "Nice! Trial of the Sekhemas uses the Honour system and Relics to grant your first Ascendancy points.".into(),
                ),
            ],
            question: "For my next Ascendancy points in Act 3, what is the name of the other Ascendancy trial I can run instead of Sekhemas?".into(),
            expected_fact_groups: vec![g(&["trial of chaos", "chaos", "ultimatum"])],
            forbidden_poe1_hallucinations: g(&["cruel labyrinth", "merciless labyrinth", "eternal labyrinth"]),
        },
        EvalCase {
            id: "multiturn_passive_path_followup".into(),
            category: EvalCategory::MultiTurn,
            prior_turns: vec![
                (
                    "I'm starting at the Chaos Inoculation keystone on the Path of Exile 2 passive skill tree.".into(),
                    "Chaos Inoculation sits in the upper-right Intelligence region of the passive skill tree.".into(),
                ),
            ],
            question: "From that keystone I just mentioned, how many passive points is the shortest path to Eldritch Battery?".into(),
            expected_fact_groups: vec![g(&["8"])],
            forbidden_poe1_hallucinations: g(&[]),
        },
    ]
}

/// Builds the full ~165-case Path of Exile 2 evaluation suite (`--suite full`):
/// - 13 core smoke-test cases (`benchmark_suite`)
/// - 37 hand-crafted extended cases (`curated_extended_suite`, incl. 8 multi-turn conversations)
/// - ~115 strictly held-out deterministic DB & Tool cases (uniques, gems, passives, crafting,
///   BFS passive paths, and exact PoE2 calculators — ZERO overlap with `sft_gen` or `grpo`!).
pub fn full_benchmark_suite(kb: &KnowledgeBase) -> Result<Vec<EvalCase>> {
    let mut cases = benchmark_suite();
    cases.extend(curated_extended_suite());

    let mut seen_ids: HashSet<String> = cases.iter().map(|c| c.id.clone()).collect();
    let wiki_pages = kb.list_wiki_pages()?;

    // 1. 25 Strictly Held-Out Unique Item ExactLookups
    let mut unique_cnt = 0usize;
    for (cat, title, content) in &wiki_pages {
        if unique_cnt >= 25 {
            break;
        }
        let is_unique = cat == "Cargo:UniqueItems" || cat == "poe2db:Uniques";
        if !is_unique || !is_eval_holdout_wiki(title) {
            continue;
        }
        let clean_name = title.strip_prefix("Unique: ").unwrap_or(title.as_str()).trim();
        if clean_name.len() < 4 || !is_clean_ascii_english(content) {
            continue;
        }
        let kws = extract_distinctive_keywords(content, clean_name, 2);
        if kws.len() < 2 {
            continue;
        }
        let id = format!("holdout_unique_{}", slugify(clean_name));
        if !seen_ids.insert(id.clone()) {
            continue;
        }
        cases.push(single_case(
            &id,
            EvalCategory::ExactLookup,
            &format!("What are the key properties or modifiers of the unique item '{clean_name}' in Path of Exile 2?"),
            kws.into_iter().map(|k| vec![k]).collect(),
            vec![],
        ));
        unique_cnt += 1;
    }

    // 2. 25 Strictly Held-Out Skill & Support Gem ExactLookups
    let mut gem_cnt = 0usize;
    for (cat, title, content) in &wiki_pages {
        if gem_cnt >= 25 {
            break;
        }
        let is_gem = cat == "Cargo:Gems"
            || cat.contains("Skill_Gems")
            || cat.contains("Support_Gems")
            || cat.contains("Spirit_Gems");
        if !is_gem || !is_eval_holdout_wiki(title) {
            continue;
        }
        let clean_name = title.strip_prefix("Gem: ").unwrap_or(title.as_str()).trim();
        if clean_name.len() < 4 || clean_name.eq_ignore_ascii_case("Fireball") || !is_clean_ascii_english(content) {
            continue;
        }
        let kws = extract_distinctive_keywords(content, clean_name, 2);
        if kws.len() < 2 {
            continue;
        }
        let id = format!("holdout_gem_{}", slugify(clean_name));
        if !seen_ids.insert(id.clone()) {
            continue;
        }
        cases.push(single_case(
            &id,
            EvalCategory::ExactLookup,
            &format!("Explain what the Path of Exile 2 gem '{clean_name}' does."),
            kws.into_iter().map(|k| vec![k]).collect(),
            vec![],
        ));
        gem_cnt += 1;
    }

    // 3. 15 Strictly Held-Out Crafting / Omen / Rune / Essence / Soul Core Lookups
    let mut craft_cnt = 0usize;
    for (cat, title, content) in &wiki_pages {
        if craft_cnt >= 15 {
            break;
        }
        let is_craft = cat == "Crafting"
            || cat.contains("Omen")
            || cat.contains("Essence")
            || cat.contains("Rune")
            || cat.contains("Soul_Core")
            || cat.contains("Liquid_Emotion")
            || cat.contains("Currency");
        if !is_craft || cat == "poe2db:Modifiers" || !is_eval_holdout_wiki(title) {
            continue;
        }
        let clean_name = title.trim();
        if clean_name.len() < 4 || !is_clean_ascii_english(content) {
            continue;
        }
        let kws = extract_distinctive_keywords(content, clean_name, 2);
        if kws.len() < 2 {
            continue;
        }
        let id = format!("holdout_craft_{}", slugify(clean_name));
        if !seen_ids.insert(id.clone()) {
            continue;
        }
        cases.push(single_case(
            &id,
            EvalCategory::Crafting,
            &format!("What does '{clean_name}' do in Path of Exile 2?"),
            kws.into_iter().map(|k| vec![k]).collect(),
            vec![],
        ));
        craft_cnt += 1;
    }

    // 4. 20 Strictly Held-Out Passive Keystones / Notables / Ascendancy Nodes
    let passives = kb.list_key_passives()?;
    let mut passive_cnt = 0usize;
    let mut path_candidates: Vec<String> = Vec::new();
    for p in &passives {
        if (p.is_keystone || (p.is_notable && p.ascendancy.is_none())) && path_candidates.len() < 120 {
            path_candidates.push(p.name.clone());
        }
        if passive_cnt >= 20 {
            continue;
        }
        if p.name.trim().len() < 4
            || p.name.eq_ignore_ascii_case("Chaos Inoculation")
            || p.stats.is_empty()
            || !is_eval_holdout_passive(&p.name)
        {
            continue;
        }
        let stats_joined = p.stats.join("; ");
        let kws = extract_distinctive_keywords(&stats_joined, &p.name, 2);
        if kws.is_empty() {
            continue;
        }
        let id = format!("holdout_passive_{}", slugify(&p.name));
        if !seen_ids.insert(id.clone()) {
            continue;
        }
        let kind = if p.is_keystone {
            "keystone passive"
        } else if p.ascendancy.is_some() {
            "Ascendancy passive"
        } else {
            "notable passive"
        };
        cases.push(single_case(
            &id,
            EvalCategory::ExactLookup,
            &format!("What stats does the {kind} '{}' grant in Path of Exile 2?", p.name),
            kws.into_iter().map(|k| vec![k]).collect(),
            vec![],
        ));
        passive_cnt += 1;
    }

    // 5. 15 Strictly Held-Out Deterministic BFS `passive_path` Tool Exams
    let mut path_cnt = 0usize;
    if path_candidates.len() >= 2 {
        'outer: for i in 0..path_candidates.len() {
            for j in (i + 1)..path_candidates.len() {
                if path_cnt >= 15 {
                    break 'outer;
                }
                let a = &path_candidates[i];
                let b = &path_candidates[j];
                if !is_eval_holdout_passive_path(a, b) {
                    continue;
                }
                if (a.eq_ignore_ascii_case("Chaos Inoculation")
                    && b.eq_ignore_ascii_case("Eldritch Battery"))
                    || (b.eq_ignore_ascii_case("Chaos Inoculation")
                        && a.eq_ignore_ascii_case("Eldritch Battery"))
                {
                    continue;
                }
                let Ok(path) = kb.passive_shortest_path(a, b) else {
                    continue;
                };
                if path.hops < 3 || path.hops > 35 {
                    continue;
                }
                let id = format!("holdout_path_{}_{}", slugify(a), slugify(b));
                if !seen_ids.insert(id.clone()) {
                    continue;
                }
                cases.push(single_case(
                    &id,
                    EvalCategory::ToolCalling,
                    &format!(
                        "How many passive points is the shortest path from {} to {} on the Path of Exile 2 passive skill tree?",
                        path.from.name, path.to.name
                    ),
                    vec![vec![path.hops.to_string()]],
                    vec![],
                ));
                path_cnt += 1;
            }
        }
    }

    // 6. 15 Strictly Held-Out Deterministic `poe2_calc` Math Exams (5 Armour + 5 Conversion + 5 Damage)
    let armour_tests = [
        (15_000.0, 1_500.0),
        (25_000.0, 2_500.0),
        (5_000.0, 500.0),
        (18_000.0, 1_200.0),
        (30_000.0, 1_500.0),
    ];
    for (idx, &(arm, hit)) in armour_tests.iter().enumerate() {
        let res = calc_poe2_armour(arm, hit);
        let pct_int = format!("{:.0}%", res.physical_mitigation_pct);
        let pct_1 = format!("{:.1}%", res.physical_mitigation_pct);
        let taken_int = format!("{:.0}", res.damage_taken);
        cases.push(single_case(
            &format!("holdout_calc_armour_{}", idx + 1),
            EvalCategory::ToolCalling,
            &format!(
                "What is the physical damage mitigation for {:.0} Armour against a {:.0} Physical hit in Path of Exile 2?",
                arm, hit
            ),
            vec![vec![pct_int, pct_1, taken_int]],
            g(&["5 * hit", "5x damage"]),
        ));
    }

    let conv_tests = [
        (300.0, 100.0, 120.0, 80.0),
        (450.0, 60.0, 100.0, 150.0),
        (150.0, 80.0, 200.0, 50.0),
        (600.0, 50.0, 100.0, 100.0),
        (350.0, 100.0, 250.0, 40.0),
    ];
    for (idx, &(base, conv, src_inc, tgt_inc)) in conv_tests.iter().enumerate() {
        let res = calc_poe2_conversion(base, conv, src_inc, tgt_inc, 0.0);
        let tot_int = format!("{:.0}", res.total_final);
        let tot_1 = format!("{:.1}", res.total_final);
        cases.push(single_case(
            &format!("holdout_calc_conversion_{}", idx + 1),
            EvalCategory::ToolCalling,
            &format!(
                "In Path of Exile 2, if a {:.0} Physical hit converts {:.0}% to Fire damage and you have {:.0}% increased Physical damage and {:.0}% increased Fire damage, what is the final total damage?",
                base, conv, src_inc, tgt_inc
            ),
            vec![vec![tot_int, tot_1]],
            g(&["scales with both physical and fire", "both physical and fire modifiers apply"]),
        ));
    }

    let dmg_tests = [
        (120.0, 80.0, 40.0, 25.0, 50.0),
        (350.0, 100.0, 50.0, 35.0, 20.0),
        (220.0, 60.0, 90.0, 40.0, 100.0),
        (480.0, 150.0, 50.0, 20.0, 0.0),
        (180.0, 120.0, 80.0, 50.0, 25.0),
    ];
    for (idx, &(base, inc1, inc2, more1, cc)) in dmg_tests.iter().enumerate() {
        let res = calc_damage_scaling(base, &[inc1, inc2], &[more1], cc, 100.0);
        let avg_int = format!("{:.0}", res.average_hit);
        let avg_1 = format!("{:.1}", res.average_hit);
        cases.push(single_case(
            &format!("holdout_calc_damage_{}", idx + 1),
            EvalCategory::ToolCalling,
            &format!(
                "Calculate the average hit in Path of Exile 2 for {:.0} base damage with {:.0}% and {:.0}% increased damage, {:.0}% more damage, and {:.0}% critical hit chance (base +100% crit damage bonus).",
                base, inc1, inc2, more1, cc
            ),
            vec![vec![avg_int, avg_1]],
            vec![],
        ));
    }

    Ok(cases)
}

fn is_clean_ascii_english(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.len() < 40 {
        return false;
    }
    let sample: String = trimmed.chars().take(400).collect();
    let non_ascii = sample.chars().filter(|c| !c.is_ascii()).count();
    non_ascii * 15 <= sample.len()
}

fn slugify(s: &str) -> String {
    let mut out = String::new();
    let mut last_us = false;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_us = false;
        } else if !last_us && !out.is_empty() {
            out.push('_');
            last_us = true;
        }
        if out.len() >= 28 {
            break;
        }
    }
    out.trim_end_matches('_').to_string()
}

fn extract_distinctive_keywords(text: &str, title: &str, max_count: usize) -> Vec<String> {
    const STOP: &[&str] = &[
        "about", "after", "again", "against", "always", "among", "another", "around", "because",
        "before", "being", "below", "between", "cannot", "character", "could", "current", "currently",
        "description", "different", "during", "effect", "effects", "enemy", "enemies", "every",
        "exile", "first", "found", "grants", "having", "however", "includes", "including", "instead",
        "items", "level", "local", "makes", "mechanics", "modifier", "modifiers", "normal", "other",
        "passive", "player", "players", "poe2db", "properties", "requires", "skill", "skills",
        "source", "stats", "target", "targets", "their", "there", "these", "thing", "those",
        "through", "title", "types", "under", "unique", "using", "value", "values", "version",
        "where", "which", "while", "within", "without", "would", "added", "increased", "reduced",
        "damage", "chance", "duration", "radius", "maximum", "minimum", "stack", "stacks",
    ];
    let title_lower = title.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    // First look in the first ~600 chars of clean prose for distinctive game terms
    let snippet: String = text.chars().take(650).collect();
    for raw in snippet.split(|c: char| !c.is_ascii_alphabetic() && c != '\'') {
        let w = raw.trim_matches('\'').to_ascii_lowercase();
        if w.len() < 5 || w.len() > 22 {
            continue;
        }
        if STOP.contains(&w.as_str()) || title_lower.contains(&w) {
            continue;
        }
        if seen.insert(w.clone()) {
            out.push(w);
            if out.len() >= max_count {
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_and_curated_suites_are_well_formed() {
        let core = benchmark_suite();
        assert_eq!(core.len(), 13);

        let ext = curated_extended_suite();
        assert_eq!(ext.len(), 37);

        let mut ids = HashSet::new();
        let mut multi_cnt = 0usize;
        for c in core.into_iter().chain(ext.into_iter()) {
            assert!(ids.insert(c.id.clone()), "Duplicate eval case id: {}", c.id);
            assert!(!c.question.trim().is_empty());
            assert!(!c.expected_fact_groups.is_empty(), "Empty fact groups for {}", c.id);
            if c.category == EvalCategory::MultiTurn {
                assert!(!c.prior_turns.is_empty(), "MultiTurn case {} missing prior_turns", c.id);
                multi_cnt += 1;
            }
        }
        assert_eq!(multi_cnt, 8);
        assert_eq!(ids.len(), 50);
    }
}
