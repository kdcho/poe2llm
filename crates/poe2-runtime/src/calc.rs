//! Exact Path of Exile 2 mechanical calculators (damage scaling, PoE2 non-double-dipping
//! conversion, PoE2 armour physical mitigation, and EHP).

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DamageResult {
    pub base_damage: f64,
    pub total_increased_pct: f64,
    pub total_more_multiplier: f64,
    pub non_crit_hit: f64,
    pub crit_hit: f64,
    pub average_hit: f64,
}

/// Computes exact PoE2 hit scaling:
/// `non_crit = base * (1 + sum(increased)/100) * prod(1 + more/100)`
/// `crit = non_crit * (1 + crit_damage_bonus_pct / 100)` (PoE2 base crit bonus is +100% -> 2.0x).
pub fn calc_damage_scaling(
    base_damage: f64,
    increased_pct: &[f64],
    more_pct: &[f64],
    crit_chance_pct: f64,
    crit_bonus_pct: f64,
) -> DamageResult {
    let total_inc: f64 = increased_pct.iter().sum();
    let more_mult: f64 = more_pct.iter().fold(1.0, |acc, &m| acc * (1.0 + m / 100.0));
    let non_crit = base_damage * (1.0 + total_inc / 100.0) * more_mult;
    let cc = (crit_chance_pct / 100.0).clamp(0.0, 1.0);
    let crit_mult = 1.0 + (crit_bonus_pct / 100.0);
    let crit_hit = non_crit * crit_mult;
    let average_hit = non_crit * (1.0 - cc) + crit_hit * cc;

    DamageResult {
        base_damage,
        total_increased_pct: total_inc,
        total_more_multiplier: more_mult,
        non_crit_hit: non_crit,
        crit_hit,
        average_hit,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversionResult {
    pub unconverted_final: f64,
    pub converted_final: f64,
    pub total_final: f64,
    pub poe2_rule_note: String,
}

/// Exact **Path of Exile 2** Damage Conversion calculation:
/// In PoE2, damage conversion occurs BEFORE percentage modifiers, and modifiers to the
/// original damage type do **NOT** scale the converted portion (unlike PoE1).
pub fn calc_poe2_conversion(
    base_damage: f64,
    convert_pct: f64,
    source_increased_pct: f64,
    target_increased_pct: f64,
    generic_increased_pct: f64,
) -> ConversionResult {
    let frac = (convert_pct / 100.0).clamp(0.0, 1.0);
    let converted_base = base_damage * frac;
    let unconverted_base = base_damage * (1.0 - frac);

    let unconverted_final =
        unconverted_base * (1.0 + (source_increased_pct + generic_increased_pct) / 100.0);
    // PoE2 rule: converted portion scales ONLY with target + generic modifiers, NOT source!
    let converted_final =
        converted_base * (1.0 + (target_increased_pct + generic_increased_pct) / 100.0);

    ConversionResult {
        unconverted_final,
        converted_final,
        total_final: unconverted_final + converted_final,
        poe2_rule_note: "PoE2 rule: converted damage only scales with final damage type & generic modifiers, NOT source type modifiers.".into(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmourResult {
    pub armour: f64,
    pub raw_physical_hit: f64,
    pub physical_mitigation_pct: f64,
    pub damage_taken: f64,
    pub formula: String,
}

/// Exact **Path of Exile 2** Armour physical damage reduction formula:
/// `DR = clamp(armour / (armour + 10 * hit_damage), 0.0, 0.90)`
/// (Note: PoE2 uses `10 * damage`, whereas PoE1 used `5 * damage`.)
pub fn calc_poe2_armour(armour: f64, hit_damage: f64) -> ArmourResult {
    let dr = if armour <= 0.0 || hit_damage <= 0.0 {
        0.0
    } else {
        (armour / (armour + 10.0 * hit_damage)).clamp(0.0, 0.90)
    };
    let taken = hit_damage * (1.0 - dr);
    ArmourResult {
        armour,
        raw_physical_hit: hit_damage,
        physical_mitigation_pct: dr * 100.0,
        damage_taken: taken,
        formula: "PoE2 Armour DR = armour / (armour + 10 * hit_damage), capped at 90%".into(),
    }
}

/// Dispatches a JSON tool call for `poe2_calc`.
pub fn dispatch_calc_tool(args: &Value) -> Result<Value> {
    let mode = args
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("damage");

    match mode {
        "damage" | "scaling" => {
            let base = args.get("base_damage").and_then(Value::as_f64).unwrap_or(100.0);
            let inc: Vec<f64> = args
                .get("increased_pct")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default();
            let more: Vec<f64> = args
                .get("more_pct")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default();
            let cc = args.get("crit_chance_pct").and_then(Value::as_f64).unwrap_or(0.0);
            let cb = args.get("crit_bonus_pct").and_then(Value::as_f64).unwrap_or(100.0);
            Ok(serde_json::to_value(calc_damage_scaling(base, &inc, &more, cc, cb))?)
        }
        "conversion" => {
            let base = args.get("base_damage").and_then(Value::as_f64).unwrap_or(100.0);
            let conv = args.get("convert_pct").and_then(Value::as_f64).unwrap_or(100.0);
            let src_inc = args.get("source_increased_pct").and_then(Value::as_f64).unwrap_or(0.0);
            let tgt_inc = args.get("target_increased_pct").and_then(Value::as_f64).unwrap_or(0.0);
            let gen_inc = args.get("generic_increased_pct").and_then(Value::as_f64).unwrap_or(0.0);
            Ok(serde_json::to_value(calc_poe2_conversion(
                base, conv, src_inc, tgt_inc, gen_inc,
            ))?)
        }
        "armour" | "armor" => {
            let armour = args.get("armour").and_then(Value::as_f64).unwrap_or(0.0);
            let hit = args.get("hit_damage").and_then(Value::as_f64).unwrap_or(1000.0);
            Ok(serde_json::to_value(calc_poe2_armour(armour, hit))?)
        }
        other => bail!("Unknown poe2_calc mode `{other}` (use `damage`, `conversion`, or `armour`)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poe2_armour_uses_10x_factor() {
        // 10,000 armour vs 1,000 hit -> 10000 / (10000 + 10000) = 50% mitigation
        let r = calc_poe2_armour(10_000.0, 1_000.0);
        assert!((r.physical_mitigation_pct - 50.0).abs() < 1e-6);
        assert!((r.damage_taken - 500.0).abs() < 1e-6);
    }

    #[test]
    fn poe2_conversion_does_not_double_dip_source() {
        // 100 base Phys, 100% converted to Fire, +100% increased Phys, +50% increased Fire -> 150 Fire (NOT 250!)
        let r = calc_poe2_conversion(100.0, 100.0, 100.0, 50.0, 0.0);
        assert!((r.total_final - 150.0).abs() < 1e-6);
    }

    #[test]
    fn damage_scaling_increased_vs_more() {
        // 100 base, +50% and +50% increased (2.0x), 30% more and 20% more (1.56x) => 312
        let r = calc_damage_scaling(100.0, &[50.0, 50.0], &[30.0, 20.0], 0.0, 100.0);
        assert!((r.non_crit_hit - 312.0).abs() < 1e-6);
    }
}
