//! Agentic Tool Router + Hybrid RAG Grounding built on our native `poe2-engine` & `poe2-kb`.

use anyhow::Result;
use poe2_engine::model::GgufModel;
use poe2_engine::sampler::SamplerConfig;
use poe2_kb::KnowledgeBase;
use poe2_kb::hybrid::{HybridHit, TantivyBm25, hybrid_search_rrf};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::calc::dispatch_calc_tool;

const QUERY_EMBED_INSTRUCT: &str =
    "Instruct: Given a Path of Exile 2 question, retrieve relevant Path of Exile 2 mechanics, skills, items, passives, and lore.\nQuery: ";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolTrace {
    pub tool_name: String,
    pub arguments: Value,
    pub result_preview: String,
}

#[derive(Debug, Clone)]
pub struct AgentAnswer {
    pub answer: String,
    pub retrieved_hits: Vec<HybridHit>,
    pub tool_traces: Vec<ToolTrace>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub decode_tok_per_sec: f64,
    pub system_prompt: String,
    pub trajectory_turns: Vec<(String, String)>,
}

pub struct AgentOptions {
    pub enable_tools: bool,
    pub no_think: bool,
    pub rag_hits: usize,
    /// Optional explicit upper bound on RAG excerpt tokens (in addition to `model.max_seq_len` budget).
    pub rag_max_tokens: Option<usize>,
    /// Optional pre-retrieved RAG hits (avoids re-running Hybrid Search across G GRPO rollouts).
    pub precomputed_hits: Option<Vec<HybridHit>>,
    pub max_tokens: usize,
    pub max_tool_hops: usize,
    pub sampler: SamplerConfig,
}

impl Default for AgentOptions {
    fn default() -> Self {
        Self {
            enable_tools: true,
            no_think: true,
            rag_hits: 5,
            rag_max_tokens: None,
            precomputed_hits: None,
            max_tokens: 320,
            max_tool_hops: 2,
            sampler: SamplerConfig {
                temperature: 0.1,
                top_k: 40,
                top_p: 0.9,
                repeat_penalty: 1.03,
                seed: 42,
            },
        }
    }
}

/// Computes a query embedding using `Qwen3-Embedding` instruction formatting.
pub fn embed_query(embedder: &mut GgufModel, query: &str) -> Result<Vec<f32>> {
    let formatted = format!("{QUERY_EMBED_INSTRUCT}{query}");
    embedder.embed_text(&formatted)
}

/// Runs Hybrid Search (Tantivy BM25 + GPU dense vectors via RRF), with automatic fallback
/// to SQLite FTS5 if `kb_chunks` has not yet been built.
pub fn retrieve_context(
    kb: &KnowledgeBase,
    bm25: Option<&TantivyBm25>,
    mut embedder: Option<&mut GgufModel>,
    query: &str,
    limit: usize,
) -> Result<Vec<HybridHit>> {
    let q_emb = match embedder.as_deref_mut() {
        Some(emb_model) => Some(embed_query(emb_model, query)?),
        None => None,
    };

    let hits = hybrid_search_rrf(kb, bm25, query, q_emb.as_deref(), limit)?;
    if !hits.is_empty() {
        return Ok(hits);
    }

    // Fallback to SQLite FTS5 if Tantivy/chunks aren't populated yet
    let fallback = kb.search(query, limit)?;
    Ok(fallback
        .into_iter()
        .enumerate()
        .map(|(i, h)| HybridHit {
            chunk_id: -(i as i64 + 1),
            source: h.source,
            category: h.category,
            title: h.title,
            content: h.full_text.chars().take(900).collect(),
            rrf_score: 1.0 / (60.0 + (i + 1) as f32),
            bm25_rank: Some(i + 1),
            vec_rank: None,
            cosine_sim: None,
        })
        .collect())
}

/// Executes a single structured PoE2 tool requested by the model.
pub fn execute_tool(
    kb: &KnowledgeBase,
    bm25: Option<&TantivyBm25>,
    embedder: Option<&mut GgufModel>,
    name: &str,
    args: &Value,
) -> Result<String> {
    match name {
        "hybrid_search" => {
            let q = args.get("query").and_then(Value::as_str).unwrap_or("");
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(4) as usize;
            let hits = retrieve_context(kb, bm25, embedder, q, limit)?;
            let mut out = String::new();
            for (i, h) in hits.iter().enumerate() {
                out.push_str(&format!(
                    "[{}] ({} | {}) {}: {}\n",
                    i + 1,
                    h.source,
                    h.category,
                    h.title,
                    h.content
                ));
            }
            if out.is_empty() {
                out = "No matching entries found.".into();
            }
            Ok(out)
        }
        "lookup_game_row" => {
            let table = args.get("table").and_then(Value::as_str);
            let q = args.get("name").and_then(Value::as_str).unwrap_or("");
            let rows = kb.lookup_dat_rows(table, q, 5)?;
            if rows.is_empty() {
                return Ok(format!("No .datc64 rows found for `{q}`."));
            }
            let mut out = String::new();
            for r in rows {
                out.push_str(&format!(
                    "- [{}] {}: {}\n",
                    r.table_name,
                    r.display_name.as_deref().or(r.key_id.as_deref()).unwrap_or("#"),
                    r.summary_text
                ));
            }
            Ok(out)
        }
        "search_passives" => {
            let q = args.get("query").and_then(Value::as_str).unwrap_or("");
            let nodes = kb.search_passives(q, 6)?;
            if nodes.is_empty() {
                return Ok(format!("No passive tree nodes found matching `{q}`."));
            }
            let mut out = String::new();
            for n in nodes {
                let tag = if n.is_keystone {
                    "Keystone"
                } else if n.is_notable {
                    "Notable"
                } else {
                    "Small"
                };
                let asc = n.ascendancy.as_deref().map(|a| format!(" ({a})")).unwrap_or_default();
                out.push_str(&format!(
                    "- {} [{}{}, id={}]: {}\n",
                    n.name,
                    tag,
                    asc,
                    n.node_id,
                    n.stats.join("; ")
                ));
            }
            Ok(out)
        }
        "passive_path" => {
            let from = args.get("from").and_then(Value::as_str).unwrap_or("");
            let to = args.get("to").and_then(Value::as_str).unwrap_or("");
            match kb.passive_shortest_path(from, to) {
                Ok(path) => {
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
                    Ok(format!(
                        "Shortest path from `{}` to `{}`: {} passive points (hops).\nRoute: {}",
                        path.from.name,
                        path.to.name,
                        path.hops,
                        names.join(" -> ")
                    ))
                }
                Err(e) => Ok(format!("Path lookup error: {e}")),
            }
        }
        "poe2_calc" => match dispatch_calc_tool(args) {
            Ok(val) => Ok(serde_json::to_string_pretty(&val)?),
            Err(e) => Ok(format!("Calculator error: {e}")),
        },
        other => Ok(format!("Unknown tool `{other}`.")),
    }
}

/// Runs the full PoE2 Hybrid-RAG + optional Tool-Calling pipeline on our native `GgufModel`.
pub fn run_poe2_agent<F>(
    model: &mut GgufModel,
    kb: &KnowledgeBase,
    bm25: Option<&TantivyBm25>,
    embedder: Option<&mut GgufModel>,
    question: &str,
    opts: &AgentOptions,
    on_stream: F,
) -> Result<AgentAnswer>
where
    F: FnMut(&str),
{
    run_poe2_agent_with_history(model, kb, bm25, embedder, &[], question, opts, on_stream)
}

/// Multi-turn variant for interactive chat REPLs: includes prior `(user, assistant)` turns
/// alongside fresh Hybrid-RAG excerpts for the latest question.
#[allow(clippy::too_many_arguments)]
pub fn run_poe2_agent_with_history<F>(
    model: &mut GgufModel,
    kb: &KnowledgeBase,
    bm25: Option<&TantivyBm25>,
    mut embedder: Option<&mut GgufModel>,
    history: &[(String, String)],
    question: &str,
    opts: &AgentOptions,
    mut on_stream: F,
) -> Result<AgentAnswer>
where
    F: FnMut(&str),
{
    let retrieved_hits = if let Some(ref pre) = opts.precomputed_hits {
        pre.clone()
    } else if opts.rag_hits > 0 {
        retrieve_context(
            kb,
            bm25,
            embedder.as_deref_mut(),
            question,
            opts.rag_hits,
        )?
    } else {
        Vec::new()
    };

    let system_prompt = if opts.enable_tools {
        "You are an accurate Path of Exile 2 expert assistant. Never confuse Path of Exile 1 mechanics with Path of Exile 2 (e.g. PoE2 uses Spirit for persistent buffs/minions, support gems socket into skill gems, damage conversion does not double-dip source modifiers, armour uses armour/(armour + 10*hit)).\n\
         You have tools when retrieved excerpts lack an exact calculation, passive tree path, or game row:\n\
         - hybrid_search: {\"query\": \"...\"}\n\
         - lookup_game_row: {\"table\": \"ActiveSkills|SkillGems|BaseItemTypes|Mods|Quest|WorldAreas\", \"name\": \"...\"}\n\
         - search_passives: {\"query\": \"...\"}\n\
         - passive_path: {\"from\": \"Node A\", \"to\": \"Node B\"}\n\
         - poe2_calc: {\"mode\": \"damage|conversion|armour\", \"armour\": 10000, \"hit_damage\": 1000}\n\
         To call a tool, output ONLY: <tool_call>{\"name\": \"tool_name\", \"arguments\": {...}}</tool_call>\n\
         Example: <tool_call>{\"name\": \"poe2_calc\", \"arguments\": {\"mode\": \"armour\", \"armour\": 5000, \"hit_damage\": 500}}</tool_call>\n\
         If the retrieved excerpts already answer the question completely, answer directly without calling a tool."
    } else {
        "You are a concise, accurate Path of Exile 2 expert assistant. Use the retrieved Path of Exile 2 excerpts carefully and never confuse Path of Exile 1 mechanics with Path of Exile 2."
    };

    // Reserve generation tokens + multi-hop tool overhead so prompt + reply stay strictly inside
    // `model.max_seq_len` (preventing RoPE out-of-distribution overflow on smaller context models).
    let gen_reserve = opts.max_tokens.min(model.max_seq_len / 2).max(32);
    let tool_reserve = if opts.enable_tools {
        if model.max_seq_len <= 1024 { 96 } else { 192 }
    } else {
        12
    };
    let prompt_budget = model
        .max_seq_len
        .saturating_sub(gen_reserve + tool_reserve)
        .max(64);

    // Include recent conversation history as true multi-turn chat messages when it fits cleanly.
    // Supports up to 16 prior turns (automatically trimmed below to stay strictly inside `prompt_budget`).
    let mut turns: Vec<(String, String)> = Vec::new();
    let hist_start = history.len().saturating_sub(16);
    for (u, a) in &history[hist_start..] {
        let a_short: String = a.chars().take(1200).collect();
        turns.push(("user".into(), u.clone()));
        turns.push(("assistant".into(), a_short));
    }

    let question_only = format!("Question:\n{question}");
    let count_prompt_tokens = |model: &GgufModel, cur_turns: &[(String, String)]| -> usize {
        let refs: Vec<(&str, &str)> = cur_turns
            .iter()
            .map(|(r, c)| (r.as_str(), c.as_str()))
            .collect();
        let rendered = model
            .tokenizer
            .format_chat_messages_ex(model.arch, system_prompt, &refs, opts.no_think);
        model
            .tokenizer
            .encode(&rendered, model.tokenizer.add_bos_token)
            .len()
    };

    // Trim oldest history pairs first if baseline exceeds prompt budget
    loop {
        let mut probe = turns.clone();
        probe.push(("user".into(), question_only.clone()));
        if count_prompt_tokens(model, &probe) <= prompt_budget || turns.len() < 2 {
            break;
        }
        turns.drain(0..2);
    }

    let mut base_probe = turns.clone();
    base_probe.push(("user".into(), question_only.clone()));
    let base_tokens = count_prompt_tokens(model, &base_probe);

    let mut remaining_rag_tokens = prompt_budget.saturating_sub(base_tokens);
    if let Some(cap) = opts.rag_max_tokens {
        remaining_rag_tokens = remaining_rag_tokens.min(cap);
    }

    // Pack top-ranked RAG excerpts cleanly within `remaining_rag_tokens`.
    let mut context_block = String::new();
    if !retrieved_hits.is_empty() && remaining_rag_tokens >= 32 {
        let header = "Retrieved Path of Exile 2 ground-truth excerpts:\n";
        let header_toks = model.tokenizer.encode(header, false).len();
        if remaining_rag_tokens > header_toks + 24 {
            context_block.push_str(header);
            remaining_rag_tokens -= header_toks;

            for (i, h) in retrieved_hits.iter().enumerate() {
                let prefix = format!(
                    "[{}] ({} | {}) {}:\n",
                    i + 1,
                    h.source,
                    h.category,
                    h.title
                );
                let excerpt_full: String = h.content.chars().take(850).collect();
                let candidate = format!("{prefix}{excerpt_full}\n\n");
                let tok_len = model.tokenizer.encode(&candidate, false).len();

                if tok_len <= remaining_rag_tokens {
                    context_block.push_str(&candidate);
                    remaining_rag_tokens -= tok_len;
                } else if remaining_rag_tokens >= 36 {
                    let fitted = fit_excerpt_to_token_budget(
                        &model.tokenizer,
                        &prefix,
                        &excerpt_full,
                        remaining_rag_tokens,
                    );
                    if !fitted.is_empty() {
                        context_block.push_str(&fitted);
                    }
                    break;
                } else {
                    break;
                }
            }
        }
    }

    let initial_user_turn = if context_block.is_empty() {
        question.to_string()
    } else {
        format!("{context_block}Question:\n{question}")
    };
    let initial_user_idx = turns.len();
    turns.push(("user".into(), initial_user_turn));

    let mut tool_traces = Vec::new();
    let mut total_prompt_tok = 0usize;
    let mut total_gen_tok = 0usize;

    let max_hops = if opts.enable_tools { opts.max_tool_hops } else { 0 };

    for hop in 0..=max_hops {
        let turn_refs: Vec<(&str, &str)> = turns
            .iter()
            .map(|(r, c)| (r.as_str(), c.as_str()))
            .collect();
        let prompt = model
            .tokenizer
            .format_chat_messages_ex(model.arch, system_prompt, &turn_refs, opts.no_think);

        let cur_prompt_toks = model
            .tokenizer
            .encode(&prompt, model.tokenizer.add_bos_token)
            .len();
        let avail_gen = model
            .max_seq_len
            .saturating_sub(cur_prompt_toks + 1)
            .min(opts.max_tokens);
        if avail_gen == 0 {
            break;
        }

        // Buffer output when tool calls might occur; stream directly on final hop or when tools disabled
        let can_call_tool = hop < max_hops;
        let stats = if can_call_tool {
            model.generate_streaming(&prompt, avail_gen, opts.sampler.clone(), |_| {})?
        } else {
            model.generate_streaming(&prompt, avail_gen, opts.sampler.clone(), |piece| {
                on_stream(piece);
            })?
        };

        total_prompt_tok += stats.prompt_tokens;
        total_gen_tok += stats.generated_tokens;
        let last_decode_tps = stats.decode_tok_per_sec();

        let cleaned_answer = strip_think_block(&stats.text);
        if can_call_tool
            && let Some((tool_name, args)) = parse_tool_call(&cleaned_answer)
        {
            let result = execute_tool(kb, bm25, embedder.as_deref_mut(), &tool_name, &args)?;
            let preview: String = result.chars().take(240).collect();
            tool_traces.push(ToolTrace {
                tool_name: tool_name.clone(),
                arguments: args.clone(),
                result_preview: preview,
            });

            // Re-emit canonical `<tool_call>{...}</tool_call>` as the assistant turn so models
            // whose tokenizer marks `<tool_call>` as a special token see the exact SFT trajectory.
            let canonical_call = format!(
                "<tool_call>{}</tool_call>",
                serde_json::json!({
                    "name": tool_name,
                    "arguments": args
                })
            );
            turns.push(("assistant".into(), canonical_call));

            let tool_msg_prefix = format!("Tool result from `{tool_name}`:\n");
            let tool_msg_suffix = "\n\nNow provide the final concise Path of Exile 2 answer:";
            let tool_msg = format!("{tool_msg_prefix}{result}{tool_msg_suffix}");
            turns.push(("user".into(), tool_msg));

            // Keep hop-2 prompt safely within `model.max_seq_len` (leaving headroom for final answer).
            let hop_budget = model
                .max_seq_len
                .saturating_sub(opts.max_tokens.min(model.max_seq_len / 3).max(48));
            if count_prompt_tokens(model, &turns) > hop_budget {
                // First drop initial RAG excerpts (we now have the exact tool result!)
                turns[initial_user_idx].1 = question.to_string();
            }
            if count_prompt_tokens(model, &turns) > hop_budget {
                // If the tool output itself is huge, trim the tool result cleanly to budget
                let empty_tool_msg = format!("{tool_msg_prefix}{tool_msg_suffix}");
                if let Some(last) = turns.last_mut() {
                    last.1 = empty_tool_msg;
                }
                let overhead = count_prompt_tokens(model, &turns);
                let avail_for_res = hop_budget.saturating_sub(overhead);
                let trimmed_res = fit_plain_text_to_token_budget(
                    &model.tokenizer,
                    &result,
                    avail_for_res,
                );
                if let Some(last) = turns.last_mut() {
                    last.1 = format!("{tool_msg_prefix}{trimmed_res}{tool_msg_suffix}");
                }
            }
            continue;
        }

        if can_call_tool {
            on_stream(&stats.text);
        }

        turns.push(("assistant".into(), cleaned_answer.clone()));
        return Ok(AgentAnswer {
            answer: cleaned_answer,
            retrieved_hits,
            tool_traces,
            prompt_tokens: total_prompt_tok,
            generated_tokens: total_gen_tok,
            decode_tok_per_sec: last_decode_tps,
            system_prompt: system_prompt.to_string(),
            trajectory_turns: turns,
        });
    }

    Ok(AgentAnswer {
        answer: String::new(),
        retrieved_hits,
        tool_traces,
        prompt_tokens: total_prompt_tok,
        generated_tokens: total_gen_tok,
        decode_tok_per_sec: 0.0,
        system_prompt: system_prompt.to_string(),
        trajectory_turns: turns,
    })
}

/// Trims a RAG excerpt at a clean character/word boundary so `prefix + excerpt + "\n\n"`
/// stays within `max_tokens`.
fn fit_excerpt_to_token_budget(
    tok: &poe2_engine::tokenizer::Tokenizer,
    prefix: &str,
    excerpt: &str,
    max_tokens: usize,
) -> String {
    let prefix_toks = tok.encode(prefix, false).len() + 2;
    if max_tokens <= prefix_toks + 12 {
        return String::new();
    }
    let body_budget = max_tokens - prefix_toks;
    let body = fit_plain_text_to_token_budget(tok, excerpt, body_budget);
    if body.is_empty() {
        String::new()
    } else {
        format!("{prefix}{body}\n\n")
    }
}

fn fit_plain_text_to_token_budget(
    tok: &poe2_engine::tokenizer::Tokenizer,
    text: &str,
    max_tokens: usize,
) -> String {
    if max_tokens == 0 || text.is_empty() {
        return String::new();
    }
    let chars: Vec<char> = text.chars().collect();
    let total_toks = tok.encode(text, false).len();
    if total_toks <= max_tokens {
        return text.to_string();
    }

    // Binary search maximum char prefix whose encoded token count <= max_tokens
    let mut lo = 0usize;
    let mut hi = chars.len();
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let cand: String = chars[..mid].iter().collect();
        if tok.encode(&cand, false).len() <= max_tokens {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        return String::new();
    }
    let mut best: String = chars[..lo].iter().collect();
    // Trim cleanly to last whitespace if we cut mid-word
    if lo < chars.len()
        && let Some(pos) = best.rfind(|c: char| c.is_whitespace())
        && pos > best.len() / 2
    {
        best.truncate(pos);
    }
    best.trim_end().to_string()
}

pub fn strip_think_block(s: &str) -> String {
    if let Some(end) = s.find("</think>") {
        s[end + "</think>".len()..].trim().to_string()
    } else {
        s.trim().to_string()
    }
}

fn parse_tool_call(text: &str) -> Option<(String, Value)> {
    const KNOWN_TOOLS: &[&str] = &[
        "hybrid_search",
        "lookup_game_row",
        "search_passives",
        "passive_path",
        "poe2_calc",
    ];
    let trimmed = text.trim();
    let json_candidate = if let Some(pos) = trimmed.find("CALL_TOOL:") {
        trimmed[pos + "CALL_TOOL:".len()..].trim()
    } else if let Some(s) = trimmed.find("<tool_call>") {
        let start = s + "<tool_call>".len();
        let end = trimmed[start..]
            .find("</tool_call>")
            .map(|off| start + off)
            .unwrap_or(trimmed.len());
        trimmed[start..end].trim()
    } else if let Some(brace) = trimmed.find('{')
        && trimmed[brace..].contains("\"name\"")
        && KNOWN_TOOLS
            .iter()
            .any(|t| trimmed[brace..].contains(&format!("\"{t}\"")))
    {
        &trimmed[brace..]
    } else {
        return None;
    };

    // Extract balanced outer JSON object
    let brace_start = json_candidate.find('{')?;
    let mut depth = 0i32;
    let mut brace_end = None;
    let mut in_str = false;
    let mut escaped = false;
    for (idx, ch) in json_candidate[brace_start..].char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_str {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_str = !in_str;
            continue;
        }
        if !in_str {
            if ch == '{' {
                depth += 1;
            } else if ch == '}' {
                depth -= 1;
                if depth == 0 {
                    brace_end = Some(brace_start + idx + 1);
                    break;
                }
            }
        }
    }
    let slice = &json_candidate[brace_start..brace_end?];
    let sanitized = strip_json_numeric_commas(slice);
    // Handle standard JSON `{"name": "...", "arguments": {...}}` AND minor omissions / numeric commas
    let parsed: Value = serde_json::from_str(&sanitized)
        .or_else(|_| {
            let patched = sanitized.replacen(", {", ", \"arguments\": {", 1);
            serde_json::from_str(&patched)
        })
        .ok()?;
    let name = parsed.get("name")?.as_str()?.to_string();
    let arguments = parsed
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
    Some((name, arguments))
}

/// Strips accidental thousands commas inside JSON numeric literals (e.g. `10,000.0` -> `10000.0`)
/// while leaving strings and JSON arrays (`[100, 50]`) untouched.
fn strip_json_numeric_commas(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut in_str = false;
    let mut escaped = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            out.push(b as char);
            escaped = false;
            i += 1;
            continue;
        }
        if b == b'\\' && in_str {
            out.push(b as char);
            escaped = true;
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = !in_str;
            out.push('"');
            i += 1;
            continue;
        }
        if !in_str
            && b == b','
            && i > 0
            && bytes[i - 1].is_ascii_digit()
            && i + 3 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit()
        {
            // Skip thousands separator `,` inside numeric literal (e.g. `10,000`)
            i += 1;
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tool_call_handles_tagged_and_stripped_json() {
        let tagged = "<tool_call>{\"name\":\"passive_path\",\"arguments\":{\"from\":\"Chaos Inoculation\",\"to\":\"Eldritch Battery\"}}</tool_call>";
        let (name, args) = parse_tool_call(tagged).expect("tagged tool call");
        assert_eq!(name, "passive_path");
        assert_eq!(args["from"], "Chaos Inoculation");

        let stripped = "{\"arguments\":{\"armour\":10000,\"hit_damage\":1000,\"mode\":\"armour\"},\"name\":\"poe2_calc\"}";
        let (name2, args2) = parse_tool_call(stripped).expect("stripped tool call");
        assert_eq!(name2, "poe2_calc");
        assert_eq!(args2["armour"], 10000);

        let with_commas = "{\"arguments\":{\"armour\":10,000.0,\"hit_damage\":1,000,\"mode\":\"armour\"},\"name\":\"poe2_calc\"}";
        let (name3, args3) = parse_tool_call(with_commas).expect("numeric comma tool call");
        assert_eq!(name3, "poe2_calc");
        assert_eq!(args3["armour"], 10000.0);
        assert_eq!(args3["hit_damage"], 1000);

        assert!(parse_tool_call("Just plain prose with {\"name\":\"not_a_tool\"}").is_none());
    }
}
