//! Structured SQLite + FTS5 + Tantivy BM25 + GPU Dense Vector + Passive Tree Graph
//! knowledge store for Path of Exile 2.

pub mod hybrid;

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatRowRecord {
    pub patch_id: String,
    pub table_name: String,
    pub row_index: i64,
    pub key_id: Option<String>,
    pub display_name: Option<String>,
    pub summary_text: String,
    pub raw_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WikiPageRecord {
    pub patch_id: String,
    pub title: String,
    pub category: String,
    pub url: String,
    pub content: String,
    pub raw_json: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassiveNodeRecord {
    pub node_id: i64,
    pub patch_id: String,
    pub name: String,
    pub is_keystone: bool,
    pub is_notable: bool,
    pub is_jewel_socket: bool,
    pub ascendancy: Option<String>,
    pub stats: Vec<String>,
    pub raw_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassivePathResult {
    pub from: PassiveNodeRecord,
    pub to: PassiveNodeRecord,
    pub hops: usize,
    pub nodes: Vec<PassiveNodeRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbChunk {
    pub id: i64,
    pub patch_id: String,
    pub source: String,
    pub category: String,
    pub title: String,
    pub chunk_index: i64,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub source: String,
    pub category: String,
    pub title: String,
    pub snippet: String,
    pub full_text: String,
    pub patch_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbStats {
    pub patches: i64,
    pub dat_tables: i64,
    pub dat_rows: i64,
    pub wiki_pages: i64,
    pub passive_nodes: i64,
    pub passive_edges: i64,
    pub total_chunks: i64,
    pub embedded_chunks: i64,
}

pub struct KnowledgeBase {
    conn: Connection,
}

impl KnowledgeBase {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create KB directory {}", parent.display()))?;
        }

        let conn = Connection::open(path)
            .with_context(|| format!("Failed to open SQLite KB at {}", path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;

        let kb = Self { conn };
        kb.init_schema()?;
        Ok(kb)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let kb = Self { conn };
        kb.init_schema()?;
        Ok(kb)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS patches (
                patch_id    TEXT PRIMARY KEY,
                source_info TEXT NOT NULL,
                ingested_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS dat_rows (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                patch_id     TEXT NOT NULL,
                table_name   TEXT NOT NULL,
                row_index    INTEGER NOT NULL,
                key_id       TEXT,
                display_name TEXT,
                summary_text TEXT NOT NULL,
                raw_json     TEXT NOT NULL,
                UNIQUE(patch_id, table_name, row_index)
            );

            CREATE INDEX IF NOT EXISTS idx_dat_rows_table
                ON dat_rows(patch_id, table_name);
            CREATE INDEX IF NOT EXISTS idx_dat_rows_name
                ON dat_rows(display_name);

            CREATE VIRTUAL TABLE IF NOT EXISTS dat_rows_fts USING fts5(
                table_name,
                key_id,
                display_name,
                summary_text,
                content='dat_rows',
                content_rowid='id',
                tokenize='unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS dat_rows_ai AFTER INSERT ON dat_rows BEGIN
                INSERT INTO dat_rows_fts(rowid, table_name, key_id, display_name, summary_text)
                VALUES (new.id, new.table_name, coalesce(new.key_id, ''), coalesce(new.display_name, ''), new.summary_text);
            END;

            CREATE TRIGGER IF NOT EXISTS dat_rows_ad AFTER DELETE ON dat_rows BEGIN
                INSERT INTO dat_rows_fts(dat_rows_fts, rowid, table_name, key_id, display_name, summary_text)
                VALUES ('delete', old.id, old.table_name, coalesce(old.key_id, ''), coalesce(old.display_name, ''), old.summary_text);
            END;

            CREATE TRIGGER IF NOT EXISTS dat_rows_au AFTER UPDATE ON dat_rows BEGIN
                INSERT INTO dat_rows_fts(dat_rows_fts, rowid, table_name, key_id, display_name, summary_text)
                VALUES ('delete', old.id, old.table_name, coalesce(old.key_id, ''), coalesce(old.display_name, ''), old.summary_text);
                INSERT INTO dat_rows_fts(rowid, table_name, key_id, display_name, summary_text)
                VALUES (new.id, new.table_name, coalesce(new.key_id, ''), coalesce(new.display_name, ''), new.summary_text);
            END;

            CREATE TABLE IF NOT EXISTS wiki_pages (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                patch_id    TEXT NOT NULL,
                title       TEXT NOT NULL,
                category    TEXT NOT NULL,
                url         TEXT NOT NULL,
                content     TEXT NOT NULL,
                raw_json    TEXT,
                fetched_at  TEXT NOT NULL DEFAULT (datetime('now')),
                UNIQUE(patch_id, title)
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS wiki_pages_fts USING fts5(
                title,
                category,
                content,
                content='wiki_pages',
                content_rowid='id',
                tokenize='unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS wiki_pages_ai AFTER INSERT ON wiki_pages BEGIN
                INSERT INTO wiki_pages_fts(rowid, title, category, content)
                VALUES (new.id, new.title, new.category, new.content);
            END;

            CREATE TRIGGER IF NOT EXISTS wiki_pages_ad AFTER DELETE ON wiki_pages BEGIN
                INSERT INTO wiki_pages_fts(wiki_pages_fts, rowid, title, category, content)
                VALUES ('delete', old.id, old.title, old.category, old.content);
            END;

            CREATE TRIGGER IF NOT EXISTS wiki_pages_au AFTER UPDATE ON wiki_pages BEGIN
                INSERT INTO wiki_pages_fts(wiki_pages_fts, rowid, title, category, content)
                VALUES ('delete', old.id, old.title, old.category, old.content);
                INSERT INTO wiki_pages_fts(rowid, title, category, content)
                VALUES (new.id, new.title, new.category, new.content);
            END;

            -- Milestone 3: Official PoE2 Passive & Ascendancy Skill Tree Graph
            CREATE TABLE IF NOT EXISTS passive_nodes (
                node_id         INTEGER PRIMARY KEY,
                patch_id        TEXT NOT NULL,
                name            TEXT NOT NULL,
                is_keystone     INTEGER NOT NULL DEFAULT 0,
                is_notable      INTEGER NOT NULL DEFAULT 0,
                is_jewel_socket INTEGER NOT NULL DEFAULT 0,
                ascendancy      TEXT,
                stats_text      TEXT NOT NULL,
                raw_json        TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_passive_nodes_name ON passive_nodes(lower(name));
            CREATE INDEX IF NOT EXISTS idx_passive_nodes_flags ON passive_nodes(is_keystone, is_notable);

            CREATE TABLE IF NOT EXISTS passive_edges (
                from_id INTEGER NOT NULL,
                to_id   INTEGER NOT NULL,
                PRIMARY KEY (from_id, to_id)
            );

            -- Milestone 3: Clean Paragraph-Chunked Knowledge Store + GPU Dense Embeddings
            CREATE TABLE IF NOT EXISTS kb_chunks (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                patch_id    TEXT NOT NULL,
                source      TEXT NOT NULL,
                category    TEXT NOT NULL,
                title       TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content     TEXT NOT NULL,
                embedding   BLOB,
                UNIQUE(source, category, title, chunk_index)
            );

            CREATE INDEX IF NOT EXISTS idx_kb_chunks_embedded ON kb_chunks(id) WHERE embedding IS NOT NULL;
            "#,
        )?;
        Ok(())
    }

    pub fn upsert_patch(&self, patch_id: &str, source_info: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO patches (patch_id, source_info) VALUES (?1, ?2)
             ON CONFLICT(patch_id) DO UPDATE SET source_info = excluded.source_info, ingested_at = datetime('now')",
            params![patch_id, source_info],
        )?;
        Ok(())
    }

    pub fn insert_dat_rows(&mut self, rows: &[DatRowRecord]) -> Result<usize> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO dat_rows (patch_id, table_name, row_index, key_id, display_name, summary_text, raw_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(patch_id, table_name, row_index) DO UPDATE SET
                    key_id = excluded.key_id,
                    display_name = excluded.display_name,
                    summary_text = excluded.summary_text,
                    raw_json = excluded.raw_json",
            )?;
            for row in rows {
                stmt.execute(params![
                    row.patch_id,
                    row.table_name,
                    row.row_index,
                    row.key_id,
                    row.display_name,
                    row.summary_text,
                    row.raw_json,
                ])?;
            }
        }
        tx.commit()?;
        Ok(rows.len())
    }

    /// Replaces all rows for `(patch_id, table_name)` atomically so re-ingesting a table leaves
    /// zero stale or localized leftover rows.
    pub fn replace_dat_table_rows(
        &mut self,
        patch_id: &str,
        table_name: &str,
        rows: &[DatRowRecord],
    ) -> Result<usize> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "DELETE FROM dat_rows WHERE patch_id = ?1 AND table_name = ?2",
            params![patch_id, table_name],
        )?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO dat_rows (patch_id, table_name, row_index, key_id, display_name, summary_text, raw_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for row in rows {
                stmt.execute(params![
                    row.patch_id,
                    row.table_name,
                    row.row_index,
                    row.key_id,
                    row.display_name,
                    row.summary_text,
                    row.raw_json,
                ])?;
            }
        }
        tx.commit()?;
        Ok(rows.len())
    }

    /// Deletes all rows for a `.datc64` table (e.g. if a legacy localized-only table has no English source).
    pub fn delete_dat_table(&mut self, patch_id: &str, table_name: &str) -> Result<usize> {
        let n = self.conn.execute(
            "DELETE FROM dat_rows WHERE patch_id = ?1 AND table_name = ?2",
            params![patch_id, table_name],
        )?;
        Ok(n)
    }

    pub fn upsert_wiki_pages(&mut self, pages: &[WikiPageRecord]) -> Result<usize> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO wiki_pages (patch_id, title, category, url, content, raw_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(patch_id, title) DO UPDATE SET
                    category = excluded.category,
                    url = excluded.url,
                    content = excluded.content,
                    raw_json = excluded.raw_json,
                    fetched_at = datetime('now')",
            )?;
            for page in pages {
                stmt.execute(params![
                    page.patch_id,
                    page.title,
                    page.category,
                    page.url,
                    page.content,
                    page.raw_json,
                ])?;
            }
        }
        tx.commit()?;
        Ok(pages.len())
    }

    pub fn replace_passive_tree(
        &mut self,
        nodes: &[PassiveNodeRecord],
        edges: &[(i64, i64)],
    ) -> Result<(usize, usize)> {
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM passive_edges", [])?;
        tx.execute("DELETE FROM passive_nodes", [])?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO passive_nodes
                    (node_id, patch_id, name, is_keystone, is_notable, is_jewel_socket, ascendancy, stats_text, raw_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            )?;
            for n in nodes {
                let stats_text = n.stats.join(" ; ");
                stmt.execute(params![
                    n.node_id,
                    n.patch_id,
                    n.name,
                    n.is_keystone as i32,
                    n.is_notable as i32,
                    n.is_jewel_socket as i32,
                    n.ascendancy,
                    stats_text,
                    n.raw_json,
                ])?;
            }
        }
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO passive_edges (from_id, to_id) VALUES (?1, ?2)",
            )?;
            for &(u, v) in edges {
                stmt.execute(params![u, v])?;
                stmt.execute(params![v, u])?;
            }
        }
        tx.commit()?;
        Ok((nodes.len(), edges.len()))
    }

    /// Searches PoE2 passive tree nodes (keystones, notables, ascendancies, stats).
    pub fn search_passives(&self, query: &str, limit: usize) -> Result<Vec<PassiveNodeRecord>> {
        let like = format!("%{}%", query.trim().to_ascii_lowercase());
        let mut stmt = self.conn.prepare(
            "SELECT node_id, patch_id, name, is_keystone, is_notable, is_jewel_socket, ascendancy, stats_text, raw_json
             FROM passive_nodes
             WHERE lower(name) LIKE ?1 OR lower(stats_text) LIKE ?1 OR lower(coalesce(ascendancy, '')) LIKE ?1
             ORDER BY
                CASE WHEN lower(name) = lower(?2) THEN 0
                     WHEN is_keystone = 1 THEN 1
                     WHEN is_notable = 1 THEN 2
                     ELSE 3 END,
                length(name) ASC
             LIMIT ?3",
        )?;
        let rows = stmt.query_map(params![like, query.trim(), limit as i64], row_to_passive)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn resolve_passive_node(&self, name_or_id: &str) -> Result<Option<PassiveNodeRecord>> {
        let trimmed = name_or_id.trim();
        if let Ok(id) = trimmed.trim_start_matches('#').parse::<i64>() {
            return self
                .conn
                .query_row(
                    "SELECT node_id, patch_id, name, is_keystone, is_notable, is_jewel_socket, ascendancy, stats_text, raw_json
                     FROM passive_nodes WHERE node_id = ?1",
                    params![id],
                    row_to_passive,
                )
                .optional()
                .map_err(Into::into);
        }
        if let Some(exact) = self
            .conn
            .query_row(
                "SELECT node_id, patch_id, name, is_keystone, is_notable, is_jewel_socket, ascendancy, stats_text, raw_json
                 FROM passive_nodes
                 WHERE lower(name) = lower(?1)
                 ORDER BY is_keystone DESC, is_notable DESC
                 LIMIT 1",
                params![trimmed],
                row_to_passive,
            )
            .optional()?
        {
            return Ok(Some(exact));
        }
        let hits = self.search_passives(trimmed, 1)?;
        Ok(hits.into_iter().next())
    }

    /// Computes exact BFS shortest path on the PoE2 Passive Skill Tree graph.
    pub fn passive_shortest_path(&self, from_q: &str, to_q: &str) -> Result<PassivePathResult> {
        let from = self
            .resolve_passive_node(from_q)?
            .with_context(|| format!("Passive node not found: `{from_q}`"))?;
        let to = self
            .resolve_passive_node(to_q)?
            .with_context(|| format!("Passive node not found: `{to_q}`"))?;

        let mut adj: HashMap<i64, Vec<i64>> = HashMap::new();
        {
            let mut stmt = self.conn.prepare("SELECT from_id, to_id FROM passive_edges")?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?;
            for r in rows {
                let (u, v) = r?;
                adj.entry(u).or_default().push(v);
            }
        }

        let mut parent: HashMap<i64, i64> = HashMap::new();
        let mut visited: HashSet<i64> = HashSet::new();
        let mut queue = VecDeque::new();
        visited.insert(from.node_id);
        queue.push_back(from.node_id);

        let mut found = from.node_id == to.node_id;
        while let Some(cur) = queue.pop_front() {
            if cur == to.node_id {
                found = true;
                break;
            }
            if let Some(neighbors) = adj.get(&cur) {
                for &nxt in neighbors {
                    if visited.insert(nxt) {
                        parent.insert(nxt, cur);
                        queue.push_back(nxt);
                    }
                }
            }
        }

        if !found {
            bail!(
                "No path connects `{}` ({}) to `{}` ({}) (e.g. separate Ascendancy island)",
                from.name,
                from.node_id,
                to.name,
                to.node_id
            );
        }

        let mut path_ids = vec![to.node_id];
        let mut cur = to.node_id;
        while cur != from.node_id {
            cur = parent[&cur];
            path_ids.push(cur);
        }
        path_ids.reverse();

        let mut nodes = Vec::with_capacity(path_ids.len());
        for id in path_ids {
            if let Some(node) = self.resolve_passive_node(&id.to_string())? {
                nodes.push(node);
            }
        }
        let hops = nodes.len().saturating_sub(1);
        Ok(PassivePathResult {
            from,
            to,
            hops,
            nodes,
        })
    }

    /// Rebuilds `kb_chunks` cleanly from wiki pages, key passive nodes, and rich GGPK game tables.
    /// Preserves existing embeddings when chunk content is unchanged.
    pub fn rebuild_chunks(&mut self) -> Result<usize> {
        let mut new_chunks: Vec<(String, String, String, String, i64, String)> = Vec::new();

        // 1. Wiki pages -> clean heading/paragraph-aware chunks (~750 chars each, no mid-sentence chops)
        {
            let mut stmt = self
                .conn
                .prepare("SELECT patch_id, category, title, content FROM wiki_pages ORDER BY id")?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })?;
            for r in rows {
                let (patch_id, category, title, content) = r?;
                let clean_content = strip_inline_html_tags(&content);
                for (ci, chunk_text) in chunk_markdown_paragraphs(&title, &clean_content, 850)
                    .into_iter()
                    .enumerate()
                {
                    new_chunks.push((
                        patch_id.clone(),
                        "poe2wiki".into(),
                        category.clone(),
                        title.clone(),
                        ci as i64,
                        chunk_text,
                    ));
                }
            }
        }

        // 2. Passive Tree Keystones, Notables & Ascendancy nodes
        {
            let mut stmt = self.conn.prepare(
                "SELECT patch_id, node_id, name, is_keystone, is_notable, ascendancy, stats_text
                 FROM passive_nodes
                 WHERE (is_keystone = 1 OR is_notable = 1 OR ascendancy IS NOT NULL)
                   AND length(trim(name)) > 0 AND length(trim(stats_text)) > 0",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i32>(3)? != 0,
                    r.get::<_, i32>(4)? != 0,
                    r.get::<_, Option<String>>(5)?,
                    r.get::<_, String>(6)?,
                ))
            })?;
            for r in rows {
                let (patch_id, node_id, name, is_ks, is_not, asc, stats) = r?;
                let kind = if is_ks {
                    "Keystone"
                } else if let Some(ref a) = asc {
                    if is_not {
                        "Ascendancy Notable"
                    } else {
                        a.as_str()
                    }
                } else {
                    "Notable"
                };
                let asc_label = asc.as_deref().map(|a| format!(" ({a})")).unwrap_or_default();
                let text = format!("Passive {kind}{asc_label} — {name} [node #{node_id}]: {stats}");
                new_chunks.push((
                    patch_id,
                    "passive_tree".into(),
                    kind.into(),
                    format!("{name} #{node_id}"),
                    0,
                    text,
                ));
            }
        }

        // 3. Rich GGPK game entities (official tooltips, skills, quests, endgame, lore)
        {
            let mut stmt = self.conn.prepare(
                "SELECT patch_id, table_name, row_index, coalesce(display_name, key_id, '#' || row_index), summary_text
                 FROM dat_rows
                 WHERE table_name IN (
                     'ActiveSkills', 'SkillGemInfo', 'KeywordPopups', 'ReminderText',
                     'BuffDefinitions', 'Quest', 'Acts', 'WorldAreas', 'Ascendancy',
                     'Characters', 'GemTags', 'Tips', 'Tutorial', 'AdvancedSkillsTutorial',
                     'EndgameMapContent', 'EndgameMapObjectives', 'SanctumPersistentEffects',
                     'UltimatumModifiers', 'SoulCoreTypes', 'Shrines'
                 )
                   AND length(summary_text) > 20",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })?;
            for r in rows {
                let (patch_id, table_name, row_index, title, summary) = r?;
                // Skip internal placeholders, art paths, and any non-English localized GGPK strings
                if title.contains("[DNT]")
                    || title.contains("[UNUSED]")
                    || summary.contains("Art/")
                    || summary.contains(".dds")
                    || summary.contains("row #")
                    || is_likely_non_english_ggpk(&title)
                    || is_likely_non_english_ggpk(&summary)
                {
                    continue;
                }
                new_chunks.push((
                    patch_id,
                    "ggpk.datc64".into(),
                    table_name.clone(),
                    format!("{title} (#{row_index})"),
                    0,
                    format!("[{table_name}] {title}: {summary}"),
                ));
            }
        }

        let valid_keys: HashSet<(String, String, String, i64)> = new_chunks
            .iter()
            .map(|(_, s, c, t, ci, _)| (s.clone(), c.clone(), t.clone(), *ci))
            .collect();

        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO kb_chunks (patch_id, source, category, title, chunk_index, content)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(source, category, title, chunk_index) DO UPDATE SET
                    patch_id = excluded.patch_id,
                    embedding = CASE WHEN kb_chunks.content = excluded.content THEN kb_chunks.embedding ELSE NULL END,
                    content = excluded.content",
            )?;
            for (patch_id, source, category, title, ci, content) in &new_chunks {
                stmt.execute(params![patch_id, source, category, title, ci, content])?;
            }
        }
        // Prune stale chunks (e.g. removed localized GGPK rows) while keeping embeddings on all unchanged chunks
        {
            let mut stale_ids: Vec<i64> = Vec::new();
            {
                let mut q = tx.prepare(
                    "SELECT id, source, category, title, chunk_index FROM kb_chunks",
                )?;
                let rows = q.query_map([], |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, i64>(4)?,
                    ))
                })?;
                for r in rows {
                    let (id, s, c, t, ci) = r?;
                    if !valid_keys.contains(&(s, c, t, ci)) {
                        stale_ids.push(id);
                    }
                }
            }
            if !stale_ids.is_empty() {
                let mut del = tx.prepare("DELETE FROM kb_chunks WHERE id = ?1")?;
                for id in stale_ids {
                    del.execute(params![id])?;
                }
            }
        }
        tx.commit()?;
        Ok(new_chunks.len())
    }

    pub fn all_chunks_for_index(&self) -> Result<Vec<KbChunk>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, patch_id, source, category, title, chunk_index, content FROM kb_chunks ORDER BY id",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(KbChunk {
                id: r.get(0)?,
                patch_id: r.get(1)?,
                source: r.get(2)?,
                category: r.get(3)?,
                title: r.get(4)?,
                chunk_index: r.get(5)?,
                content: r.get(6)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn unembedded_chunks(&self, limit: usize) -> Result<Vec<KbChunk>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, patch_id, source, category, title, chunk_index, content
             FROM kb_chunks
             WHERE embedding IS NULL
             ORDER BY
                CASE source WHEN 'poe2wiki' THEN 0 WHEN 'passive_tree' THEN 1 ELSE 2 END,
                id ASC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |r| {
            Ok(KbChunk {
                id: r.get(0)?,
                patch_id: r.get(1)?,
                source: r.get(2)?,
                category: r.get(3)?,
                title: r.get(4)?,
                chunk_index: r.get(5)?,
                content: r.get(6)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn store_chunk_embeddings(&mut self, batch: &[(i64, Vec<f32>)]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt =
                tx.prepare("UPDATE kb_chunks SET embedding = ?1 WHERE id = ?2")?;
            for (id, vec) in batch {
                let bytes = f32_slice_to_bytes(vec);
                stmt.execute(params![bytes, id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn get_chunk_by_id(&self, id: i64) -> Result<Option<KbChunk>> {
        self.conn
            .query_row(
                "SELECT id, patch_id, source, category, title, chunk_index, content FROM kb_chunks WHERE id = ?1",
                params![id],
                |r| {
                    Ok(KbChunk {
                        id: r.get(0)?,
                        patch_id: r.get(1)?,
                        source: r.get(2)?,
                        category: r.get(3)?,
                        title: r.get(4)?,
                        chunk_index: r.get(5)?,
                        content: r.get(6)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    /// Exact cosine similarity scan over all GPU-embedded L2-normalized chunks in SQLite.
    pub fn vector_search_chunks(&self, query_emb: &[f32], top_k: usize) -> Result<Vec<(i64, f32)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, embedding FROM kb_chunks WHERE embedding IS NOT NULL")?;
        let mut scored: Vec<(i64, f32)> = Vec::new();
        let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?)))?;
        for r in rows {
            let (id, blob) = r?;
            if blob.len() != query_emb.len() * 4 {
                continue;
            }
            let dot = dot_f32_le_bytes(query_emb, &blob);
            scored.push((id, dot));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(top_k);
        Ok(scored)
    }

    /// Exact / substring structured lookup on decoded `.datc64` rows for agent tool calling.
    pub fn lookup_dat_rows(
        &self,
        table_name: Option<&str>,
        query: &str,
        limit: usize,
    ) -> Result<Vec<DatRowRecord>> {
        let like = format!("%{}%", query.trim().to_ascii_lowercase());
        let mut out = Vec::new();
        if let Some(tbl) = table_name {
            let mut stmt = self.conn.prepare(
                "SELECT patch_id, table_name, row_index, key_id, display_name, summary_text, raw_json
                 FROM dat_rows
                 WHERE lower(table_name) = lower(?1)
                   AND (lower(coalesce(display_name, '')) LIKE ?2
                        OR lower(coalesce(key_id, '')) LIKE ?2
                        OR lower(summary_text) LIKE ?2)
                 ORDER BY CASE WHEN lower(coalesce(display_name, '')) = lower(?3) THEN 0
                               WHEN lower(coalesce(key_id, '')) = lower(?3) THEN 1
                               ELSE 2 END, row_index ASC
                 LIMIT ?4",
            )?;
            let rows = stmt.query_map(params![tbl, like, query.trim(), limit as i64], row_to_dat)?;
            for r in rows {
                out.push(r?);
            }
        } else {
            let mut stmt = self.conn.prepare(
                "SELECT patch_id, table_name, row_index, key_id, display_name, summary_text, raw_json
                 FROM dat_rows
                 WHERE lower(coalesce(display_name, '')) LIKE ?1
                    OR lower(coalesce(key_id, '')) LIKE ?1
                 ORDER BY CASE WHEN lower(coalesce(display_name, '')) = lower(?2) THEN 0 ELSE 1 END,
                          length(coalesce(display_name, key_id)) ASC
                 LIMIT ?3",
            )?;
            let rows = stmt.query_map(params![like, query.trim(), limit as i64], row_to_dat)?;
            for r in rows {
                out.push(r?);
            }
        }
        Ok(out)
    }

    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>> {
        let fts_query = sanitize_fts_query(query);
        if fts_query.is_empty() {
            return Ok(Vec::new());
        }

        let mut hits = Vec::new();
        let half = (limit / 2).max(1) as i64;
        let full = limit as i64;

        {
            let mut stmt = self.conn.prepare(
                "SELECT w.patch_id, w.category, w.title,
                        snippet(wiki_pages_fts, 2, '[', ']', '...', 24) AS snip,
                        w.content
                 FROM wiki_pages_fts
                 JOIN wiki_pages w ON w.id = wiki_pages_fts.rowid
                 WHERE wiki_pages_fts MATCH ?1
                 ORDER BY bm25(wiki_pages_fts, 5.0, 2.0, 1.0)
                 LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![&fts_query, half], |row| {
                Ok(SearchHit {
                    source: "poe2wiki".to_string(),
                    patch_id: row.get(0)?,
                    category: row.get(1)?,
                    title: row.get(2)?,
                    snippet: row.get(3)?,
                    full_text: row.get(4)?,
                })
            })?;
            for r in rows {
                hits.push(r?);
            }
        }

        let remaining = (full - hits.len() as i64).max(half);
        {
            let mut stmt = self.conn.prepare(
                "SELECT d.patch_id, d.table_name,
                        coalesce(d.display_name, d.key_id, '#' || d.row_index) AS title,
                        snippet(dat_rows_fts, 3, '[', ']', '...', 24) AS snip,
                        d.summary_text
                 FROM dat_rows_fts
                 JOIN dat_rows d ON d.id = dat_rows_fts.rowid
                 WHERE dat_rows_fts MATCH ?1
                 ORDER BY bm25(dat_rows_fts, 1.0, 4.0, 6.0, 2.0)
                 LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![&fts_query, remaining], |row| {
                Ok(SearchHit {
                    source: "ggpk.datc64".to_string(),
                    patch_id: row.get(0)?,
                    category: row.get(1)?,
                    title: row.get(2)?,
                    snippet: row.get(3)?,
                    full_text: row.get(4)?,
                })
            })?;
            for r in rows {
                hits.push(r?);
            }
        }

        hits.truncate(limit);
        Ok(hits)
    }

    pub fn stats(&self) -> Result<KbStats> {
        let patches: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM patches", [], |r| r.get(0))?;
        let dat_tables: i64 = self.conn.query_row(
            "SELECT COUNT(DISTINCT table_name) FROM dat_rows",
            [],
            |r| r.get(0),
        )?;
        let dat_rows: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM dat_rows", [], |r| r.get(0))?;
        let wiki_pages: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM wiki_pages", [], |r| r.get(0))?;
        let passive_nodes: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM passive_nodes", [], |r| r.get(0))?;
        let passive_edges: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM passive_edges", [], |r| r.get(0))?;
        let total_chunks: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM kb_chunks", [], |r| r.get(0))?;
        let embedded_chunks: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM kb_chunks WHERE embedding IS NOT NULL",
            [],
            |r| r.get(0),
        )?;
        Ok(KbStats {
            patches,
            dat_tables,
            dat_rows,
            wiki_pages,
            passive_nodes,
            passive_edges,
            total_chunks,
            embedded_chunks,
        })
    }

    pub fn list_dat_tables(&self) -> Result<Vec<(String, i64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT table_name, COUNT(*) AS cnt FROM dat_rows GROUP BY table_name ORDER BY cnt DESC, table_name ASC",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn get_dat_row_json(&self, table_name: &str, name_or_key: &str) -> Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT raw_json FROM dat_rows
                 WHERE lower(table_name) = lower(?1) AND (lower(display_name) = lower(?2) OR lower(key_id) = lower(?2))
                 LIMIT 1",
                params![table_name, name_or_key],
                |r| r.get(0),
            )
            .optional()
            .map_err(Into::into)
    }

    /// Lists all ingested wiki / Cargo / poe2db pages cleanly (stripping inline HTML from poe2db).
    pub fn list_wiki_pages(&self) -> Result<Vec<(String, String, String)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT category, title, content FROM wiki_pages ORDER BY id")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for r in rows {
            let (cat, title, content) = r?;
            let clean = if cat.starts_with("poe2db:") {
                strip_inline_html_tags(&content)
            } else {
                content
            };
            out.push((cat, title, clean));
        }
        Ok(out)
    }

    /// Lists all Keystones, Notables, and Ascendancy passive nodes with non-empty stats.
    pub fn list_key_passives(&self) -> Result<Vec<PassiveNodeRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT node_id, patch_id, name, is_keystone, is_notable, is_jewel_socket, ascendancy, stats_text, raw_json
             FROM passive_nodes
             WHERE (is_keystone = 1 OR is_notable = 1 OR ascendancy IS NOT NULL)
               AND length(trim(name)) > 0 AND length(trim(stats_text)) > 0
             ORDER BY is_keystone DESC, ascendancy IS NOT NULL DESC, name ASC",
        )?;
        let rows = stmt.query_map([], row_to_passive)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Lists decoded `.datc64` rows for a specific table up to `limit`.
    pub fn list_dat_table_rows(&self, table_name: &str, limit: usize) -> Result<Vec<DatRowRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT patch_id, table_name, row_index, key_id, display_name, summary_text, raw_json
             FROM dat_rows
             WHERE table_name = ?1 AND length(trim(summary_text)) > 12
             ORDER BY row_index ASC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![table_name, limit as i64], row_to_dat)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Exports clean, structured Path of Exile 2 training prose (`{"source":..., "title":..., "text":...}`)
    /// from wiki articles, Cargo Gems/Uniques, Passive Skill Tree nodes, and readable GGPK rows.
    pub fn export_training_corpus_jsonl(&self, out_path: impl AsRef<Path>) -> Result<CorpusExportStats> {
        use std::fs::File;
        use std::io::{BufWriter, Write};

        let out_path = out_path.as_ref();
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(out_path)
            .with_context(|| format!("Failed to create corpus JSONL {}", out_path.display()))?;
        let mut w = BufWriter::with_capacity(4 << 20, file);

        let mut wiki_docs = 0usize;
        let mut passive_docs = 0usize;
        let mut dat_docs = 0usize;
        let mut total_chars = 0usize;

        let mut write_doc = |source: &str, title: &str, text: &str| -> Result<()> {
            let trimmed = text.trim();
            if trimmed.len() < 24 {
                return Ok(());
            }
            total_chars += trimmed.len();
            let rec = serde_json::json!({
                "source": source,
                "title": title,
                "text": trimmed,
            });
            writeln!(w, "{}", serde_json::to_string(&rec)?)?;
            Ok(())
        };

        // 1. All wiki pages (mechanics, bosses, crafting, lore, Cargo Uniques & Gems)
        {
            let mut stmt = self
                .conn
                .prepare("SELECT category, title, content FROM wiki_pages ORDER BY id")?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            for r in rows {
                let (cat, title, content) = r?;
                let clean_content = if cat.starts_with("poe2db:") {
                    strip_inline_html_tags(&content)
                } else {
                    content
                };
                let doc = format!(
                    "# {title} (Path of Exile 2 — {cat})\n\n{}",
                    clean_content.trim()
                );
                write_doc("poe2wiki", &title, &doc)?;
                wiki_docs += 1;
            }
        }

        // 2. Meaningful Passive Skill Tree nodes (Keystones, Notables, Ascendancy nodes)
        {
            let mut stmt = self.conn.prepare(
                "SELECT node_id, name, is_keystone, is_notable, ascendancy, stats_text
                 FROM passive_nodes
                 WHERE (is_keystone = 1 OR is_notable = 1 OR ascendancy IS NOT NULL)
                   AND length(trim(stats_text)) > 0
                 ORDER BY is_keystone DESC, ascendancy IS NOT NULL DESC, name ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)? != 0,
                    r.get::<_, i64>(3)? != 0,
                    r.get::<_, Option<String>>(4)?,
                    r.get::<_, String>(5)?,
                ))
            })?;
            for r in rows {
                let (id, name, ks, not, asc, stats) = r?;
                let kind = if ks {
                    "Keystone Passive Skill"
                } else if let Some(ref a) = asc {
                    &format!("{a} Ascendancy Passive Skill")
                } else if not {
                    "Notable Passive Skill"
                } else {
                    "Passive Skill"
                };
                let stats_lines = stats.replace(" ; ", "\n- ");
                let doc = format!(
                    "Path of Exile 2 {kind}: {name} (Node #{id})\nEffects:\n- {stats_lines}"
                );
                write_doc("poe2_passive_tree", &name, &doc)?;
                passive_docs += 1;
            }
        }

        // 3. Clean human-readable GGPK .datc64 prose records (tooltips, dialogue, lore, quests, endgame).
        //    Raw foreign-key/numeric tables (`Stats`, `Mods`, `SkillGems`, `BaseItemTypes`, `PassiveSkills`,
        //    `MonsterVarieties`) are excluded here because they are cleanly represented by joined
        //    `ggpk:*` cards, `poe2db:*` catalogs, `poe2_passive_tree`, and `poe2wiki.net`.
        {
            let mut stmt = self.conn.prepare(
                "SELECT table_name, coalesce(display_name, key_id, '#' || row_index) AS title, summary_text
                 FROM dat_rows
                 WHERE length(trim(summary_text)) >= 30
                   AND table_name IN (
                       'ActiveSkills', 'SkillGemInfo', 'CurrencyItems', 'Essences',
                       'SoulCoreTypes', 'SoulCoreStatCategories', 'CraftingBenchOptions',
                       'Ascendancy', 'Characters', 'Acts', 'WorldAreas', 'CaravanStops',
                       'Quest', 'QuestStates', 'NPCs', 'NPCTextAudio', 'CharacterTextAudio',
                       'FlavourText', 'KeywordPopups', 'ReminderText', 'Tips', 'Tutorial',
                       'AdvancedSkillsTutorial', 'PassiveSkillTreeTutorial',
                       'UniqueStashLayout', 'UniqueChests', 'BuffDefinitions',
                       'EndgameMaps', 'EndgameMapBiomes', 'EndgameMapContent', 'EndgameMapObjectives',
                       'AtlasTrees', 'AtlasNodeDefinition', 'SanctumFloors', 'SanctumRooms',
                       'SanctumPersistentEffects', 'SanctumRewardObjects',
                       'UltimatumEncounters', 'UltimatumEncounterTypes', 'UltimatumModifiers',
                       'UltimatumWagerTypes', 'RitualRuneTypes', 'Expedition2Runes',
                       'Expedition2Recipes', 'Incursion2Crafting', 'Incursion2Rooms',
                       'Incursion2RoomPerLevel', 'Incursion2Medallions', 'Shrines',
                       'ClientStrings', 'ClientStrings2'
                   )
                 ORDER BY table_name, row_index",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            for r in rows {
                let (table, title, summary) = r?;
                if title.contains("[DNT]")
                    || title.contains("[UNUSED]")
                    || summary.contains("Art/")
                    || summary.contains(".dds")
                    || summary.contains(".bk2")
                    || summary.contains("row #")
                    || is_likely_non_english_ggpk(&title)
                    || is_likely_non_english_ggpk(&summary)
                {
                    continue;
                }
                let doc = format!(
                    "Path of Exile 2 Game Data [{table}] — {title}\n{}",
                    summary.trim()
                );
                write_doc("ggpk.datc64", &title, &doc)?;
                dat_docs += 1;
            }
        }

        w.flush()?;
        Ok(CorpusExportStats {
            wiki_docs,
            passive_docs,
            dat_docs,
            total_docs: wiki_docs + passive_docs + dat_docs,
            total_chars,
        })
    }
}

#[derive(Debug, Clone)]
pub struct CorpusExportStats {
    pub wiki_docs: usize,
    pub passive_docs: usize,
    pub dat_docs: usize,
    pub total_docs: usize,
    pub total_chars: usize,
}

fn strip_inline_html_tags(input: &str) -> String {
    // First remove full MediaWiki `<ref ...>...</ref>` citation blocks (and self-closing `<ref .../>`)
    // so Discord footnote URLs and developer quote citations don't pollute chunks or SFT data.
    let mut no_refs = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = find_ascii_case_insensitive(rest, "<ref") {
        let after_tag = &rest[pos + 4..];
        let is_ref_open = after_tag
            .chars()
            .next()
            .is_none_or(|c| c == '>' || c == '/' || c.is_whitespace());
        if !is_ref_open {
            no_refs.push_str(&rest[..pos + 4]);
            rest = after_tag;
            continue;
        }
        no_refs.push_str(&rest[..pos]);
        if let Some(gt) = after_tag.find('>') {
            let tag_header = &after_tag[..gt];
            if tag_header.trim_end().ends_with('/') {
                rest = &after_tag[gt + 1..];
            } else if let Some(close_rel) = find_ascii_case_insensitive(&after_tag[gt + 1..], "</ref>") {
                rest = &after_tag[gt + 1 + close_rel + 6..];
            } else {
                // Unclosed <ref> — drop until end of line
                if let Some(nl) = after_tag[gt + 1..].find('\n') {
                    rest = &after_tag[gt + 1 + nl..];
                } else {
                    rest = "";
                }
            }
        } else {
            rest = "";
        }
    }
    no_refs.push_str(rest);

    // Strip any remaining inline HTML tags (<a ...>, <span ...>, etc.)
    let mut out = String::with_capacity(no_refs.len());
    let mut in_tag = false;
    for ch in no_refs.chars() {
        match ch {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.replace("&#039;", "'")
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
}

/// Detects localized non-English GGPK strings (French/German/Spanish/Russian/CJK/etc.)
/// so English RAG search and training corpora never get polluted by localized game rows.
pub fn is_likely_non_english_ggpk(text: &str) -> bool {
    // Reject Cyrillic, CJK, Hangul, Thai, Arabic scripts immediately
    if text.chars().any(|c| {
        ('\u{0400}'..='\u{04FF}').contains(&c)
            || ('\u{3040}'..='\u{30FF}').contains(&c)
            || ('\u{4E00}'..='\u{9FFF}').contains(&c)
            || ('\u{AC00}'..='\u{D7AF}').contains(&c)
            || ('\u{0E00}'..='\u{0E7F}').contains(&c)
    }) {
        return true;
    }
    let lower = format!(" {} ", text.to_ascii_lowercase());
    const NON_EN_MARKERS: &[&str] = &[
        " dégâts ",
        " de la ",
        " des ",
        " les ",
        " dans ",
        " votre ",
        " vos ",
        " avec ",
        " pour ",
        " peuvent ",
        " augmente ",
        " réduit ",
        " ennemis ",
        " embrasement ",
        " boule de feu",
        " flacons ",
        " compétences ",
        " aptitudes ",
        " schaden ",
        " gegner ",
        " erhöht ",
        " verringert ",
        " daño ",
        " enemigos ",
    ];
    let hits = NON_EN_MARKERS
        .iter()
        .filter(|m| lower.contains(**m))
        .count();
    hits >= 2 || lower.contains(" dégâts ") || lower.contains(" boule de feu") || lower.contains(" embrasement ")
}

fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return None;
    }
    h.windows(n.len()).position(|w| w.eq_ignore_ascii_case(n))
}

fn row_to_passive(r: &rusqlite::Row<'_>) -> rusqlite::Result<PassiveNodeRecord> {
    let stats_text: String = r.get(7)?;
    let stats = if stats_text.trim().is_empty() {
        Vec::new()
    } else {
        stats_text.split(" ; ").map(str::to_string).collect()
    };
    Ok(PassiveNodeRecord {
        node_id: r.get(0)?,
        patch_id: r.get(1)?,
        name: r.get(2)?,
        is_keystone: r.get::<_, i32>(3)? != 0,
        is_notable: r.get::<_, i32>(4)? != 0,
        is_jewel_socket: r.get::<_, i32>(5)? != 0,
        ascendancy: r.get(6)?,
        stats,
        raw_json: r.get(8)?,
    })
}

fn row_to_dat(r: &rusqlite::Row<'_>) -> rusqlite::Result<DatRowRecord> {
    Ok(DatRowRecord {
        patch_id: r.get(0)?,
        table_name: r.get(1)?,
        row_index: r.get(2)?,
        key_id: r.get(3)?,
        display_name: r.get(4)?,
        summary_text: r.get(5)?,
        raw_json: r.get(6)?,
    })
}

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn dot_f32_le_bytes(query: &[f32], blob: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (q, c) in query.iter().zip(blob.chunks_exact(4)) {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        sum += q * v;
    }
    sum
}

/// Splits an article into clean semantic chunks on heading/paragraph boundaries so
/// sentences are never chopped mid-thought.
fn chunk_markdown_paragraphs(title: &str, content: &str, target_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current_heading = String::new();
    let mut buf = String::new();

    let flush = |chunks: &mut Vec<String>, buf: &mut String, heading: &str| {
        let trimmed = buf.trim();
        if trimmed.is_empty() {
            return;
        }
        let header = if heading.is_empty() {
            format!("[{title}] ")
        } else {
            format!("[{title} — {heading}] ")
        };
        chunks.push(format!("{header}{trimmed}"));
        buf.clear();
    };

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if (trimmed.starts_with("==") && trimmed.ends_with("=="))
            || trimmed.starts_with("## ")
            || trimmed.starts_with("### ")
        {
            flush(&mut chunks, &mut buf, &current_heading);
            current_heading = trimmed
                .trim_matches('=')
                .trim_start_matches('#')
                .trim()
                .to_string();
            continue;
        }
        if !buf.is_empty() && buf.len() + trimmed.len() + 1 > target_chars {
            flush(&mut chunks, &mut buf, &current_heading);
        }
        // Guard against giant single-line wiki tables by splitting cleanly on whitespace
        if trimmed.len() > target_chars {
            for word in trimmed.split_whitespace() {
                if !buf.is_empty() && buf.len() + word.len() + 1 > target_chars {
                    flush(&mut chunks, &mut buf, &current_heading);
                }
                if !buf.is_empty() {
                    buf.push(' ');
                }
                buf.push_str(word);
            }
            continue;
        }
        if !buf.is_empty() {
            buf.push('\n');
        }
        buf.push_str(trimmed);
    }
    flush(&mut chunks, &mut buf, &current_heading);

    if chunks.is_empty() && !content.trim().is_empty() {
        chunks.push(format!("[{title}] {}", content.trim()));
    }
    chunks
}

fn sanitize_fts_query(raw: &str) -> String {
    const STOP_WORDS: &[&str] = &[
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
        "how", "i", "in", "is", "it", "its", "me", "much", "my", "of", "on", "or", "path",
        "exile", "poe", "poe2", "that", "the", "this", "to", "what", "when", "where", "which",
        "who", "why", "with", "work", "works", "you", "your",
    ];

    let mut terms: Vec<String> = Vec::new();
    for token in raw.split_whitespace() {
        let cleaned: String = token
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        if cleaned.len() < 2 {
            continue;
        }
        let lower = cleaned.to_ascii_lowercase();
        if STOP_WORDS.contains(&lower.as_str()) {
            continue;
        }
        let expr = format!("\"{cleaned}\"*");
        if !terms.contains(&expr) {
            terms.push(expr);
        }
    }

    if terms.is_empty() {
        for token in raw.split_whitespace() {
            let cleaned: String = token
                .chars()
                .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
                .collect();
            if !cleaned.is_empty() {
                terms.push(format!("\"{cleaned}\"*"));
            }
        }
    }

    terms.join(" OR ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_fts_search() -> Result<()> {
        let mut kb = KnowledgeBase::open_in_memory()?;
        kb.upsert_patch("test-0.1", "unit-test")?;

        kb.insert_dat_rows(&[DatRowRecord {
            patch_id: "test-0.1".into(),
            table_name: "SkillGems".into(),
            row_index: 0,
            key_id: Some("Fireball".into()),
            display_name: Some("Fireball".into()),
            summary_text: "Fireball launches an exploding projectile dealing Fire damage.".into(),
            raw_json: r#"{"Id":"Fireball","Name":"Fireball"}"#.into(),
        }])?;

        kb.upsert_wiki_pages(&[WikiPageRecord {
            patch_id: "test-0.1".into(),
            title: "Spirit".into(),
            category: "Mechanics".into(),
            url: "https://www.poe2wiki.net/wiki/Spirit".into(),
            content: "Spirit is a resource in Path of Exile 2 used to reserve persistent buffs and minions.".into(),
            raw_json: None,
        }])?;

        let stats = kb.stats()?;
        assert_eq!(stats.dat_rows, 1);
        assert_eq!(stats.wiki_pages, 1);

        let spirit_hits = kb.search("Spirit persistent", 5)?;
        assert_eq!(spirit_hits.len(), 1);
        assert_eq!(spirit_hits[0].title, "Spirit");

        let gem_hits = kb.search("Fireball", 5)?;
        assert_eq!(gem_hits.len(), 1);
        assert_eq!(gem_hits[0].category, "SkillGems");
        Ok(())
    }

    #[test]
    fn passive_tree_bfs_shortest_path() -> Result<()> {
        let mut kb = KnowledgeBase::open_in_memory()?;
        let mk = |id: i64, name: &str, ks: bool| PassiveNodeRecord {
            node_id: id,
            patch_id: "1.0".into(),
            name: name.into(),
            is_keystone: ks,
            is_notable: false,
            is_jewel_socket: false,
            ascendancy: None,
            stats: vec![format!("Stat of {name}")],
            raw_json: "{}".into(),
        };
        kb.replace_passive_tree(
            &[
                mk(1, "Chaos Inoculation", true),
                mk(2, "Travel Int", false),
                mk(3, "Eldritch Battery", true),
            ],
            &[(1, 2), (2, 3)],
        )?;

        let path = kb.passive_shortest_path("Chaos Inoculation", "Eldritch Battery")?;
        assert_eq!(path.hops, 2);
        assert_eq!(path.nodes.len(), 3);
        assert_eq!(path.nodes[1].name, "Travel Int");
        Ok(())
    }

    #[test]
    fn strip_inline_html_removes_wiki_ref_blocks_and_entities() {
        let raw = "Persistent buffs do not reserve spirit<ref name=\"a\">Confirmed on https://discord.com/channels/123</ref>. Also<ref name=\"a\" /> Varashta&#039;s <b>blessing</b>.";
        let clean = strip_inline_html_tags(raw);
        assert_eq!(
            clean,
            "Persistent buffs do not reserve spirit. Also Varashta's blessing."
        );
    }

    #[test]
    fn non_english_ggpk_filter_and_stale_chunk_pruning() -> Result<()> {
        assert!(is_likely_non_english_ggpk(
            "Augmente considérablement les Dégâts sur la durée provenant de l'Embrasement appliqué par Boule de feu."
        ));
        assert!(is_likely_non_english_ggpk(
            "Les dégâts de feu peuvent embraser leurs victimes."
        ));
        assert!(!is_likely_non_english_ggpk(
            "Fireball launches an exploding projectile dealing Fire damage with a high chance to Ignite."
        ));

        let mut kb = KnowledgeBase::open_in_memory()?;
        kb.upsert_patch("test", "test")?;
        kb.replace_dat_table_rows(
            "test",
            "Tips",
            &[
                DatRowRecord {
                    patch_id: "test".into(),
                    table_name: "Tips".into(),
                    row_index: 0,
                    key_id: Some("K0".into()),
                    display_name: Some("English Tip".into()),
                    summary_text: "Hold Shift to attack in place without moving toward enemies.".into(),
                    raw_json: "{}".into(),
                },
                DatRowRecord {
                    patch_id: "test".into(),
                    table_name: "Tips".into(),
                    row_index: 1,
                    key_id: Some("K1".into()),
                    display_name: Some("French Tip".into()),
                    summary_text: "Les dégâts de feu peuvent embraser leurs victimes.".into(),
                    raw_json: "{}".into(),
                },
            ],
        )?;
        let n1 = kb.rebuild_chunks()?;
        assert_eq!(n1, 1, "French GGPK row must be excluded from kb_chunks");

        // Replace table with empty rows -> stale chunk must be pruned cleanly
        kb.replace_dat_table_rows("test", "Tips", &[])?;
        let n2 = kb.rebuild_chunks()?;
        assert_eq!(n2, 0);
        assert_eq!(kb.stats()?.total_chunks, 0);
        Ok(())
    }

    #[test]
    fn eval_holdout_helpers_are_deterministic_and_symmetric() {
        assert!(is_eval_holdout_passive("Chaos Inoculation"));
        assert!(is_eval_holdout_passive_path(
            "Chaos Inoculation",
            "Eldritch Battery"
        ));
        assert!(is_eval_holdout_passive_path(
            "Eldritch Battery",
            "Chaos Inoculation"
        ));
        assert_eq!(
            is_eval_holdout_passive_path("Resolute Technique", "Acrobatics"),
            is_eval_holdout_passive_path("Acrobatics", "Resolute Technique")
        );
        assert!(is_eval_holdout_armour(10_000.0, 1_000.0));
        assert!(is_eval_holdout_armour(15_000.0, 1_500.0));
        assert!(!is_eval_holdout_armour(8_000.0, 500.0));
    }
}

/// Deterministic FNV-1a 64-bit bucket helper shared between `poe2-eval`, `sft_gen`, and `grpo`
/// so auto-generated `--suite full` benchmark items are strictly held out from SFT & RLVR.
pub fn eval_holdout_bucket(namespace: &str, key: &str, modulo: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in namespace.bytes() {
        h ^= b.to_ascii_lowercase() as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= 0xff;
    h = h.wrapping_mul(0x0100_0000_01b3);
    for b in key.trim().bytes() {
        h ^= b.to_ascii_lowercase() as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h % modulo.max(1)
}

/// Reserves ~5% of wiki / `poe2db` / Cargo pages exclusively for `poe2-eval --suite full`.
pub fn is_eval_holdout_wiki(title: &str) -> bool {
    eval_holdout_bucket("wiki", title, 20) == 17
}

/// Reserves `Chaos Inoculation` + ~10% of passive nodes exclusively for `poe2-eval --suite full`.
pub fn is_eval_holdout_passive(name: &str) -> bool {
    name.trim().eq_ignore_ascii_case("Chaos Inoculation")
        || eval_holdout_bucket("passive", name, 10) == 7
}

/// Reserves `Chaos Inoculation <-> Eldritch Battery` + ~5% of unordered passive pairs for eval.
pub fn is_eval_holdout_passive_path(a: &str, b: &str) -> bool {
    let al = a.trim().to_ascii_lowercase();
    let bl = b.trim().to_ascii_lowercase();
    if (al == "chaos inoculation" && bl == "eldritch battery")
        || (bl == "chaos inoculation" && al == "eldritch battery")
    {
        return true;
    }
    let pair = if al <= bl {
        format!("{al}|{bl}")
    } else {
        format!("{bl}|{al}")
    };
    eval_holdout_bucket("passive_path", &pair, 20) == 17
}

/// Reserves specific `(armour, hit)` math pairs exclusively for `poe2-eval`.
pub fn is_eval_holdout_armour(armour: f64, hit: f64) -> bool {
    const HELD_OUT: &[(i64, i64)] = &[
        (10_000, 1_000),
        (15_000, 1_500),
        (15_000, 3_000),
        (25_000, 2_500),
        (5_000, 500),
        (18_000, 1_200),
        (9_000, 600),
        (30_000, 1_500),
        (12_000, 800),
    ];
    let a = armour.round() as i64;
    let h = hit.round() as i64;
    HELD_OUT.iter().any(|&(ha, hh)| ha == a && hh == h)
}
