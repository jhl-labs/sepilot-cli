import type { SqliteDatabase } from '../db/sqlite.js'
import { memoryResetOwner } from './reset.js'

interface Migration {
  version: number
  description: string
  up(db: SqliteDatabase): void
}

function createMemoryProjectionTriggers(db: SqliteDatabase, preserveAllRevisions: boolean, supportsIdentityRetirement = false): void {
  const write = preserveAllRevisions ? 'INSERT' : 'INSERT OR REPLACE'
  const conflict = preserveAllRevisions
    ? 'ON CONFLICT(memory_id, content, tags, source_ids) ' + (supportsIdentityRetirement ? 'DO UPDATE SET blocks_relearning = 1' : 'DO NOTHING')
    : ''
  const retraction = `${write} INTO memory_retractions(memory_id, content, tags, source_ids)
    VALUES(old.id, old.content, CASE WHEN json_valid(old.tags) THEN old.tags ELSE '[]' END,
      COALESCE(json_extract(CASE WHEN json_valid(old.metadata) THEN old.metadata ELSE '{}' END, '$.memory.sourceIds'), '[]'))
    ${conflict}`
  db.exec(`
    CREATE TRIGGER memory_projection_update AFTER UPDATE OF content, tags, metadata ON memories
    WHEN old.content != new.content OR (COALESCE((SELECT group_concat(value, '|') FROM (SELECT value FROM json_each(CASE WHEN json_valid(old.tags) THEN old.tags ELSE '[]' END) WHERE value LIKE 'scope:%' ORDER BY value)), '') != COALESCE((SELECT group_concat(value, '|') FROM (SELECT value FROM json_each(CASE WHEN json_valid(new.tags) THEN new.tags ELSE '[]' END) WHERE value LIKE 'scope:%' ORDER BY value)), ''))
      OR COALESCE(json_extract(CASE WHEN json_valid(new.metadata) THEN new.metadata ELSE '{}' END, '$.memory.status'), 'active') = 'retracted'
    BEGIN
      INSERT INTO memory_projection_changes(memory_id, old_content, old_tags, new_content)
      VALUES(old.id, old.content, CASE WHEN json_valid(old.tags) THEN old.tags ELSE '[]' END,
        CASE WHEN (COALESCE((SELECT group_concat(value, '|') FROM (SELECT value FROM json_each(CASE WHEN json_valid(old.tags) THEN old.tags ELSE '[]' END) WHERE value LIKE 'scope:%' ORDER BY value)), '') != COALESCE((SELECT group_concat(value, '|') FROM (SELECT value FROM json_each(CASE WHEN json_valid(new.tags) THEN new.tags ELSE '[]' END) WHERE value LIKE 'scope:%' ORDER BY value)), '')) OR COALESCE(json_extract(CASE WHEN json_valid(new.metadata) THEN new.metadata ELSE '{}' END, '$.memory.status'), 'active') != 'active' THEN NULL ELSE new.content END);
      ${retraction};
      DELETE FROM memory_graph_edges WHERE id IN (
        SELECT e.id FROM memory_graph_edges e, json_each(e.evidence_memory_ids) j WHERE j.value = old.id
      );
      DELETE FROM memory_graph_nodes WHERE id IN (
        SELECT n.id FROM memory_graph_nodes n, json_each(n.evidence_memory_ids) j WHERE j.value = old.id
      );
    END;
    CREATE TRIGGER memory_projection_delete AFTER DELETE ON memories BEGIN
      INSERT INTO memory_projection_changes(memory_id, old_content, old_tags, new_content)
        VALUES(old.id, old.content, CASE WHEN json_valid(old.tags) THEN old.tags ELSE '[]' END, NULL);
      ${retraction};
      DELETE FROM memory_graph_edges WHERE id IN (
        SELECT e.id FROM memory_graph_edges e, json_each(e.evidence_memory_ids) j WHERE j.value = old.id
      );
      DELETE FROM memory_graph_nodes WHERE id IN (
        SELECT n.id FROM memory_graph_nodes n, json_each(n.evidence_memory_ids) j WHERE j.value = old.id
      );
    END;
  `)
}

const MIGRATIONS: Migration[] = [
  {
    version: 1,
    description: 'Create base memory schema',
    up(db) {
      db.exec(`
        CREATE TABLE IF NOT EXISTS memories (
          id TEXT PRIMARY KEY,
          content TEXT NOT NULL,
          source TEXT,
          tags TEXT,
          created_at TEXT NOT NULL DEFAULT (datetime('now')),
          updated_at TEXT NOT NULL DEFAULT (datetime('now')),
          session_id TEXT,
          metadata TEXT
        )
      `)

      db.exec(`
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
          content, tags, content=memories, content_rowid=rowid
        )
      `)

      db.exec(`
        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
          INSERT INTO memories_fts(rowid, content, tags) VALUES (new.rowid, new.content, new.tags);
        END
      `)
      db.exec(`
        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
          INSERT INTO memories_fts(memories_fts, rowid, content, tags) VALUES('delete', old.rowid, old.content, old.tags);
        END
      `)
      db.exec(`
        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
          INSERT INTO memories_fts(memories_fts, rowid, content, tags) VALUES('delete', old.rowid, old.content, old.tags);
          INSERT INTO memories_fts(rowid, content, tags) VALUES (new.rowid, new.content, new.tags);
        END
      `)
    },
  },
  {
    version: 2,
    description: 'Add importance column to memories',
    up(db) {
      try {
        db.prepare('ALTER TABLE memories ADD COLUMN importance REAL DEFAULT 0.5').run()
      } catch {
      }
    },
  },
  {
    version: 3,
    description: 'Add semantic embedding cache columns to memories',
    up(db) {
      const statements = [
        'ALTER TABLE memories ADD COLUMN embedding BLOB',
        'ALTER TABLE memories ADD COLUMN embedding_model TEXT',
        "ALTER TABLE memories ADD COLUMN embedding_state TEXT NOT NULL DEFAULT 'disabled'",
        'ALTER TABLE memories ADD COLUMN embedding_error TEXT',
        'ALTER TABLE memories ADD COLUMN embedding_updated_at TEXT',
      ]

      for (const statement of statements) {
        try {
          db.prepare(statement).run()
        } catch {
        }
      }

      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memories_embedding_model
        ON memories(embedding_model)
      `).run()
    },
  },
  {
    version: 4,
    description: 'Create semantic index state table',
    up(db) {
      db.exec(`
        CREATE TABLE IF NOT EXISTS semantic_index_state (
          singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
          provider_id TEXT,
          model TEXT,
          dimensions INTEGER,
          status TEXT NOT NULL DEFAULT 'disabled',
          last_error TEXT,
          updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
      `)

      db.prepare(`
        INSERT INTO semantic_index_state (
          singleton,
          status,
          updated_at
        )
        VALUES (1, 'disabled', datetime('now'))
        ON CONFLICT(singleton) DO NOTHING
      `).run()
    },
  },
  {
    version: 5,
    description: 'Add document memory tables and chunk metadata',
    up(db) {
      const statements = [
        'ALTER TABLE memories ADD COLUMN document_id TEXT',
        'ALTER TABLE memories ADD COLUMN chunk_index INTEGER',
        'ALTER TABLE memories ADD COLUMN chunk_count INTEGER',
        'ALTER TABLE memories ADD COLUMN chunk_start INTEGER',
        'ALTER TABLE memories ADD COLUMN chunk_end INTEGER',
        'ALTER TABLE memories ADD COLUMN chunk_title TEXT',
      ]

      for (const statement of statements) {
        try {
          db.prepare(statement).run()
        } catch {
        }
      }

      db.exec(`
        CREATE TABLE IF NOT EXISTS memory_documents (
          id TEXT PRIMARY KEY,
          title TEXT NOT NULL,
          path TEXT,
          mime_type TEXT,
          source_file_id TEXT,
          tags TEXT,
          chunk_count INTEGER NOT NULL DEFAULT 0,
          content TEXT NOT NULL,
          created_at TEXT NOT NULL DEFAULT (datetime('now')),
          updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
      `)

      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memories_document_id
        ON memories(document_id)
      `).run()

      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memories_source_document
        ON memories(source, document_id)
      `).run()
    },
  },
  {
    version: 6,
    description: 'Add semantic memory audit trail',
    up(db) {
      db.exec(`
        CREATE TABLE IF NOT EXISTS memory_audit (
          id TEXT PRIMARY KEY,
          memory_id TEXT NOT NULL,
          action TEXT NOT NULL,
          actor TEXT NOT NULL,
          reason TEXT,
          before_json TEXT,
          after_json TEXT,
          created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
      `)

      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memory_audit_memory_created
        ON memory_audit(memory_id, created_at DESC)
      `).run()

      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memory_audit_created
        ON memory_audit(created_at DESC)
      `).run()
    },
  },
  {
    version: 7,
    description: 'Add memory access counter columns + indexes',
    up(db) {
      const statements = [
        'ALTER TABLE memories ADD COLUMN access_count INTEGER NOT NULL DEFAULT 0',
        'ALTER TABLE memories ADD COLUMN last_accessed_at TEXT',
      ]
      for (const statement of statements) {
        try {
          db.prepare(statement).run()
        } catch {
        }
      }
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memories_access_count
        ON memories(access_count DESC)
      `).run()
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memories_last_accessed_at
        ON memories(last_accessed_at DESC)
      `).run()
    },
  },
  {
    version: 8,
    description: 'Add pinned flag for prune-immune memories',
    up(db) {
      try {
        db.prepare('ALTER TABLE memories ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0').run()
      } catch {
      }
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memories_pinned
        ON memories(pinned)
      `).run()
    },
  },
  {
    version: 9,
    description: 'Add durable memory knowledge graph tables',
    up(db) {
      db.exec(`
        CREATE TABLE IF NOT EXISTS memory_graph_nodes (
          id TEXT PRIMARY KEY,
          label TEXT NOT NULL,
          kind TEXT NOT NULL,
          aliases TEXT NOT NULL DEFAULT '[]',
          tags TEXT NOT NULL DEFAULT '[]',
          evidence_memory_ids TEXT NOT NULL DEFAULT '[]',
          confidence REAL NOT NULL DEFAULT 0.5,
          created_at TEXT NOT NULL DEFAULT (datetime('now')),
          updated_at TEXT NOT NULL DEFAULT (datetime('now')),
          last_seen_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
      `)

      db.exec(`
        CREATE TABLE IF NOT EXISTS memory_graph_edges (
          id TEXT PRIMARY KEY,
          from_node_id TEXT NOT NULL,
          to_node_id TEXT NOT NULL,
          relation TEXT NOT NULL,
          tags TEXT NOT NULL DEFAULT '[]',
          evidence_memory_ids TEXT NOT NULL DEFAULT '[]',
          confidence REAL NOT NULL DEFAULT 0.5,
          created_at TEXT NOT NULL DEFAULT (datetime('now')),
          updated_at TEXT NOT NULL DEFAULT (datetime('now')),
          last_seen_at TEXT NOT NULL DEFAULT (datetime('now')),
          FOREIGN KEY (from_node_id) REFERENCES memory_graph_nodes(id) ON DELETE CASCADE,
          FOREIGN KEY (to_node_id) REFERENCES memory_graph_nodes(id) ON DELETE CASCADE
        )
      `)

      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memory_graph_nodes_label_lc
        ON memory_graph_nodes(lower(label))
      `).run()
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memory_graph_nodes_kind
        ON memory_graph_nodes(kind)
      `).run()
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memory_graph_nodes_last_seen
        ON memory_graph_nodes(last_seen_at DESC)
      `).run()
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memory_graph_edges_from
        ON memory_graph_edges(from_node_id)
      `).run()
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memory_graph_edges_to
        ON memory_graph_edges(to_node_id)
      `).run()
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memory_graph_edges_relation
        ON memory_graph_edges(relation)
      `).run()
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memory_graph_edges_last_seen
        ON memory_graph_edges(last_seen_at DESC)
      `).run()
    },
  },
  {
    version: 10,
    description: 'Add memory_documents content hash for ingest dedup',
    up(db) {
      try {
        db.prepare('ALTER TABLE memory_documents ADD COLUMN content_hash TEXT').run()
      } catch {
      }
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memory_documents_content_hash
        ON memory_documents(content_hash)
      `).run()
    },
  },
  {
    version: 11,
    description: 'Add created_at and embedding-backfill indexes for large stores',
    up(db) {
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memories_created_at
        ON memories(created_at DESC)
      `).run()
      db.prepare(`
        CREATE INDEX IF NOT EXISTS idx_memories_embedding_backfill
        ON memories(updated_at)
        WHERE embedding IS NULL
      `).run()
    },
  },
  {
    version: 12,
    description: 'Add bounded-retry bookkeeping for failed embeddings',
    up(db) {
      try {
        db.prepare('ALTER TABLE memories ADD COLUMN embedding_attempts INTEGER NOT NULL DEFAULT 0').run()
      } catch {
      }
      try {
        db.prepare('ALTER TABLE memories ADD COLUMN embedding_next_retry_at TEXT').run()
      } catch {
      }
    },
  },
  {
    version: 13,
    description: 'Add base_importance so importance recompute is deterministic (no ratchet saturation)',
    up(db) {
      try {
        db.prepare('ALTER TABLE memories ADD COLUMN base_importance REAL').run()
      } catch {
      }
      db.prepare(
        'UPDATE memories SET base_importance = COALESCE(importance, 0.5) WHERE base_importance IS NULL',
      ).run()
    },
  },
  {
    version: 14,
    description: 'Durable memory projection outbox and conservative graph invalidation',
    up(db) {
      db.exec(`
        CREATE TABLE memory_projection_changes (
          sequence INTEGER PRIMARY KEY AUTOINCREMENT,
          memory_id TEXT NOT NULL, old_content TEXT NOT NULL,
          old_tags TEXT NOT NULL, new_content TEXT
        );
        CREATE TABLE memory_retractions (
          memory_id TEXT PRIMARY KEY, content TEXT NOT NULL, tags TEXT NOT NULL, source_ids TEXT NOT NULL DEFAULT '[]',
          retracted_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
      `)
      createMemoryProjectionTriggers(db, false)
    },
  },
  {
    version: 15,
    description: 'Persist owner memory reset boundaries',
    up(db) {
      db.exec(`CREATE TABLE memory_resets (owner TEXT PRIMARY KEY, reset_at TEXT NOT NULL)`)
    },
  },
  {
    version: 16,
    description: 'Preserve every retired memory revision and its source lineage',
    up(db) {
      db.exec(`
        DROP TRIGGER memory_projection_update;
        DROP TRIGGER memory_projection_delete;
        ALTER TABLE memory_retractions RENAME TO memory_retractions_v15;
        CREATE TABLE memory_retractions (
          memory_id TEXT NOT NULL, content TEXT NOT NULL, tags TEXT NOT NULL, source_ids TEXT NOT NULL DEFAULT '[]',
          retracted_at TEXT NOT NULL DEFAULT (datetime('now')),
          PRIMARY KEY (memory_id, content, tags, source_ids)
        ) WITHOUT ROWID;
        INSERT INTO memory_retractions(memory_id, content, tags, source_ids, retracted_at)
          SELECT memory_id, content, tags, source_ids, retracted_at FROM memory_retractions_v15;
        DROP TABLE memory_retractions_v15;
      `)
      createMemoryProjectionTriggers(db, true)
    },
  },
  {
    version: 17,
    description: 'Fence embedding work with a stored memory revision',
    up(db) {
      db.exec(`
        ALTER TABLE memories ADD COLUMN embedding_revision TEXT NOT NULL DEFAULT '';
        DROP TRIGGER memories_au;
        CREATE TRIGGER memories_au AFTER UPDATE OF content, tags ON memories BEGIN
          INSERT INTO memories_fts(memories_fts, rowid, content, tags) VALUES('delete', old.rowid, old.content, old.tags);
          INSERT INTO memories_fts(rowid, content, tags) VALUES (new.rowid, new.content, new.tags);
        END;
        CREATE TRIGGER memory_embedding_revision_insert AFTER INSERT ON memories BEGIN
          UPDATE memories SET embedding_revision = lower(hex(randomblob(16))) WHERE rowid = new.rowid;
        END;
        CREATE TRIGGER memory_embedding_revision_update AFTER UPDATE OF content ON memories BEGIN
          UPDATE memories SET embedding_revision = lower(hex(randomblob(16))),
            embedding_attempts = CASE WHEN old.content != new.content THEN 0 ELSE new.embedding_attempts END,
            embedding_next_retry_at = CASE WHEN old.content != new.content THEN NULL ELSE new.embedding_next_retry_at END
          WHERE rowid = new.rowid;
        END;
      `)
    },
  },
  {
    version: 18,
    description: 'Assign durable revisions to editable memory records',
    up(db) {
      db.exec(`
        ALTER TABLE memories ADD COLUMN memory_revision TEXT NOT NULL DEFAULT '';
        UPDATE memories SET memory_revision = lower(hex(randomblob(16)));
        CREATE TRIGGER memory_revision_insert AFTER INSERT ON memories BEGIN
          UPDATE memories SET memory_revision = lower(hex(randomblob(16))) WHERE rowid = new.rowid;
        END;
        CREATE TRIGGER memory_revision_update AFTER UPDATE OF content, source, tags, metadata, session_id, document_id ON memories
        WHEN old.content IS NOT new.content OR old.source IS NOT new.source OR old.tags IS NOT new.tags
          OR old.metadata IS NOT new.metadata OR old.session_id IS NOT new.session_id OR old.document_id IS NOT new.document_id BEGIN
          UPDATE memories SET memory_revision = lower(hex(randomblob(16))) WHERE rowid = new.rowid;
        END;
      `)
    },
  },
  {
    version: 19,
    description: 'Bind journal promotion and its file projection to captured evidence',
    up(db) {
      db.exec(`
        CREATE TABLE memory_journal_sources (
          owner TEXT NOT NULL, date TEXT NOT NULL, session_id TEXT NOT NULL,
          user_event_id TEXT NOT NULL, assistant_event_id TEXT NOT NULL, completed_at TEXT NOT NULL,
          PRIMARY KEY(owner, date, session_id, assistant_event_id)
        ) WITHOUT ROWID;
        ALTER TABLE memory_projection_changes ADD COLUMN section_title TEXT;
        ALTER TABLE memory_projection_changes ADD COLUMN expected_revision TEXT;
      `)
    },
  },
  {
    version: 20,
    description: 'Bind automatic document recall to its indexed source and retract unbound legacy copies',
    up(db) {
      const retractLinked = (predicate: string) => `UPDATE memories
        SET metadata = json_set(metadata, '$.memory.status', 'retracted'), updated_at = datetime('now')
        WHERE id IN (SELECT memory_id FROM memory_document_recall_sources WHERE ${predicate})
          AND json_extract(metadata, '$.memory.origin') != 'user'
          AND json_extract(metadata, '$.memory.status') != 'retracted';`
      db.exec(`
        CREATE TABLE memory_document_recall_sources (
          memory_id TEXT PRIMARY KEY, document_id TEXT NOT NULL, chunk_id TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE INDEX memory_document_recall_by_document ON memory_document_recall_sources(document_id);
        CREATE INDEX memory_document_recall_by_chunk ON memory_document_recall_sources(chunk_id);
        CREATE TRIGGER memory_document_recall_chunk_delete AFTER DELETE ON memories BEGIN
          ${retractLinked('chunk_id = old.id')}
          DELETE FROM memory_document_recall_sources WHERE memory_id = old.id;
        END;
        CREATE TRIGGER memory_document_recall_chunk_update AFTER UPDATE OF memory_revision ON memories
        WHEN old.document_id IS NOT NULL AND old.memory_revision IS NOT new.memory_revision BEGIN
          ${retractLinked('chunk_id = old.id')}
        END;
        CREATE TRIGGER memory_document_recall_document_delete AFTER DELETE ON memory_documents BEGIN
          ${retractLinked('document_id = old.id')}
        END;
        CREATE TRIGGER memory_document_recall_document_update AFTER UPDATE OF title, path, mime_type, source_file_id, tags ON memory_documents
        WHEN old.title IS NOT new.title OR old.path IS NOT new.path OR old.mime_type IS NOT new.mime_type
          OR old.source_file_id IS NOT new.source_file_id OR old.tags IS NOT new.tags BEGIN
          ${retractLinked('document_id = old.id')}
        END;
        UPDATE memories SET metadata = json_set(
          CASE WHEN json_valid(metadata) THEN metadata ELSE '{}' END, '$.memory',
          json_set(COALESCE(json_extract(CASE WHEN json_valid(metadata) THEN metadata ELSE '{}' END, '$.memory'),
            '{"kind":"episodic","origin":"inferred","observedAt":"1970-01-01T00:00:00.000Z","sourceIds":[]}'), '$.status', 'retracted')),
          updated_at = datetime('now')
        WHERE id GLOB 'rag-promotion:*' AND source = 'conversation'
          AND EXISTS (SELECT 1 FROM json_each(CASE WHEN json_valid(tags) THEN tags ELSE '[]' END) WHERE value = 'document-recall')
          AND COALESCE(json_extract(CASE WHEN json_valid(metadata) THEN metadata ELSE '{}' END, '$.memory.origin'), 'inferred') != 'user';
      `)
    },
  },
  {
    version: 21,
    description: 'Track the originating sessions of automatic memories across consolidation',
    up(db) {
      const tags = "CASE WHEN json_valid(m.tags) THEN m.tags ELSE '[]' END"
      const metadata = "CASE WHEN json_valid(m.metadata) THEN m.metadata ELSE '{}' END"
      db.exec(`
        CREATE TABLE memory_session_sources (
          memory_id TEXT NOT NULL, session_id TEXT NOT NULL,
          PRIMARY KEY (memory_id, session_id)
        ) WITHOUT ROWID;
        CREATE INDEX memory_session_sources_by_session ON memory_session_sources(session_id);
        CREATE TABLE memory_retired_sessions (session_id TEXT PRIMARY KEY) WITHOUT ROWID;
        CREATE INDEX memory_journal_sources_by_event ON memory_journal_sources(owner, user_event_id);
        CREATE TRIGGER memory_session_sources_delete AFTER DELETE ON memories BEGIN
          DELETE FROM memory_session_sources WHERE memory_id = old.id;
        END;

        INSERT OR IGNORE INTO memory_session_sources
          SELECT id, session_id FROM memories
          WHERE session_id IS NOT NULL AND session_id != '';
        INSERT OR IGNORE INTO memory_session_sources
          SELECT m.id, substr(scope.value, length('scope:session:') + 1)
          FROM memories m, json_each(${tags}) scope
          WHERE m.source = 'conversation' AND scope.value GLOB 'scope:session:?*'
            AND 'source:auto' IN (SELECT value FROM json_each(${tags}));
        INSERT OR IGNORE INTO memory_session_sources
          SELECT m.id, j.session_id
          FROM memories m, json_each(json_extract(${metadata}, '$.memory.sourceIds')) evidence
          JOIN memory_journal_sources j ON j.user_event_id = evidence.value
          WHERE m.source = 'conversation' AND 'journal-promotion' IN (SELECT value FROM json_each(${tags}))
            AND j.owner IN (SELECT value FROM json_each(${tags}));
        INSERT OR IGNORE INTO memory_session_sources
          SELECT m.id, substr(episode.value, length('episode:scope:session:') + 1)
          FROM memories m, json_each(json_extract(${metadata}, '$.memory.sourceIds')) episode
          WHERE m.source = 'conversation' AND json_extract(${metadata}, '$.memory.kind') = 'procedural'
            AND 'learned-procedure' IN (SELECT value FROM json_each(${tags}))
            AND episode.value GLOB 'episode:scope:session:?*';
      `)
    },
  },
  {
    version: 22,
    description: 'Replay journal projection retirement after session deletion',
    up(db) {
      db.exec(`
        ALTER TABLE memory_journal_sources ADD COLUMN projection_retirement INTEGER NOT NULL DEFAULT 0;
        CREATE INDEX memory_journal_sources_by_session ON memory_journal_sources(session_id, assistant_event_id);
        CREATE INDEX memory_journal_sources_pending_projection
          ON memory_journal_sources(owner, date) WHERE projection_retirement = 1;
        UPDATE memory_journal_sources SET projection_retirement = 1
          WHERE session_id IN (SELECT session_id FROM memory_retired_sessions);
      `)
    },
  },
  {
    version: 23,
    description: 'Resume interrupted owner-file cleanup after semantic memory reset',
    up(db) {
      db.exec(`CREATE TABLE memory_file_resets (
        bucket TEXT PRIMARY KEY, owner TEXT NOT NULL, reset_id TEXT NOT NULL, files TEXT, projection_through INTEGER NOT NULL
      ) WITHOUT ROWID`)
    },
  },
  {
    version: 24,
    description: 'Detach legacy indirect session links from independent user memories',
    up(db) {
      const metadata = "CASE WHEN json_valid(m.metadata) THEN m.metadata ELSE '{}' END"
      const candidates = db.prepare(`SELECT m.id, m.tags FROM memories m
        WHERE m.session_id IS NULL
          AND EXISTS (SELECT 1 FROM memory_session_sources s WHERE s.memory_id = m.id)
          AND json_valid(m.tags)
          AND json_extract(${metadata}, '$.memory.origin') = 'user'
          AND json_extract(${metadata}, '$.memory.status') = 'active'
          AND json_type(${metadata}, '$.memory.sourceIds') = 'array'
          AND json_array_length(${metadata}, '$.memory.sourceIds') = 0`).all() as Array<{ id: string; tags: string }>
      const detach = db.prepare('DELETE FROM memory_session_sources WHERE memory_id = ?')
      for (const { id, tags } of candidates) {
        const decoded: unknown = JSON.parse(tags)
        if (Array.isArray(decoded) && decoded.every(tag => typeof tag === 'string')
          && !memoryResetOwner(decoded).startsWith('scope:session:')) detach.run(id)
      }
    },
  },
  {
    version: 25,
    description: 'Commit automatic document recall once per session and indexed source revision',
    up(db) {
      db.exec(`
        ALTER TABLE memory_documents ADD COLUMN recall_revision TEXT NOT NULL DEFAULT '';
        UPDATE memory_documents SET recall_revision = lower(hex(randomblob(16)));
        CREATE TRIGGER memory_document_recall_revision_insert AFTER INSERT ON memory_documents
        WHEN new.recall_revision = '' BEGIN
          UPDATE memory_documents SET recall_revision = lower(hex(randomblob(16))) WHERE id = new.id;
        END;
        CREATE TRIGGER memory_document_recall_revision_update
        AFTER UPDATE OF title, path, mime_type, source_file_id, tags, content ON memory_documents
        WHEN new.recall_revision IS old.recall_revision AND
          (old.title IS NOT new.title OR old.path IS NOT new.path OR old.mime_type IS NOT new.mime_type
            OR old.source_file_id IS NOT new.source_file_id OR old.tags IS NOT new.tags
            OR old.content IS NOT new.content) BEGIN
          UPDATE memory_documents SET recall_revision = lower(hex(randomblob(16))) WHERE id = new.id;
          UPDATE memories SET memory_revision = lower(hex(randomblob(16))) WHERE document_id = new.id;
        END;
        CREATE TABLE memory_document_recall_commits (
          session_id TEXT NOT NULL, document_id TEXT NOT NULL, source_revision TEXT NOT NULL,
          PRIMARY KEY (session_id, document_id)
        ) WITHOUT ROWID;
        INSERT OR IGNORE INTO memory_document_recall_commits
          SELECT m.session_id, link.document_id, doc.recall_revision
          FROM memory_document_recall_sources link
          JOIN memories m ON m.id = link.memory_id
          JOIN memory_documents doc ON doc.id = link.document_id
          WHERE m.session_id IS NOT NULL
            AND NOT EXISTS (SELECT 1 FROM memory_retired_sessions r WHERE r.session_id = m.session_id);
      `)
    },
  },
  {
    version: 26,
    description: 'Bind manual merge previews to the source revisions and reviewed text',
    up(db) {
      db.exec(`
        CREATE TABLE memory_merge_previews (
          id TEXT PRIMARY KEY, session_id TEXT NOT NULL, fingerprint TEXT NOT NULL, expires_at INTEGER NOT NULL
        ) WITHOUT ROWID;
        CREATE INDEX memory_merge_previews_by_expiry ON memory_merge_previews(expires_at);
        CREATE INDEX memory_merge_previews_by_session ON memory_merge_previews(session_id);
      `)
    },
  },
  {
    version: 27,
    description: 'Distinguish mistaken memory identity retirement from revocation of supporting facts',
    up(db) {
      const columns = db.pragma('table_info(memory_retractions)') as Array<{ name: string }>
      if (!columns.some(column => column.name === 'blocks_relearning')) {
        db.exec('ALTER TABLE memory_retractions ADD COLUMN blocks_relearning INTEGER NOT NULL DEFAULT 1')
      }
      db.exec('DROP TRIGGER memory_projection_update; DROP TRIGGER memory_projection_delete;')
      createMemoryProjectionTriggers(db, true, true)
    },
  },
  {
    version: 28,
    description: 'Replay journal retirements that shared an event marker',
    up(db) {
      db.exec(`UPDATE memory_journal_sources AS source SET projection_retirement = 1
        WHERE source.projection_retirement = 2 AND EXISTS (
          SELECT 1 FROM memory_journal_sources AS sibling
          WHERE sibling.owner = source.owner AND sibling.date = source.date
            AND sibling.assistant_event_id = source.assistant_event_id
            AND sibling.session_id != source.session_id AND sibling.projection_retirement != 0
        )`)
    },
  },
  {
    version: 29,
    description: 'Index deterministic recent memory ordering by creation and update',
    up(db) {
      db.exec(`
        DROP INDEX IF EXISTS idx_memories_created_at;
        CREATE INDEX idx_memories_created_at ON memories(created_at DESC, id DESC);
        CREATE INDEX idx_memories_updated_at ON memories(updated_at DESC, created_at DESC, id DESC);
      `)
    },
  },
  {
    version: 30,
    description: 'Bind derived memories to observed source revisions',
    up(db) {
      db.exec(`
        CREATE TABLE IF NOT EXISTS memory_source_revisions (
          memory_id TEXT NOT NULL,
          source_id TEXT NOT NULL,
          source_revision TEXT NOT NULL,
          invalidated INTEGER NOT NULL DEFAULT 0,
          PRIMARY KEY(memory_id, source_id)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS memory_source_revisions_by_source ON memory_source_revisions(source_id);
        CREATE TRIGGER IF NOT EXISTS memory_source_revisions_delete AFTER DELETE ON memories BEGIN
          UPDATE memory_source_revisions SET invalidated = 1 WHERE source_id = old.id;
          DELETE FROM memory_source_revisions WHERE memory_id = old.id;
        END;
        CREATE TRIGGER IF NOT EXISTS memory_source_revisions_update AFTER UPDATE OF metadata ON memories
        WHEN old.metadata IS NOT new.metadata BEGIN
          DELETE FROM memory_source_revisions WHERE memory_id = new.id
            AND (json_extract(CASE WHEN json_valid(new.metadata) THEN new.metadata ELSE '{}' END, '$.memory.origin') IS 'user'
              OR NOT EXISTS (SELECT 1 FROM json_each(json_extract(CASE WHEN json_valid(new.metadata) THEN new.metadata ELSE '{}' END, '$.memory.sourceIds'))
                WHERE value = source_id));
        END;
        CREATE TRIGGER IF NOT EXISTS memory_source_revisions_invalidate
        AFTER UPDATE OF content, source, tags, metadata, session_id, document_id ON memories
        WHEN old.content IS NOT new.content OR old.source IS NOT new.source
          OR old.metadata IS NOT new.metadata OR old.session_id IS NOT new.session_id OR old.document_id IS NOT new.document_id
          OR (old.tags IS NOT new.tags AND EXISTS (
            SELECT 1 FROM json_each(CASE WHEN json_valid(new.tags) THEN new.tags ELSE '[]' END)
            WHERE lower(value) = 'superseded' OR lower(value) LIKE 'superseded-by:%'
          ))
        BEGIN
          UPDATE memory_source_revisions SET invalidated = 1 WHERE source_id = old.id;
        END;
      `)
    },
  },
]

export function runMigrations(db: SqliteDatabase): { from: number; to: number; applied: string[] } {
  const readVersion = () => Number(db.pragma('user_version', { simple: true }) ?? 0)
  const from = readVersion()
  let version = from
  const applied: string[] = []
  const apply = db.transaction((migration: Migration) => {
    const storedVersion = readVersion()
    if (migration.version <= storedVersion) return { version: storedVersion, committed: false }
    migration.up(db)
    db.pragma(`user_version = ${migration.version}`)
    return { version: migration.version, committed: true }
  })

  for (const migration of MIGRATIONS) {
    if (migration.version <= version) continue
    const result = apply.immediate(migration)
    version = result.version
    if (result.committed) applied.push(`v${migration.version}: ${migration.description}`)
  }

  return { from, to: version, applied }
}
