//! SQLite WAL metadata store for job leases, step transitions, peer health, audit logs,
//! and shared-memory lease tracking.
//!
//! **Invariant:** Bulk tensor payloads and model weights are NEVER stored in SQLite.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned by [`StateStore`].
#[derive(Debug, Error)]
pub enum StateError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("I/O error creating database directory {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("state store mutex poisoned")]
    Poisoned,
}

/// Lifecycle state of a training step lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseStatus {
    Pending,
    Active,
    Committed,
    Aborted,
}

impl LeaseStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Active => "active",
            Self::Committed => "committed",
            Self::Aborted => "aborted",
        }
    }
}

/// Metadata record for a job step lease.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobLeaseRecord {
    pub job_id: String,
    pub epoch: u64,
    pub step: u64,
    pub owner_pid: u32,
    pub status: String,
    pub started_ms: u64,
    pub updated_ms: u64,
}

/// Metadata record for a shared-memory allocation used for crash recovery / orphan cleanup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShmLeaseRecord {
    pub lease_id: u64,
    pub shm_name: String,
    pub byte_len: u64,
    pub owner_pid: u32,
    pub job_id: String,
    pub step: u64,
    pub status: String,
}

/// Metadata record summarizing a peer's health (anonymized by cryptographic PeerId).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerHealthRecord {
    pub peer_id: String,
    pub tier: String,
    pub score: f64,
    pub last_seen_ms: u64,
    pub failed_hashes: u64,
    pub missed_heartbeats: u64,
    pub banned: bool,
    pub ban_reason: Option<String>,
}

/// Security or operational audit log row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditLogRecord {
    pub id: i64,
    pub peer_id: String,
    pub event_kind: String,
    pub detail: String,
    pub evidence_digest_hex: Option<String>,
    pub created_ms: u64,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Thread-safe handle to a SQLite database configured in WAL mode.
#[derive(Clone)]
pub struct StateStore {
    conn: Arc<Mutex<Connection>>,
}

impl std::fmt::Debug for StateStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StateStore").finish_non_exhaustive()
    }
}

impl StateStore {
    /// Opens or creates a SQLite WAL database at `path` and runs idempotent migrations.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StateError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|source| StateError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }

        let conn = Connection::open(path)?;
        Self::init_connection(conn)
    }

    /// Opens an in-memory SQLite store (useful for fast unit tests).
    pub fn open_in_memory() -> Result<Self, StateError> {
        let conn = Connection::open_in_memory()?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self, StateError> {
        // WAL mode ensures atomic crash recovery across SIGKILL while allowing concurrent readers.
        let _: String = conn.query_row("PRAGMA journal_mode = WAL;", [], |row| row.get(0))?;
        conn.pragma_update(None, "synchronous", "FULL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.pragma_update(None, "busy_timeout", 5000)?;

        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS job_leases (
                job_id      TEXT    NOT NULL,
                epoch       INTEGER NOT NULL,
                step        INTEGER NOT NULL,
                owner_pid   INTEGER NOT NULL,
                status      TEXT    NOT NULL,
                started_ms  INTEGER NOT NULL,
                updated_ms  INTEGER NOT NULL,
                PRIMARY KEY (job_id, epoch, step)
            );

            CREATE TABLE IF NOT EXISTS step_transitions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id      TEXT    NOT NULL,
                epoch       INTEGER NOT NULL,
                step        INTEGER NOT NULL,
                from_state  TEXT    NOT NULL,
                to_state    TEXT    NOT NULL,
                loss        REAL,
                duration_ms REAL,
                created_ms  INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS peer_health (
                peer_id           TEXT    PRIMARY KEY,
                tier              TEXT    NOT NULL,
                score             REAL    NOT NULL,
                last_seen_ms      INTEGER NOT NULL,
                failed_hashes     INTEGER NOT NULL DEFAULT 0,
                missed_heartbeats INTEGER NOT NULL DEFAULT 0,
                banned            INTEGER NOT NULL DEFAULT 0,
                ban_reason        TEXT
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                peer_id             TEXT    NOT NULL,
                event_kind          TEXT    NOT NULL,
                detail              TEXT    NOT NULL,
                evidence_digest_hex TEXT,
                created_ms          INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS shm_leases (
                lease_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                shm_name    TEXT    NOT NULL UNIQUE,
                byte_len    INTEGER NOT NULL,
                owner_pid   INTEGER NOT NULL,
                job_id      TEXT    NOT NULL,
                step        INTEGER NOT NULL,
                status      TEXT    NOT NULL,
                created_ms  INTEGER NOT NULL,
                updated_ms  INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_shm_leases_status ON shm_leases(status);
            CREATE INDEX IF NOT EXISTS idx_job_leases_status ON job_leases(status);
            ",
        )?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Returns the active SQLite `journal_mode` string (e.g., `"wal"`).
    pub fn journal_mode(&self) -> Result<String, StateError> {
        let conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        let mode: String = conn.query_row("PRAGMA journal_mode;", [], |row| row.get(0))?;
        Ok(mode)
    }

    /// Atomically creates or transitions a step lease to `active` and logs the transition.
    pub fn begin_step_lease(
        &self,
        job_id: &str,
        epoch: u64,
        step: u64,
        owner_pid: u32,
    ) -> Result<(), StateError> {
        let mut conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        let tx = conn.transaction()?;
        let ts = now_ms() as i64;
        tx.execute(
            "INSERT INTO job_leases (job_id, epoch, step, owner_pid, status, started_ms, updated_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6)
             ON CONFLICT(job_id, epoch, step) DO UPDATE SET
                 owner_pid = excluded.owner_pid,
                 status = excluded.status,
                 updated_ms = excluded.updated_ms",
            params![
                job_id,
                epoch as i64,
                step as i64,
                owner_pid as i64,
                LeaseStatus::Active.as_str(),
                ts
            ],
        )?;
        tx.execute(
            "INSERT INTO step_transitions (job_id, epoch, step, from_state, to_state, created_ms)
             VALUES (?1, ?2, ?3, 'pending', 'active', ?4)",
            params![job_id, epoch as i64, step as i64, ts],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Atomically commits a completed step lease with loss and duration metadata.
    pub fn commit_step_lease(
        &self,
        job_id: &str,
        epoch: u64,
        step: u64,
        loss: f64,
        duration_ms: f64,
    ) -> Result<(), StateError> {
        let mut conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        let tx = conn.transaction()?;
        let ts = now_ms() as i64;
        tx.execute(
            "UPDATE job_leases SET status = ?4, updated_ms = ?5
             WHERE job_id = ?1 AND epoch = ?2 AND step = ?3",
            params![
                job_id,
                epoch as i64,
                step as i64,
                LeaseStatus::Committed.as_str(),
                ts
            ],
        )?;
        tx.execute(
            "INSERT INTO step_transitions (job_id, epoch, step, from_state, to_state, loss, duration_ms, created_ms)
             VALUES (?1, ?2, ?3, 'active', 'committed', ?4, ?5, ?6)",
            params![job_id, epoch as i64, step as i64, loss, duration_ms, ts],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Atomically marks an active step lease owned by a crashed/dead PID as `aborted`.
    /// Returns the number of recovered leases.
    pub fn recover_stale_leases<F>(
        &self,
        mut is_pid_alive: F,
    ) -> Result<Vec<JobLeaseRecord>, StateError>
    where
        F: FnMut(u32) -> bool,
    {
        let mut conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        let tx = conn.transaction()?;
        let active: Vec<JobLeaseRecord> = {
            let mut stmt = tx.prepare(
                "SELECT job_id, epoch, step, owner_pid, status, started_ms, updated_ms
                 FROM job_leases WHERE status = 'active'",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok(JobLeaseRecord {
                    job_id: row.get(0)?,
                    epoch: row.get::<_, i64>(1)? as u64,
                    step: row.get::<_, i64>(2)? as u64,
                    owner_pid: row.get::<_, i64>(3)? as u32,
                    status: row.get(4)?,
                    started_ms: row.get::<_, i64>(5)? as u64,
                    updated_ms: row.get::<_, i64>(6)? as u64,
                })
            })?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            out
        };

        let ts = now_ms() as i64;
        let mut recovered = Vec::new();
        for mut rec in active {
            if !is_pid_alive(rec.owner_pid) {
                tx.execute(
                    "UPDATE job_leases SET status = 'aborted', updated_ms = ?4
                     WHERE job_id = ?1 AND epoch = ?2 AND step = ?3",
                    params![rec.job_id, rec.epoch as i64, rec.step as i64, ts],
                )?;
                tx.execute(
                    "INSERT INTO step_transitions (job_id, epoch, step, from_state, to_state, created_ms)
                     VALUES (?1, ?2, ?3, 'active', 'aborted', ?4)",
                    params![rec.job_id, rec.epoch as i64, rec.step as i64, ts],
                )?;
                rec.status = LeaseStatus::Aborted.as_str().to_string();
                rec.updated_ms = ts as u64;
                recovered.push(rec);
            }
        }
        tx.commit()?;
        Ok(recovered)
    }

    /// Reads a specific job step lease, if present.
    pub fn get_step_lease(
        &self,
        job_id: &str,
        epoch: u64,
        step: u64,
    ) -> Result<Option<JobLeaseRecord>, StateError> {
        let conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        let mut stmt = conn.prepare(
            "SELECT job_id, epoch, step, owner_pid, status, started_ms, updated_ms
             FROM job_leases WHERE job_id = ?1 AND epoch = ?2 AND step = ?3",
        )?;
        let mut rows = stmt.query(params![job_id, epoch as i64, step as i64])?;
        if let Some(row) = rows.next()? {
            Ok(Some(JobLeaseRecord {
                job_id: row.get(0)?,
                epoch: row.get::<_, i64>(1)? as u64,
                step: row.get::<_, i64>(2)? as u64,
                owner_pid: row.get::<_, i64>(3)? as u32,
                status: row.get(4)?,
                started_ms: row.get::<_, i64>(5)? as u64,
                updated_ms: row.get::<_, i64>(6)? as u64,
            }))
        } else {
            Ok(None)
        }
    }

    /// Records a newly allocated shared-memory segment lease and returns its monotonic ID.
    pub fn record_shm_lease(
        &self,
        shm_name: &str,
        byte_len: u64,
        owner_pid: u32,
        job_id: &str,
        step: u64,
    ) -> Result<u64, StateError> {
        let conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        let ts = now_ms() as i64;
        conn.execute(
            "INSERT INTO shm_leases (shm_name, byte_len, owner_pid, job_id, step, status, created_ms, updated_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, 'active', ?6, ?6)",
            params![shm_name, byte_len as i64, owner_pid as i64, job_id, step as i64, ts],
        )?;
        Ok(conn.last_insert_rowid() as u64)
    }

    /// Marks an SHM lease as cleanly released after handoff/unmap.
    pub fn release_shm_lease(&self, lease_id: u64) -> Result<(), StateError> {
        self.set_shm_status(lease_id, "released")
    }

    /// Marks an orphaned SHM lease as reaped during crash recovery.
    pub fn mark_shm_reaped(&self, lease_id: u64) -> Result<(), StateError> {
        self.set_shm_status(lease_id, "reaped")
    }

    fn set_shm_status(&self, lease_id: u64, status: &str) -> Result<(), StateError> {
        let conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        let ts = now_ms() as i64;
        conn.execute(
            "UPDATE shm_leases SET status = ?2, updated_ms = ?3 WHERE lease_id = ?1",
            params![lease_id as i64, status, ts],
        )?;
        Ok(())
    }

    /// Lists all SHM leases currently marked `active`.
    pub fn active_shm_leases(&self) -> Result<Vec<ShmLeaseRecord>, StateError> {
        let conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        let mut stmt = conn.prepare(
            "SELECT lease_id, shm_name, byte_len, owner_pid, job_id, step, status
             FROM shm_leases WHERE status = 'active'",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(ShmLeaseRecord {
                lease_id: row.get::<_, i64>(0)? as u64,
                shm_name: row.get(1)?,
                byte_len: row.get::<_, i64>(2)? as u64,
                owner_pid: row.get::<_, i64>(3)? as u32,
                job_id: row.get(4)?,
                step: row.get::<_, i64>(5)? as u64,
                status: row.get(6)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Inserts or updates a peer health record.
    pub fn upsert_peer_health(&self, rec: &PeerHealthRecord) -> Result<(), StateError> {
        let conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        conn.execute(
            "INSERT INTO peer_health (peer_id, tier, score, last_seen_ms, failed_hashes, missed_heartbeats, banned, ban_reason)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(peer_id) DO UPDATE SET
                 tier = excluded.tier,
                 score = excluded.score,
                 last_seen_ms = excluded.last_seen_ms,
                 failed_hashes = excluded.failed_hashes,
                 missed_heartbeats = excluded.missed_heartbeats,
                 banned = excluded.banned,
                 ban_reason = excluded.ban_reason",
            params![
                rec.peer_id,
                rec.tier,
                rec.score,
                rec.last_seen_ms as i64,
                rec.failed_hashes as i64,
                rec.missed_heartbeats as i64,
                i32::from(rec.banned),
                rec.ban_reason
            ],
        )?;
        Ok(())
    }

    /// Returns all peer health rows ordered by score descending.
    pub fn list_peer_health(&self) -> Result<Vec<PeerHealthRecord>, StateError> {
        let conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        let mut stmt = conn.prepare(
            "SELECT peer_id, tier, score, last_seen_ms, failed_hashes, missed_heartbeats, banned, ban_reason
             FROM peer_health ORDER BY score DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(PeerHealthRecord {
                peer_id: row.get(0)?,
                tier: row.get(1)?,
                score: row.get(2)?,
                last_seen_ms: row.get::<_, i64>(3)? as u64,
                failed_hashes: row.get::<_, i64>(4)? as u64,
                missed_heartbeats: row.get::<_, i64>(5)? as u64,
                banned: row.get::<_, i32>(6)? != 0,
                ban_reason: row.get(7)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Appends an immutable audit event row.
    pub fn record_audit_event(
        &self,
        peer_id: &str,
        event_kind: &str,
        detail: &str,
        evidence_digest_hex: Option<&str>,
    ) -> Result<i64, StateError> {
        let conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        let ts = now_ms() as i64;
        conn.execute(
            "INSERT INTO audit_log (peer_id, event_kind, detail, evidence_digest_hex, created_ms)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![peer_id, event_kind, detail, evidence_digest_hex, ts],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// Lists up to `limit` most recent audit events.
    pub fn list_audit_events(&self, limit: usize) -> Result<Vec<AuditLogRecord>, StateError> {
        let conn = self.conn.lock().map_err(|_| StateError::Poisoned)?;
        let mut stmt = conn.prepare(
            "SELECT id, peer_id, event_kind, detail, evidence_digest_hex, created_ms
             FROM audit_log ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok(AuditLogRecord {
                id: row.get(0)?,
                peer_id: row.get(1)?,
                event_kind: row.get(2)?,
                detail: row.get(3)?,
                evidence_digest_hex: row.get(4)?,
                created_ms: row.get::<_, i64>(5)? as u64,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wal_mode_leases_recovery_and_audit_work() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("meta.sqlite");
        let store = StateStore::open(&db_path).unwrap();
        assert_eq!(store.journal_mode().unwrap().to_lowercase(), "wal");

        store.begin_step_lease("job-1", 1, 10, 99999).unwrap();
        store
            .begin_step_lease("job-1", 1, 11, std::process::id())
            .unwrap();
        store.commit_step_lease("job-1", 1, 11, 1.23, 45.6).unwrap();

        let lease_id = store
            .record_shm_lease("/nn_dead_abc", 4096, 99999, "job-1", 10)
            .unwrap();
        assert_eq!(store.active_shm_leases().unwrap().len(), 1);

        let recovered = store
            .recover_stale_leases(|pid| pid == std::process::id())
            .unwrap();
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].step, 10);
        assert_eq!(recovered[0].status, "aborted");

        store.mark_shm_reaped(lease_id).unwrap();
        assert!(store.active_shm_leases().unwrap().is_empty());

        store
            .record_audit_event("12D3KooWTest", "slashing", "cosine=-0.9", Some("deadbeef"))
            .unwrap();
        let events = store.list_audit_events(10).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_kind, "slashing");
    }
}
