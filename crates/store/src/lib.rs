//! SQLite knowledge base: videos, their shots, events and per-second
//! timeline, with full-text search over the descriptions.
//!
//! Every operation opens its own connection, so a [`Store`] can be shared
//! freely between threads without locking.

mod investigations;
mod schema;
mod search;
mod usage;

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use vit_core::{Entity, Lighting, SecondRecord, Shot};

pub use investigations::{Chart, ChartBar, ChartPanel, Investigation, ResultTable};
pub use search::match_query;
pub use usage::{UsageEntry, UsageKind, VideoUsage};

/// Errors from the knowledge base.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("database error: {0}")]
    Database(#[from] rusqlite::Error),
    #[error("stored data is not valid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("video {0} not found")]
    NotFound(String),
}

/// Processing state of a video.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Queued,
    Processing,
    Done,
    Failed,
}

impl Status {
    fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Processing => "processing",
            Self::Done => "done",
            Self::Failed => "failed",
        }
    }

    fn parse(text: &str) -> Self {
        match text {
            "processing" => Self::Processing,
            "done" => Self::Done,
            "failed" => Self::Failed,
            _ => Self::Queued,
        }
    }
}

/// A video known to the knowledge base.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Video {
    pub id: String,
    pub name: String,
    pub path: String,
    pub status: Status,
    /// Human-readable current step, or the final summary line.
    pub stage: String,
    pub error: Option<String>,
    pub duration: Option<f64>,
    pub created_at: i64,
    /// Picture size in pixels, known once the video has been processed.
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// What the describing model was shown: `frames`, `details`, `event-clips` or `whole-video`.
    pub mode: Option<String>,
}

/// An event as stored: its span, the model's summary and what changed in the scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredEvent {
    pub index: usize,
    pub shot: usize,
    pub t_start: f64,
    pub t_end: f64,
    pub summary: String,
    pub environment: String,
    pub lighting: Lighting,
    pub camera_name: Option<String>,
    pub left_behind: Vec<String>,
    pub removed: Vec<String>,
    /// The people, vehicles and animals of the event with their details; empty for videos
    /// processed without the details mode.
    #[serde(default)]
    pub entities: Vec<Entity>,
}

impl StoredEvent {
    /// One line of text for each entity of the event, as stored in the actors of its seconds.
    #[must_use]
    pub fn entity_labels(&self) -> Vec<String> {
        self.entities.iter().map(Entity::label).collect()
    }
}

/// One timeline row with the gate's verdict.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TimelineRow {
    #[serde(flatten)]
    pub record: SecondRecord,
    /// True if the second was part of a described event.
    pub active: bool,
}

/// Everything produced by processing one video.
#[derive(Debug, Clone, PartialEq)]
pub struct Timeline<'a> {
    /// Picture width and height in pixels.
    pub size: (u32, u32),
    /// What the describing model was shown, e.g. `frames`.
    pub mode: &'a str,
    pub shots: &'a [Shot],
    pub events: &'a [StoredEvent],
    pub rows: &'a [TimelineRow],
}

/// Handle to the knowledge base file.
#[derive(Debug, Clone)]
pub struct Store {
    path: PathBuf,
}

/// SQLite integers are signed 64-bit; indices here are far below that limit.
fn sql_index(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn now_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| i64::try_from(elapsed.as_secs()).ok())
        .unwrap_or(0)
}

fn video_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Video> {
    Ok(Video {
        id: row.get(0)?,
        name: row.get(1)?,
        path: row.get(2)?,
        status: Status::parse(&row.get::<_, String>(3)?),
        stage: row.get(4)?,
        error: row.get(5)?,
        duration: row.get(6)?,
        created_at: row.get(7)?,
        width: row.get(8)?,
        height: row.get(9)?,
        mode: row.get(10)?,
    })
}

const ROW_COLUMNS: &str = "s.second, s.shot, s.t_start, s.t_end, s.active, s.model, s.frames, s.description";
const VIDEO_COLUMNS: &str = "id, name, path, status, stage, error, duration, created_at, width, height, mode";

/// Adds the columns that databases created by earlier versions lack.
fn add_missing_video_columns(connection: &Connection) -> Result<(), StoreError> {
    for (name, kind) in [("width", "INTEGER"), ("height", "INTEGER"), ("mode", "TEXT")] {
        let present: bool = connection.query_row(
            "SELECT EXISTS (SELECT 1 FROM pragma_table_info('videos') WHERE name = ?1)",
            [name],
            |row| row.get(0),
        )?;
        if !present {
            connection.execute_batch(&format!("ALTER TABLE videos ADD COLUMN {name} {kind};"))?;
        }
    }
    Ok(())
}

impl Store {
    /// Opens the knowledge base, creating the file and tables if needed.
    ///
    /// # Errors
    /// Returns [`StoreError::Database`] if the file cannot be opened or migrated.
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        let store = Self { path: path.to_owned() };
        let connection = store.connect()?;
        // WAL is a property of the database file, so it only needs setting once.
        connection.pragma_update(None, "journal_mode", "WAL")?;
        connection.execute_batch(schema::SCHEMA)?;
        add_missing_video_columns(&connection)?;
        drop(connection);
        store.seed_investigations()?;
        Ok(store)
    }

    fn connect(&self) -> Result<Connection, StoreError> {
        let connection = Connection::open(&self.path)?;
        connection.pragma_update(None, "foreign_keys", "ON")?;
        connection.busy_timeout(std::time::Duration::from_secs(10))?;
        Ok(connection)
    }

    /// Reads a saved setting, e.g. the model chosen for answering questions.
    ///
    /// # Errors
    /// Returns [`StoreError::Database`] on failure.
    pub fn setting(&self, key: &str) -> Result<Option<String>, StoreError> {
        Ok(self
            .connect()?
            .query_row("SELECT value FROM settings WHERE key = ?1", [key], |row| row.get(0))
            .optional()?)
    }

    /// Saves a setting, replacing any earlier value.
    ///
    /// # Errors
    /// Returns [`StoreError::Database`] on failure.
    pub fn set_setting(&self, key: &str, value: &str) -> Result<(), StoreError> {
        self.connect()?.execute(
            "INSERT INTO settings (key, value) VALUES (?1, ?2) \
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    /// Registers a new video in the queued state.
    ///
    /// # Errors
    /// Returns [`StoreError::Database`] on failure, including a duplicate id.
    pub fn insert_video(&self, id: &str, name: &str, path: &str) -> Result<(), StoreError> {
        self.connect()?.execute(
            "INSERT INTO videos (id, name, path, status, stage, created_at) VALUES (?1, ?2, ?3, ?4, '', ?5)",
            params![id, name, path, Status::Queued.as_str(), now_seconds()],
        )?;
        Ok(())
    }

    /// Updates a video's processing state.
    ///
    /// # Errors
    /// Returns [`StoreError::NotFound`] if the video does not exist.
    pub fn set_status(
        &self,
        id: &str,
        status: Status,
        stage: &str,
        error: Option<&str>,
    ) -> Result<(), StoreError> {
        let changed = self.connect()?.execute(
            "UPDATE videos SET status = ?2, stage = ?3, error = ?4 WHERE id = ?1",
            params![id, status.as_str(), stage, error],
        )?;
        if changed == 0 { Err(StoreError::NotFound(id.to_owned())) } else { Ok(()) }
    }

    /// Marks videos left in progress by a previous run as failed.
    ///
    /// # Errors
    /// Returns [`StoreError::Database`] on failure.
    pub fn fail_interrupted(&self) -> Result<usize, StoreError> {
        Ok(self.connect()?.execute(
            "UPDATE videos SET status = ?1, error = 'interrupted by a restart' WHERE status IN (?2, ?3)",
            params![Status::Failed.as_str(), Status::Queued.as_str(), Status::Processing.as_str()],
        )?)
    }

    /// Lists all videos, newest first.
    ///
    /// # Errors
    /// Returns [`StoreError::Database`] on failure.
    pub fn videos(&self) -> Result<Vec<Video>, StoreError> {
        let connection = self.connect()?;
        let mut statement = connection
            .prepare(&format!("SELECT {VIDEO_COLUMNS} FROM videos ORDER BY created_at DESC, id DESC"))?;
        let rows = statement.query_map([], video_from_row)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Fetches one video.
    ///
    /// # Errors
    /// Returns [`StoreError::NotFound`] if the video does not exist.
    pub fn video(&self, id: &str) -> Result<Video, StoreError> {
        self.connect()?
            .query_row(&format!("SELECT {VIDEO_COLUMNS} FROM videos WHERE id = ?1"), [id], video_from_row)
            .optional()?
            .ok_or_else(|| StoreError::NotFound(id.to_owned()))
    }

    /// Replaces a video's stored timeline in one transaction.
    ///
    /// # Errors
    /// Returns [`StoreError::NotFound`] if the video does not exist.
    pub fn save_timeline(&self, id: &str, duration: f64, timeline: &Timeline<'_>) -> Result<(), StoreError> {
        let mut connection = self.connect()?;
        let transaction = connection.transaction()?;
        let updated = transaction.execute(
            "UPDATE videos SET duration = ?2, width = ?3, height = ?4, mode = ?5 WHERE id = ?1",
            params![id, duration, timeline.size.0, timeline.size.1, timeline.mode],
        )?;
        if updated == 0 {
            return Err(StoreError::NotFound(id.to_owned()));
        }
        for table in ["shots", "events", "seconds", "seconds_fts"] {
            transaction.execute(&format!("DELETE FROM {table} WHERE video_id = ?1"), [id])?;
        }
        for shot in timeline.shots {
            transaction.execute(
                "INSERT INTO shots (video_id, idx, t_start, t_end) VALUES (?1, ?2, ?3, ?4)",
                params![id, sql_index(shot.index), shot.start, shot.end],
            )?;
        }
        for event in timeline.events {
            transaction.execute(
                "INSERT INTO events (video_id, idx, shot, t_start, t_end, body) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![id, sql_index(event.index), sql_index(event.shot), event.t_start, event.t_end, serde_json::to_string(event)?],
            )?;
        }
        {
            let mut insert_row = transaction.prepare(
                "INSERT INTO seconds (video_id, position, second, shot, t_start, t_end, active, model, frames, \
                 description) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )?;
            let mut insert_text = transaction
                .prepare("INSERT INTO seconds_fts (video_id, position, body) VALUES (?1, ?2, ?3)")?;
            for (position, row) in timeline.rows.iter().enumerate() {
                let position = sql_index(position);
                let record = &row.record;
                insert_row.execute(params![
                    id,
                    position,
                    record.second,
                    sql_index(record.shot),
                    record.t_start,
                    record.t_end,
                    row.active,
                    record.model,
                    serde_json::to_string(&record.frames)?,
                    serde_json::to_string(&record.description)?
                ])?;
                insert_text.execute(params![id, position, search::searchable_text(&record.description)])?;
            }
        }
        transaction.commit()?;
        Ok(())
    }

    /// Returns a video's timeline in time order.
    ///
    /// # Errors
    /// Returns [`StoreError`] on a database failure or corrupt stored JSON.
    pub fn timeline(&self, id: &str) -> Result<Vec<TimelineRow>, StoreError> {
        self.rows(
            &format!("SELECT {ROW_COLUMNS} FROM seconds s WHERE s.video_id = ?1 ORDER BY s.position"),
            [id],
        )
    }

    /// Returns a video's events in time order.
    ///
    /// # Errors
    /// Returns [`StoreError`] on a database failure or corrupt stored JSON.
    pub fn events(&self, id: &str) -> Result<Vec<StoredEvent>, StoreError> {
        let connection = self.connect()?;
        let mut statement = connection.prepare("SELECT body FROM events WHERE video_id = ?1 ORDER BY idx")?;
        let mut found = statement.query([id])?;
        let mut events = Vec::new();
        while let Some(row) = found.next()? {
            events.push(serde_json::from_str(&row.get::<_, String>(0)?)?);
        }
        Ok(events)
    }

    /// Full-text search over a video's descriptions, best matches first.
    ///
    /// Words of the question are matched individually, so a question in plain
    /// language works. Returns the matching rows' indices into [`Store::timeline`],
    /// or nothing when the question has no usable words.
    ///
    /// # Errors
    /// Returns [`StoreError`] on a database failure.
    pub fn search(&self, id: &str, question: &str, limit: usize) -> Result<Vec<usize>, StoreError> {
        let Some(query) = match_query(question) else { return Ok(Vec::new()) };
        let connection = self.connect()?;
        let mut statement = connection.prepare(
            "SELECT position FROM seconds_fts WHERE video_id = ?1 AND seconds_fts MATCH ?2 \
             ORDER BY rank LIMIT ?3",
        )?;
        let positions = statement
            .query_map(params![id, query, sql_index(limit)], |row| row.get::<_, i64>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(positions.into_iter().filter_map(|position| usize::try_from(position).ok()).collect())
    }

    /// Runs a query selecting `ROW_COLUMNS` and returns its rows in query order.
    fn rows(&self, sql: &str, arguments: impl rusqlite::Params) -> Result<Vec<TimelineRow>, StoreError> {
        let connection = self.connect()?;
        let mut statement = connection.prepare(sql)?;
        let mut found = statement.query(arguments)?;
        let mut rows = Vec::new();
        while let Some(row) = found.next()? {
            let record = SecondRecord {
                second: row.get(0)?,
                shot: usize::try_from(row.get::<_, i64>(1)?).unwrap_or(0),
                t_start: row.get(2)?,
                t_end: row.get(3)?,
                frames: serde_json::from_str(&row.get::<_, String>(6)?)?,
                model: row.get(5)?,
                description: serde_json::from_str(&row.get::<_, String>(7)?)?,
            };
            rows.push(TimelineRow { record, active: row.get(4)? });
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use vit_core::SecondDescription;

    use super::*;

    fn row(second: u32, caption: &str, active: bool) -> TimelineRow {
        TimelineRow {
            record: SecondRecord {
                second,
                shot: 0,
                t_start: f64::from(second),
                t_end: f64::from(second + 1),
                frames: vec![format!("f_{second}.jpg")],
                model: "m".to_owned(),
                description: SecondDescription {
                    caption: caption.to_owned(),
                    objects: vec!["utility cabinet".to_owned()],
                    environment: "A paved yard.".to_owned(),
                    lighting: Lighting::Day,
                    ..SecondDescription::default()
                },
            },
            active,
        }
    }

    fn event() -> StoredEvent {
        StoredEvent {
            index: 0,
            shot: 0,
            t_start: 1.0,
            t_end: 3.0,
            summary: "A person leaves a mattress.".to_owned(),
            environment: "A paved yard.".to_owned(),
            lighting: Lighting::Day,
            camera_name: None,
            left_behind: vec!["mattress".to_owned()],
            removed: Vec::new(),
            entities: Vec::new(),
        }
    }

    fn store() -> (tempfile::TempDir, Store) {
        let dir = tempfile::tempdir().expect("invariant: temp dir is creatable");
        let store = Store::open(&dir.path().join("kb.sqlite")).expect("invariant: fresh database opens");
        (dir, store)
    }

    #[test]
    fn video_lifecycle_and_missing_ids() {
        let (_dir, store) = store();
        store.insert_video("v1", "clip.mp4", "/tmp/clip.mp4").expect("insert");
        assert_eq!(store.video("v1").expect("exists").status, Status::Queued);
        store.set_status("v1", Status::Failed, "detecting", Some("boom")).expect("update");
        let video = store.video("v1").expect("exists");
        assert_eq!((video.status, video.error.as_deref()), (Status::Failed, Some("boom")));
        assert!(matches!(store.video("nope"), Err(StoreError::NotFound(_))));
        assert!(matches!(store.set_status("nope", Status::Done, "", None), Err(StoreError::NotFound(_))));
        assert!(store.insert_video("v1", "again", "/tmp/x").is_err());
    }

    #[test]
    fn timeline_round_trips_and_is_replaced_on_save() {
        let (_dir, store) = store();
        store.insert_video("v1", "clip.mp4", "/tmp/clip.mp4").expect("insert");
        let shots = [Shot { index: 0, start: 0.0, end: 3.0 }];
        let rows = [row(0, "Empty yard.", false), row(1, "A person carries a mattress.", true)];
        let events = [event()];
        store
            .save_timeline(
                "v1",
                3.0,
                &Timeline { size: (1920, 1080), mode: "frames", shots: &shots, events: &events, rows: &rows },
            )
            .expect("save");
        assert_eq!(store.timeline("v1").expect("read"), rows.to_vec());
        assert_eq!(store.events("v1").expect("read"), events.to_vec());
        assert_eq!(store.video("v1").expect("exists").duration, Some(3.0));
        store
            .save_timeline(
                "v1",
                3.0,
                &Timeline {
                    size: (1920, 1080),
                    mode: "frames",
                    shots: &shots,
                    events: &[],
                    rows: &rows[..1],
                },
            )
            .expect("save");
        assert_eq!(store.timeline("v1").expect("read").len(), 1);
        assert!(store.events("v1").expect("read").is_empty());
    }

    #[test]
    fn search_finds_rows_by_question_words_and_ignores_other_videos() {
        let (_dir, store) = store();
        store.insert_video("v1", "a", "/a").expect("insert");
        store.insert_video("v2", "b", "/b").expect("insert");
        let shots = [Shot { index: 0, start: 0.0, end: 3.0 }];
        let rows = [row(0, "Empty yard.", false), row(1, "A person carries a mattress.", true)];
        store
            .save_timeline(
                "v1",
                3.0,
                &Timeline { size: (1920, 1080), mode: "frames", shots: &shots, events: &[], rows: &rows },
            )
            .expect("save");
        let found = store.search("v1", "Who left the mattress?", 5).expect("search");
        assert_eq!(found, vec![1]);
        assert!(store.search("v2", "mattress", 5).expect("search").is_empty());
        assert!(store.search("v1", "?? !!", 5).expect("search").is_empty());
        assert!(store.search("v1", "\"quoted\" AND (weird", 5).expect("search").is_empty());
    }

    #[test]
    fn interrupted_videos_are_failed_on_restart() {
        let (_dir, store) = store();
        store.insert_video("v1", "a", "/a").expect("insert");
        assert_eq!(store.fail_interrupted().expect("update"), 1);
        assert_eq!(store.video("v1").expect("exists").status, Status::Failed);
    }

    #[test]
    fn usage_entries_are_kept_per_video_in_recording_order() {
        let (_dir, store) = store();
        store.insert_video("v1", "a", "/a").expect("insert");
        let step = UsageEntry {
            kind: UsageKind::Process,
            step: "Describing events".to_owned(),
            tool: "some/model".to_owned(),
            seconds: 12.5,
            calls: 8,
            input_tokens: 147_562,
            output_tokens: 17_105,
            cost_micros: 23_308,
        };
        let question = UsageEntry { kind: UsageKind::Question, step: "Who?".to_owned(), ..step.clone() };
        store.record_usage("v1", std::slice::from_ref(&step)).expect("record");
        store.record_usage("v1", std::slice::from_ref(&question)).expect("record");
        let found = store.usage().expect("usage");
        assert_eq!(found.iter().map(|u| u.entry.clone()).collect::<Vec<_>>(), vec![step, question]);
        assert!(found.iter().all(|u| u.video_id == "v1"));
        assert!(store.record_usage("missing", &[found[0].entry.clone()]).is_err());
    }

    #[test]
    fn built_in_investigations_are_loaded_once_and_complete() {
        let (dir, store) = store();
        let first = store.investigations().expect("investigations");
        assert!(first.len() >= 10);
        assert!(first.iter().all(|entry| !entry.decision.is_empty() && !entry.why.is_empty()));
        for table in first.iter().flat_map(|entry| &entry.tables) {
            assert!(table.rows.iter().all(|row| row.len() == table.columns.len()), "{}", table.caption);
        }
        for chart in first.iter().flat_map(|entry| &entry.charts) {
            for bar in chart.panels.iter().flat_map(|panel| panel.bars.iter().map(move |bar| (panel, bar))) {
                assert!(bar.1.series < chart.series.len(), "{}", chart.caption);
                assert!(bar.1.value <= bar.0.max && bar.1.high.is_none_or(|high| high <= bar.0.max));
            }
        }
        let reopened = Store::open(&dir.path().join("kb.sqlite")).expect("reopen");
        assert_eq!(reopened.investigations().expect("investigations"), first);
    }

    #[test]
    fn settings_are_saved_and_replaced() {
        let (_dir, store) = store();
        assert_eq!(store.setting("ask_model").expect("read"), None);
        store.set_setting("ask_model", "a/b").expect("save");
        store.set_setting("ask_model", "c/d").expect("save");
        assert_eq!(store.setting("ask_model").expect("read").as_deref(), Some("c/d"));
    }
}
