//! What each processing step and each question cost in time, tokens and money.

use rusqlite::params;
use serde::Serialize;

use crate::{Store, StoreError, now_seconds};

/// Whether a usage entry belongs to processing a video or to a question about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageKind {
    Process,
    Question,
}

impl UsageKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Process => "process",
            Self::Question => "question",
        }
    }

    fn parse(text: &str) -> Self {
        if text == "question" { Self::Question } else { Self::Process }
    }
}

/// One measured piece of work: a processing step or a question.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UsageEntry {
    pub kind: UsageKind,
    /// Step name, e.g. "Describing events"; for a question, the question text.
    pub step: String,
    /// What did the work: a model id, or a local tool such as "ffmpeg".
    pub tool: String,
    /// Wall-clock seconds.
    pub seconds: f64,
    /// Model calls; 0 for local steps.
    pub calls: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Cost in millionths of a US dollar; 0 for local steps.
    pub cost_micros: u64,
}

/// A stored usage entry with the video it belongs to.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VideoUsage {
    pub video_id: String,
    #[serde(flatten)]
    pub entry: UsageEntry,
    pub created_at: i64,
}

fn sql_count(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn count(row: &rusqlite::Row<'_>, index: usize) -> rusqlite::Result<u64> {
    Ok(u64::try_from(row.get::<_, i64>(index)?).unwrap_or(0))
}

impl Store {
    /// Appends usage entries for a video in one transaction.
    ///
    /// # Errors
    /// Returns [`StoreError::Database`] on failure, including an unknown video id.
    pub fn record_usage(&self, video_id: &str, entries: &[UsageEntry]) -> Result<(), StoreError> {
        let mut connection = self.connect()?;
        let transaction = connection.transaction()?;
        {
            let mut insert = transaction.prepare(
                "INSERT INTO usage (video_id, kind, step, tool, seconds, calls, input_tokens, \
                 output_tokens, cost_micros, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )?;
            for entry in entries {
                insert.execute(params![
                    video_id,
                    entry.kind.as_str(),
                    entry.step,
                    entry.tool,
                    entry.seconds,
                    sql_count(entry.calls),
                    sql_count(entry.input_tokens),
                    sql_count(entry.output_tokens),
                    sql_count(entry.cost_micros),
                    now_seconds()
                ])?;
            }
        }
        transaction.commit()?;
        Ok(())
    }

    /// Returns every usage entry of every video, in the order they were recorded.
    ///
    /// # Errors
    /// Returns [`StoreError::Database`] on failure.
    pub fn usage(&self) -> Result<Vec<VideoUsage>, StoreError> {
        let connection = self.connect()?;
        let mut statement = connection.prepare(
            "SELECT video_id, kind, step, tool, seconds, calls, input_tokens, output_tokens, cost_micros, \
             created_at FROM usage ORDER BY id",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(VideoUsage {
                video_id: row.get(0)?,
                entry: UsageEntry {
                    kind: UsageKind::parse(&row.get::<_, String>(1)?),
                    step: row.get(2)?,
                    tool: row.get(3)?,
                    seconds: row.get(4)?,
                    calls: count(row, 5)?,
                    input_tokens: count(row, 6)?,
                    output_tokens: count(row, 7)?,
                    cost_micros: count(row, 8)?,
                },
                created_at: row.get(9)?,
            })
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }
}
