//! What was tested while building the pipeline and which option was chosen.
//!
//! The entries are written in `investigations.json`, compiled into the binary and copied into
//! the database every time it is opened, so the database always matches the build.

use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::{Store, StoreError, sql_index};

const SEED: &str = include_str!("../investigations.json");

/// A table of results belonging to an investigation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResultTable {
    pub caption: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

/// One bar of a chart panel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChartBar {
    /// Index into the chart's `series`.
    pub series: usize,
    pub value: f64,
    /// The value as shown to the reader, e.g. "98.9%" or "$0.144".
    pub text: String,
    /// Lowest and highest value over the runs, when there were several.
    #[serde(default)]
    pub low: Option<f64>,
    #[serde(default)]
    pub high: Option<f64>,
}

/// One measure compared across the series, drawn as horizontal bars on a shared scale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChartPanel {
    pub title: String,
    /// Which direction is good, e.g. "higher is better".
    pub note: String,
    /// Value at the right-hand end of the scale.
    pub max: f64,
    pub bars: Vec<ChartBar>,
}

/// A row of panels comparing the same series on several measures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chart {
    pub caption: String,
    /// What is compared, in a fixed order that sets each one's colour.
    pub series: Vec<String>,
    pub panels: Vec<ChartPanel>,
}

/// One question that was investigated, with what was tested and what was decided.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Investigation {
    /// Stable identifier.
    pub slug: String,
    pub title: String,
    /// What we wanted to know.
    pub question: String,
    /// What was compared, and on what.
    pub tested: String,
    /// The option now in use.
    pub decision: String,
    /// The reason for the decision.
    pub why: String,
    /// Charts shown above the result tables; the tables hold the same numbers.
    #[serde(default)]
    pub charts: Vec<Chart>,
    pub tables: Vec<ResultTable>,
    /// Caveats and smaller observations.
    pub notes: Vec<String>,
}

impl Store {
    /// Replaces the stored investigations with the ones compiled into this build.
    ///
    /// # Errors
    /// Returns [`StoreError`] on a database failure or if the built-in data is not valid JSON.
    pub(crate) fn seed_investigations(&self) -> Result<(), StoreError> {
        let entries: Vec<Investigation> = serde_json::from_str(SEED)?;
        let mut connection = self.connect()?;
        let transaction = connection.transaction()?;
        transaction.execute("DELETE FROM investigations", [])?;
        for (position, entry) in entries.iter().enumerate() {
            transaction.execute(
                "INSERT INTO investigations (slug, position, body) VALUES (?1, ?2, ?3)",
                params![entry.slug, sql_index(position), serde_json::to_string(entry)?],
            )?;
        }
        transaction.commit()?;
        Ok(())
    }

    /// Returns the investigations in the order they should be read.
    ///
    /// # Errors
    /// Returns [`StoreError`] on a database failure or corrupt stored JSON.
    pub fn investigations(&self) -> Result<Vec<Investigation>, StoreError> {
        let connection = self.connect()?;
        let mut statement = connection.prepare("SELECT body FROM investigations ORDER BY position")?;
        let mut found = statement.query([])?;
        let mut entries = Vec::new();
        while let Some(row) = found.next()? {
            entries.push(serde_json::from_str(&row.get::<_, String>(0)?)?);
        }
        Ok(entries)
    }
}
