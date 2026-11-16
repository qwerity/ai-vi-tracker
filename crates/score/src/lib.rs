//! Scores a timeline against a ground-truth timeline.
//!
//! Two measures are reported: exact-match accuracy on the structured fields
//! (timestamp, camera name, lighting) and recall of hand-written facts, each a
//! keyword pattern that must appear in a record's text inside a time window.

mod timestamp;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use regex::RegexBuilder;
use serde::Deserialize;
use vit_core::{SecondDescription, SecondRecord};

pub use timestamp::timestamps_agree;

/// Caption the pipeline and the ground truth give a second in which nothing happens.
pub const IDLE_CAPTION: &str = "No activity.";
/// The structured fields compared exactly, in report order.
pub const EXACT_FIELDS: [&str; 3] = ["overlay_timestamp", "camera_name", "lighting"];

/// Errors from loading or scoring.
#[derive(Debug, thiserror::Error)]
pub enum ScoreError {
    #[error("cannot read {path}: {source}")]
    Io { path: PathBuf, source: std::io::Error },
    #[error("{path} is not valid: {source}")]
    Json { path: PathBuf, source: serde_json::Error },
    #[error("fact \"{fact}\" has an invalid pattern: {source}")]
    Pattern { fact: String, source: regex::Error },
}

/// How a fact's window is counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Recall is the share of seconds in the window that mention the fact.
    #[default]
    Every,
    /// One mention anywhere in the window is a full hit, for one-off events whose exact
    /// second is a judgement call.
    Any,
    /// A full hit only if no second in the window mentions it: for details that cannot be
    /// seen in the video, such as an unreadable number plate, and so must not be reported.
    None,
}

fn default_fields() -> Vec<String> {
    ["caption", "actors", "actions", "objects", "change"].map(str::to_owned).to_vec()
}

/// Something that must be reported in the seconds `start..=end`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Fact {
    pub name: String,
    pub start: u32,
    pub end: u32,
    /// Case-insensitive regular expression searched in the record's text.
    pub pattern: String,
    #[serde(default)]
    pub mode: Mode,
    /// Description fields whose text is searched.
    #[serde(default = "default_fields")]
    pub fields: Vec<String>,
}

/// Evaluation result; rates are between 0 and 1.
#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    /// Ground-truth records that had a predicted partner.
    pub matched: usize,
    /// Ground-truth records without one.
    pub missing: usize,
    /// Accuracy of each of [`EXACT_FIELDS`] over the matched records.
    pub field_accuracy: Vec<(&'static str, f64)>,
    /// Recall of each fact, in the order the facts were given.
    pub fact_recall: Vec<(String, f64)>,
    /// Predicted seconds, and how many of them carry a description.
    pub seconds: usize,
    pub described: usize,
    /// Ground-truth seconds with activity, and how many the prediction left undescribed.
    /// `None` when the ground truth marks no idle seconds, so the gate cannot be judged.
    pub active: Option<(usize, usize)>,
}

impl Score {
    /// Mean recall over all facts, or 0 when there are none.
    #[must_use]
    pub fn facts_found(&self) -> f64 {
        if self.fact_recall.is_empty() {
            return 0.0;
        }
        #[expect(clippy::cast_precision_loss)]
        let count = self.fact_recall.len() as f64;
        self.fact_recall.iter().map(|(_, recall)| recall).sum::<f64>() / count
    }

    /// The facts that were not fully found, with their recall.
    #[must_use]
    pub fn weak_facts(&self) -> Vec<(&str, f64)> {
        self.fact_recall
            .iter()
            .filter(|(_, recall)| *recall < 1.0)
            .map(|(name, recall)| (name.as_str(), *recall))
            .collect()
    }
}

fn read(path: &Path) -> Result<String, ScoreError> {
    std::fs::read_to_string(path).map_err(|source| ScoreError::Io { path: path.to_owned(), source })
}

/// Reads a timeline written by `vi-tracker process --export`: one JSON record per line.
///
/// # Errors
/// Returns [`ScoreError`] if the file cannot be read or a line is not a record.
pub fn load_timeline(path: &Path) -> Result<Vec<SecondRecord>, ScoreError> {
    read(path)?
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            serde_json::from_str(line).map_err(|source| ScoreError::Json { path: path.to_owned(), source })
        })
        .collect()
}

/// Reads a fact list: a JSON array of [`Fact`].
///
/// # Errors
/// Returns [`ScoreError`] if the file cannot be read or is not a fact list.
pub fn load_facts(path: &Path) -> Result<Vec<Fact>, ScoreError> {
    serde_json::from_str(&read(path)?).map_err(|source| ScoreError::Json { path: path.to_owned(), source })
}

/// Lower-case text with runs of whitespace collapsed, for comparing labels.
fn normalise(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// The text of one description field; unknown names give an empty string.
fn field_text(description: &SecondDescription, name: &str) -> String {
    match name {
        "caption" => description.caption.clone(),
        "actors" => description.actors.join(" "),
        "actions" => description.actions.join(" "),
        "objects" => description.objects.join(" "),
        "change" => description.change.clone(),
        "environment" => description.environment.clone(),
        "environment_change" => description.environment_change.clone(),
        "lighting" => description.lighting.as_str().to_owned(),
        "overlay_timestamp" => description.overlay_timestamp.clone().unwrap_or_default(),
        "camera_name" => description.camera_name.clone().unwrap_or_default(),
        _ => String::new(),
    }
}

fn field_matches(name: &str, truth: &SecondDescription, predicted: &SecondDescription) -> bool {
    if name == "overlay_timestamp" {
        return timestamps_agree(truth.overlay_timestamp.as_deref(), predicted.overlay_timestamp.as_deref());
    }
    normalise(&field_text(truth, name)) == normalise(&field_text(predicted, name))
}

fn fact_recall(fact: &Fact, records: &[SecondRecord]) -> Result<f64, ScoreError> {
    let pattern = RegexBuilder::new(&fact.pattern)
        .case_insensitive(true)
        .build()
        .map_err(|source| ScoreError::Pattern { fact: fact.name.clone(), source })?;
    let mut by_second: BTreeMap<u32, bool> = BTreeMap::new();
    for record in records.iter().filter(|record| (fact.start..=fact.end).contains(&record.second)) {
        let text = fact
            .fields
            .iter()
            .map(|name| field_text(&record.description, name))
            .collect::<Vec<_>>()
            .join(" ");
        *by_second.entry(record.second).or_default() |= pattern.is_match(&text);
    }
    let hits = by_second.values().filter(|hit| **hit).count();
    Ok(match fact.mode {
        Mode::Any => f64::from(u8::from(hits > 0)),
        Mode::None => f64::from(u8::from(hits == 0)),
        Mode::Every => {
            let expected = f64::from(fact.end.saturating_sub(fact.start) + 1);
            #[expect(clippy::cast_precision_loss)]
            let found = hits as f64;
            found / expected
        }
    })
}

/// The predicted record of the same second that overlaps `truth` most in time, if any.
fn partner<'a>(truth: &SecondRecord, predicted: &'a [SecondRecord]) -> Option<&'a SecondRecord> {
    predicted
        .iter()
        .filter(|candidate| candidate.second == truth.second)
        .map(|candidate| (candidate, truth.t_end.min(candidate.t_end) - truth.t_start.max(candidate.t_start)))
        .filter(|(_, overlap)| *overlap > 0.0)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(candidate, _)| candidate)
}

fn is_idle(record: &SecondRecord) -> bool {
    record.description.caption.starts_with(IDLE_CAPTION)
}

/// Compares a predicted timeline with the ground truth.
///
/// Records are paired by second and time overlap, so runs that split shots differently can
/// still be compared. Timestamps may differ by one second. Field accuracy is computed over
/// paired records only; seconds a fact covers but the prediction lacks count as misses.
///
/// # Errors
/// Returns [`ScoreError::Pattern`] if a fact's pattern is not a valid regular expression.
pub fn score(
    truth: &[SecondRecord],
    predicted: &[SecondRecord],
    facts: &[Fact],
) -> Result<Score, ScoreError> {
    let pairs: Vec<_> =
        truth.iter().filter_map(|record| Some((record, partner(record, predicted)?))).collect();
    let field_accuracy = EXACT_FIELDS
        .iter()
        .map(|name| {
            let hits =
                pairs.iter().filter(|(t, p)| field_matches(name, &t.description, &p.description)).count();
            #[expect(clippy::cast_precision_loss)]
            let accuracy = if pairs.is_empty() { 0.0 } else { hits as f64 / pairs.len() as f64 };
            (*name, accuracy)
        })
        .collect();
    let fact_recall = facts
        .iter()
        .map(|fact| Ok((fact.name.clone(), fact_recall(fact, predicted)?)))
        .collect::<Result<_, ScoreError>>()?;

    let seconds_of = |records: &[SecondRecord], keep: &dyn Fn(&SecondRecord) -> bool| -> BTreeSet<u32> {
        records.iter().filter(|record| keep(record)).map(|record| record.second).collect()
    };
    let described = seconds_of(predicted, &|record| !is_idle(record));
    let active_truth = seconds_of(truth, &|record| !is_idle(record));
    let all_truth = seconds_of(truth, &|_| true);
    let active = (active_truth.len() != all_truth.len())
        .then(|| (active_truth.len(), active_truth.difference(&described).count()));
    Ok(Score {
        matched: pairs.len(),
        missing: truth.len() - pairs.len(),
        field_accuracy,
        fact_recall,
        seconds: seconds_of(predicted, &|_| true).len(),
        described: described.len(),
        active,
    })
}

#[cfg(test)]
mod tests {
    use vit_core::Lighting;

    use super::*;

    fn record(second: u32, start: f64, caption: &str) -> SecondRecord {
        SecondRecord {
            second,
            shot: 0,
            t_start: start,
            t_end: start + 1.0,
            frames: Vec::new(),
            model: "m".to_owned(),
            description: SecondDescription {
                caption: caption.to_owned(),
                lighting: Lighting::Day,
                camera_name: Some("Cam  1".to_owned()),
                overlay_timestamp: Some(format!("28/05/2026 16:03:{:02} THU", 10 + second)),
                ..SecondDescription::default()
            },
        }
    }

    fn fact(pattern: &str, start: u32, end: u32, mode: Mode) -> Fact {
        Fact {
            name: pattern.to_owned(),
            start,
            end,
            pattern: pattern.to_owned(),
            mode,
            fields: default_fields(),
        }
    }

    #[test]
    fn every_counts_seconds_and_any_needs_one_mention() {
        let predicted = [
            record(0, 0.0, "A Truck is parked."),
            record(1, 1.0, "Empty yard."),
            record(2, 2.0, "The truck leaves."),
        ];
        let facts = [
            fact("truck|lorry", 0, 3, Mode::Every),
            fact("leav", 0, 3, Mode::Any),
            fact("dog", 0, 3, Mode::Any),
            fact("dog", 0, 3, Mode::None),
            fact("truck", 0, 3, Mode::None),
        ];
        let result = score(&predicted, &predicted, &facts).expect("scores");
        let recalls: Vec<f64> = result.fact_recall.iter().map(|(_, recall)| *recall).collect();
        assert_eq!(recalls, vec![0.5, 1.0, 0.0, 1.0, 0.0]);
        assert!((result.facts_found() - 0.5).abs() < 1e-9);
        assert_eq!(result.weak_facts().len(), 3);
    }

    #[test]
    fn records_pair_by_second_and_overlap_and_fields_are_compared_loosely() {
        let truth = [record(0, 0.0, "a"), record(1, 1.0, "b"), record(5, 5.0, "c")];
        let mut predicted = vec![record(0, 0.2, "x"), record(1, 1.0, "y"), record(1, 3.0, "far away")];
        predicted[0].description.camera_name = Some("cam 1".to_owned());
        predicted[0].description.overlay_timestamp = Some("28/05/2026 16:03:11 THU".to_owned());
        predicted[1].description.lighting = Lighting::NightIr;
        let result = score(&truth, &predicted, &[]).expect("scores");
        assert_eq!((result.matched, result.missing), (2, 1));
        assert_eq!(
            result.field_accuracy,
            vec![("overlay_timestamp", 1.0), ("camera_name", 1.0), ("lighting", 0.5)]
        );
        assert_eq!(result.facts_found(), 0.0);
    }

    #[test]
    fn missed_active_seconds_are_reported_only_when_the_truth_has_idle_seconds() {
        let truth =
            [record(0, 0.0, "A person walks."), record(1, 1.0, IDLE_CAPTION), record(2, 2.0, "A dog.")];
        let predicted =
            [record(0, 0.0, "Someone walks."), record(1, 1.0, "No activity. Left in the scene: bag.")];
        let result = score(&truth, &predicted, &[]).expect("scores");
        assert_eq!((result.seconds, result.described), (2, 1));
        assert_eq!(result.active, Some((2, 1)));
        assert_eq!(score(&truth[..1], &predicted, &[]).expect("scores").active, None);
    }

    #[test]
    fn an_invalid_pattern_names_the_fact() {
        let error = score(&[], &[], &[fact("(unclosed", 0, 1, Mode::Every)]).expect_err("must fail");
        assert!(error.to_string().contains("(unclosed"));
    }

    #[test]
    fn the_fixture_ground_truths_and_fact_lists_load_and_score_perfectly_against_themselves() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for (number, records, fact_count) in [(1, 54, 21), (2, 467, 44)] {
            let truth = load_timeline(&fixtures.join(format!("{number}_ground_truth.jsonl"))).expect("truth");
            let facts = load_facts(&fixtures.join(format!("{number}_facts.json"))).expect("facts");
            assert_eq!((truth.len(), facts.len()), (records, fact_count));
            let result = score(&truth, &truth, &facts).expect("scores");
            assert_eq!(result.missing, 0);
            assert!(result.field_accuracy.iter().all(|(_, accuracy)| (*accuracy - 1.0).abs() < 1e-9));
            assert!(result.weak_facts().is_empty(), "fixture {number}: {:?}", result.weak_facts());
        }
    }

    #[test]
    fn the_fixture_detail_facts_load_and_every_pattern_is_valid() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for number in [1, 2] {
            let truth = load_timeline(&fixtures.join(format!("{number}_ground_truth.jsonl"))).expect("truth");
            let details = load_facts(&fixtures.join(format!("{number}_details.json"))).expect("details");
            assert!(
                details.iter().any(|fact| fact.mode == Mode::None),
                "fixture {number} checks for inventions"
            );
            let result = score(&truth, &truth, &details).expect("every pattern compiles");
            assert_eq!(result.fact_recall.len(), details.len());
        }
    }
}
