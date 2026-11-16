//! Finds the events of a video that answer a question, using a decision model.
//!
//! A decision model cannot write an answer, but it can say for each event whether it is
//! needed to answer the question. That takes well under a second and costs a fraction of a
//! written answer, so it suits "show me the moments" questions.

mod client;

use std::time::Instant;

use serde::Serialize;
use vit_store::StoredEvent;

pub use client::{DecisionClient, Decisions, parse_decisions};

/// Errors from finding moments.
#[derive(Debug, thiserror::Error)]
pub enum FindError {
    #[error("question is empty")]
    EmptyQuestion,
    #[error("this video has no events to search")]
    NoEvents,
    #[error("the decision model could not be reached: {0}")]
    Request(String),
    #[error("the decision model rejected the request (HTTP {status}): {body}")]
    Rejected { status: u16, body: String },
    #[error("the decision model sent an unusable reply: {0}")]
    Reply(String),
}

/// An event is a match when the model is more than this sure it is needed.
pub const MATCH_THRESHOLD: f64 = 0.5;
const YES_QUESTION: &str = "yes";
const YES_NO_OPENERS: [&str; 17] = [
    "does", "do", "did", "is", "are", "was", "were", "has", "have", "had", "can", "could", "will", "would",
    "should", "any", "anyone",
];

/// An event the model judged relevant to the question.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Moment {
    pub index: usize,
    pub t_start: f64,
    pub t_end: f64,
    pub summary: String,
    /// How sure the model is that this event is needed, 0 to 1.
    pub confidence: f64,
}

/// The outcome of one search.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Found {
    /// Matching events in time order.
    pub moments: Vec<Moment>,
    /// For a yes/no question, the probability that the answer is yes.
    pub answer_yes: Option<f64>,
    /// Name of the decision model used.
    pub model: String,
    pub seconds: f64,
    pub input_tokens: u64,
    /// Estimated from the published price; 0 when none is known.
    pub cost_micros: u64,
}

/// True if the question starts like one that is answered with yes or no.
#[must_use]
pub fn is_yes_no(question: &str) -> bool {
    let first = question.split_whitespace().next().unwrap_or("").to_lowercase();
    YES_NO_OPENERS.contains(&first.trim_matches(|c: char| !c.is_alphanumeric()))
}

fn event_key(index: usize) -> String {
    format!("e{index}")
}

fn state_text(events: &[StoredEvent]) -> String {
    let mut text = String::from("Events seen by a camera:\n");
    for event in events {
        text.push_str(&format!(
            "Event {} [{:.0}-{:.0} s]: {}\n",
            event.index, event.t_start, event.t_end, event.summary
        ));
    }
    text
}

fn questions(events: &[StoredEvent], question: &str) -> Vec<(String, String)> {
    let mut asked: Vec<_> = events
        .iter()
        .map(|event| {
            (
                event_key(event.index),
                format!("Is event {} needed to answer this question: {question}", event.index),
            )
        })
        .collect();
    asked.push((YES_QUESTION.to_owned(), format!("According to the events, is the answer yes? {question}")));
    asked
}

/// Picks the events whose yes-probability is above [`MATCH_THRESHOLD`], in time order.
#[must_use]
pub fn matching_moments(events: &[StoredEvent], decisions: &Decisions) -> Vec<Moment> {
    events
        .iter()
        .filter_map(|event| {
            let confidence = *decisions.yes.get(&event_key(event.index))?;
            (confidence > MATCH_THRESHOLD).then(|| Moment {
                index: event.index,
                t_start: event.t_start,
                t_end: event.t_end,
                summary: event.summary.clone(),
                confidence,
            })
        })
        .collect()
}

/// Asks the decision model which of `events` are needed to answer `question`.
///
/// One call, whatever the number of events. Only the event summaries are sent, not the
/// second-by-second timeline.
///
/// # Errors
/// Returns [`FindError::EmptyQuestion`], [`FindError::NoEvents`], or the client's error.
pub async fn find_moments(
    client: &DecisionClient,
    events: &[StoredEvent],
    question: &str,
) -> Result<Found, FindError> {
    let question = question.trim();
    if question.is_empty() {
        return Err(FindError::EmptyQuestion);
    }
    if events.is_empty() {
        return Err(FindError::NoEvents);
    }
    let started = Instant::now();
    let decisions = client.decide(&state_text(events), &questions(events, question)).await?;
    Ok(Found {
        moments: matching_moments(events, &decisions),
        answer_yes: if is_yes_no(question) { decisions.yes.get(YES_QUESTION).copied() } else { None },
        model: client.name().to_owned(),
        seconds: started.elapsed().as_secs_f64(),
        input_tokens: decisions.input_tokens,
        cost_micros: client.cost_micros(decisions.input_tokens),
    })
}

#[cfg(test)]
mod tests {
    use vit_core::Lighting;

    use super::*;

    fn event(index: usize, summary: &str) -> StoredEvent {
        #[expect(clippy::cast_precision_loss)]
        let start = index as f64 * 10.0;
        StoredEvent {
            index,
            shot: 0,
            t_start: start,
            t_end: start + 5.0,
            summary: summary.to_owned(),
            environment: String::new(),
            lighting: Lighting::Day,
            camera_name: None,
            left_behind: Vec::new(),
            removed: Vec::new(),
            entities: Vec::new(),
        }
    }

    #[test]
    fn only_events_above_the_threshold_match_and_missing_answers_are_skipped() {
        let events = [event(0, "A van leaves rubbish."), event(1, "A woman walks past."), event(2, "A dog.")];
        let decisions = Decisions {
            yes: [("e0".to_owned(), 0.92), ("e1".to_owned(), 0.5), ("yes".to_owned(), 0.99)].into(),
            input_tokens: 10,
        };
        let moments = matching_moments(&events, &decisions);
        assert_eq!(moments.iter().map(|m| m.index).collect::<Vec<_>>(), vec![0]);
        assert_eq!((moments[0].t_start, moments[0].t_end), (0.0, 5.0));
    }

    #[test]
    fn every_event_and_the_yes_question_are_asked() {
        let events = [event(0, "a"), event(4, "b")];
        let asked = questions(&events, "Who?");
        assert_eq!(asked.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(), vec!["e0", "e4", "yes"]);
        assert!(state_text(&events).contains("Event 4 [40-45 s]: b"));
    }

    #[test]
    fn yes_no_questions_are_recognised_by_their_first_word() {
        assert!(is_yes_no("Does anyone ride a horse?"));
        assert!(is_yes_no("  did any vehicle leave rubbish"));
        assert!(!is_yes_no("When does the lorry empty a bin?"));
        assert!(!is_yes_no(""));
    }
}
