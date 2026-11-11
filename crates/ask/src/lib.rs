//! Answers questions about a processed video from its stored timeline.
//!
//! The model never sees the video here: it gets the event summaries and the
//! relevant timeline rows as text, and must cite the seconds it relied on.

mod context;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vit_llm::{ChatClient, LlmError};
use vit_store::{Store, StoreError};

pub use context::{MAX_ROWS, build_context, select_rows};

const ASK_PROMPT: &str = "You answer questions about a CCTV video using only the timeline you are given. \
The timeline lists events and per-second descriptions with times in seconds from the start of the video, \
and the burned-in clock where it was readable. Answer directly and concisely. If the timeline does not \
contain the answer, say so plainly instead of guessing. In citations, list the time ranges (video \
seconds) that support the answer, most relevant first, each with a short note; use an empty list if \
nothing supports it. Describe people only by the appearance given; never guess identity.";

/// Errors from answering a question.
#[derive(Debug, thiserror::Error)]
pub enum AskError {
    #[error("question is empty")]
    EmptyQuestion,
    #[error("video has no timeline yet")]
    NoTimeline,
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Llm(#[from] LlmError),
}

/// A time range in the video that supports an answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Citation {
    pub t_start: f64,
    pub t_end: f64,
    pub note: String,
}

/// The model's answer with its supporting time ranges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Answer {
    pub answer: String,
    pub citations: Vec<Citation>,
}

fn answer_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["answer", "citations"],
        "properties": {
            "answer": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["t_start", "t_end", "note"],
                    "properties": {
                        "t_start": {"type": "number"},
                        "t_end": {"type": "number"},
                        "note": {"type": "string"},
                    },
                },
            },
        },
    })
}

/// Collects the text a question should be answered from.
///
/// This reads the database and is blocking; call it off the async runtime.
///
/// # Errors
/// Returns [`AskError::EmptyQuestion`], [`AskError::NoTimeline`] or a store error.
pub fn gather_context(store: &Store, video_id: &str, question: &str) -> Result<String, AskError> {
    if question.trim().is_empty() {
        return Err(AskError::EmptyQuestion);
    }
    let video = store.video(video_id)?;
    let rows = store.timeline(video_id)?;
    if rows.is_empty() {
        return Err(AskError::NoTimeline);
    }
    let hits = store.search(video_id, question, 40)?;
    let selected = select_rows(&rows, &hits, MAX_ROWS);
    Ok(build_context(&video, &store.events(video_id)?, &selected))
}

/// Asks the model to answer `question` from `context`.
///
/// Citations are clamped to non-negative, ordered ranges.
///
/// # Errors
/// Returns [`AskError::Llm`] if the model call fails.
pub async fn answer_question(client: &ChatClient, context: &str, question: &str) -> Result<Answer, AskError> {
    let messages = json!([
        {"role": "system", "content": ASK_PROMPT},
        {"role": "user", "content": format!("{context}\n\nQuestion: {}", question.trim())},
    ]);
    let mut answer: Answer = client.complete_json(messages, "answer", answer_schema(), "question").await?;
    for citation in &mut answer.citations {
        citation.t_start = citation.t_start.max(0.0);
        citation.t_end = citation.t_end.max(citation.t_start);
    }
    Ok(answer)
}
