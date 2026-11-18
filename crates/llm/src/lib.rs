//! Talks to a vision-language model through an OpenAI-compatible chat API
//! and turns its account of an event into per-second timeline records.

mod client;
mod details;
mod event;
mod expand;

pub use client::{ChatClient, ChatOptions, OPENROUTER_URL, Usage, extract_json};
pub use details::{CloseUpImage, DETAIL_PROMPT, HINT_PROMPT, describe_event_details, detail_schema};
pub use event::{
    CLIP_PROMPT, EVENT_PROMPT, EventDescription, EventSecond, SceneChange, describe_event,
    describe_event_clip, event_schema,
};
pub use expand::{CAMERA_NOTE, CUT_NOTE, DescribedEvent, expand_records, shift_timestamp};

/// Errors from a model call.
#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    /// Bad key, unknown model or invalid request; retrying cannot help.
    #[error("{label}: model endpoint rejected the request (HTTP {status}): {body}")]
    Fatal { label: String, status: u16, body: String },
    /// Every attempt failed with a transient error or an unusable reply.
    #[error("{label}: {message}")]
    Exhausted { label: String, message: String },
    #[error("cannot read frame {path}: {source}")]
    Frame { path: String, source: std::io::Error },
    #[error("shot {0} has no described event")]
    MissingEvent(usize),
}
