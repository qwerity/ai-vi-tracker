//! The workflow description and the usage report behind the "Workflow & usage" page.

use std::collections::HashMap;

use axum::Json;
use std::sync::Arc;

use axum::extract::State;
use serde::Deserialize;
use serde::Serialize;
use vit_pipeline::{STEP_DESCRIBE, STEP_DETECT, STEP_SAMPLE, STEP_SAVE, STEP_TIMELINE};
use vit_store::{Status, UsageEntry, UsageKind, Video, VideoUsage};

use crate::error::ApiError;
use crate::{ASK_MODEL_SETTING, AppState};

/// One box of the processing flow.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WorkflowStep {
    /// Matches the `step` of the usage entries this box produces, where it produces any.
    pub name: String,
    /// The tool or model that does the work.
    pub runs_on: String,
    /// True if the step calls a paid model.
    pub paid: bool,
    pub what: String,
}

/// A model offered for answering questions, with what the comparison found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AskModelOption {
    pub id: &'static str,
    pub note: &'static str,
}

/// The models compared for answering questions (see the Investigations page), cheapest first
/// after the default. Any other model id of the endpoint can be typed in as well.
pub const ASK_MODELS: [AskModelOption; 6] = [
    AskModelOption { id: "anthropic/claude-haiku-5.5", note: "$0.0036 per question, most careful" },
    AskModelOption { id: "google/gemma-4-26b-a4b-it", note: "$0.0019 per question, fastest" },
    AskModelOption { id: "openai/gpt-oss-120b", note: "$0.0019 per question" },
    AskModelOption { id: "z-ai/glm-5.3-flash", note: "$0.0019 per question, sometimes slow" },
    AskModelOption { id: "openai/gpt-5-nano", note: "$0.0019 per question, slow" },
    AskModelOption { id: "deepseek/deepseek-v4.1-flash", note: "$0.0042 per question" },
];

/// Summed time, tokens and cost of a set of usage entries.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
pub struct Totals {
    pub seconds: f64,
    pub calls: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_micros: u64,
}

impl Totals {
    fn add(&mut self, entry: &UsageEntry) {
        self.seconds += entry.seconds;
        self.calls += entry.calls;
        self.input_tokens += entry.input_tokens;
        self.output_tokens += entry.output_tokens;
        self.cost_micros += entry.cost_micros;
    }
}

/// Usage of one video: its processing steps and the questions asked about it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VideoReport {
    pub id: String,
    pub name: String,
    pub status: Status,
    /// Length of the video in seconds, once known.
    pub duration: Option<f64>,
    /// Picture size in pixels, once known.
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// What the describing model was shown, once processed.
    pub mode: Option<String>,
    pub created_at: i64,
    pub steps: Vec<UsageEntry>,
    pub questions: Vec<UsageEntry>,
    pub processing: Totals,
    pub asking: Totals,
}

/// Everything the page shows.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    pub workflow: Vec<WorkflowStep>,
    /// The model answering questions now, and the ones offered in its place.
    pub ask_model: String,
    pub ask_models: Vec<AskModelOption>,
    /// Decision models set up for finding moments.
    pub find_models: Vec<String>,
    pub processing: Totals,
    pub asking: Totals,
    /// Videos with recorded processing usage, and their combined length in seconds.
    pub videos_measured: usize,
    pub video_seconds: f64,
    pub videos: Vec<VideoReport>,
}

/// Describes the processing flow with the settings and models this server runs with.
#[must_use]
pub fn workflow(state: &AppState) -> Vec<WorkflowStep> {
    let config = &state.config;
    let detector =
        config.detector_model.file_stem().and_then(|name| name.to_str()).unwrap_or("detector").to_owned();
    let local = |name: &str, runs_on: &str, what: String| WorkflowStep {
        name: name.to_owned(),
        runs_on: runs_on.to_owned(),
        paid: false,
        what,
    };
    let paid = |name: &str, model: &str, what: String| WorkflowStep {
        name: name.to_owned(),
        runs_on: model.to_owned(),
        paid: true,
        what,
    };
    let mut steps = vec![
        local(
            STEP_SAMPLE,
            "ffmpeg, on this computer",
            format!(
                "Finds cuts between recordings (scene score above {}) and saves {} frames per second, \
                 at most {} pixels wide, plus a small grey thumbnail of each.",
                config.prepare.cut_threshold, config.prepare.per_second, config.prepare.max_width
            ),
        ),
        local(
            STEP_DETECT,
            &format!("{detector}, on this computer"),
            format!(
                "Looks for people and moving vehicles in every frame and for large motion in the \
                 thumbnails. Seconds with neither are idle and are never sent to a model. Active \
                 seconds are grouped into events of at most {} seconds.",
                config.events.max_units
            ),
        ),
        paid(
            STEP_DESCRIBE,
            state.describe.model(),
            format!(
                "One model call per event, with one full-size frame per second. Up to {} calls run \
                 at the same time. This is the only paid step of processing. A video can instead be \
                 described from clips by {} (chosen when adding it).",
                config.concurrency,
                state.describe_video.model()
            ),
        ),
        local(
            STEP_TIMELINE,
            "on this computer",
            "Turns each event into one record per second, fills the idle seconds, and notes cuts and \
             camera movement."
                .to_owned(),
        ),
        local(
            STEP_SAVE,
            "SQLite, on this computer",
            "Stores the timeline and events with a full-text index, so questions can find the \
             matching seconds."
                .to_owned(),
        ),
        paid(
            "Answering questions",
            state.ask_client().model(),
            "For each question: the matching seconds are found by text search and given to the model, \
             which answers with the times it relied on."
                .to_owned(),
        ),
    ];
    if !state.finders.is_empty() {
        steps.push(paid(
            "Finding moments",
            &find_models(state).join(", "),
            "The fast alternative to a written answer: a decision model is shown the list of events \
             and marks the ones needed to answer the question. It returns time ranges, not text."
                .to_owned(),
        ));
    }
    steps
}

/// Groups usage entries by video, newest video first, and sums them.
#[must_use]
pub fn build_report(
    workflow: Vec<WorkflowStep>,
    ask_model: String,
    find_models: Vec<String>,
    videos: Vec<Video>,
    usage: Vec<VideoUsage>,
) -> Report {
    let mut by_video: HashMap<String, Vec<UsageEntry>> = HashMap::new();
    for item in usage {
        by_video.entry(item.video_id).or_default().push(item.entry);
    }
    let mut report = Report {
        workflow,
        ask_model,
        ask_models: ASK_MODELS.to_vec(),
        find_models,
        processing: Totals::default(),
        asking: Totals::default(),
        videos_measured: 0,
        video_seconds: 0.0,
        videos: Vec::with_capacity(videos.len()),
    };
    for video in videos {
        let entries = by_video.remove(&video.id).unwrap_or_default();
        let (steps, questions): (Vec<_>, Vec<_>) =
            entries.into_iter().partition(|entry| entry.kind == UsageKind::Process);
        let (mut processing, mut asking) = (Totals::default(), Totals::default());
        steps.iter().for_each(|entry| processing.add(entry));
        questions.iter().for_each(|entry| asking.add(entry));
        steps.iter().for_each(|entry| report.processing.add(entry));
        questions.iter().for_each(|entry| report.asking.add(entry));
        if !steps.is_empty() {
            report.videos_measured += 1;
            report.video_seconds += video.duration.unwrap_or(0.0);
        }
        report.videos.push(VideoReport {
            id: video.id,
            name: video.name,
            status: video.status,
            duration: video.duration,
            width: video.width,
            height: video.height,
            mode: video.mode,
            created_at: video.created_at,
            steps,
            questions,
            processing,
            asking,
        });
    }
    report
}

/// `GET /api/usage`: the workflow and the usage of every video.
pub async fn get_usage(State(state): State<AppState>) -> Result<Json<Report>, ApiError> {
    let steps = workflow(&state);
    let store = state.store.clone();
    let (videos, usage) =
        tokio::task::spawn_blocking(move || Ok::<_, ApiError>((store.videos()?, store.usage()?))).await??;
    let ask_model = state.ask_client().model().to_owned();
    Ok(Json(build_report(steps, ask_model, find_models(&state), videos, usage)))
}

fn find_models(state: &AppState) -> Vec<String> {
    state.finders.iter().map(|finder| finder.name().to_owned()).collect()
}

/// `GET /api/settings`: the question model in use and the decision models available.
pub async fn get_settings(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "ask_model": state.ask_client().model(),
        "find_models": find_models(&state),
    }))
}

#[derive(Deserialize)]
pub struct AskModelRequest {
    model: String,
}

/// True for text that looks like a model id: letters, digits and `. _ : / ~ -`, at most 100 long.
fn is_model_id(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= 100
        && text.chars().all(|c| c.is_ascii_alphanumeric() || "._:/~-".contains(c))
}

/// `PUT /api/settings/ask-model`: answers later questions with another model and remembers it.
///
/// The id is not checked against the endpoint; an unknown model shows as an error on the next
/// question.
pub async fn set_ask_model(
    State(state): State<AppState>,
    Json(request): Json<AskModelRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let model = request.model.trim().to_owned();
    if !is_model_id(&model) {
        return Err(ApiError::BadRequest("that does not look like a model id".to_owned()));
    }
    let client =
        state.ask_client().with_model(&model).map_err(|error| ApiError::Internal(error.to_string()))?;
    let (store, saved) = (state.store.clone(), model.clone());
    tokio::task::spawn_blocking(move || store.set_setting(ASK_MODEL_SETTING, &saved)).await??;
    state.set_ask_client(Arc::new(client));
    Ok(Json(serde_json::json!({ "model": model })))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video(id: &str, duration: Option<f64>) -> Video {
        Video {
            id: id.to_owned(),
            name: format!("{id}.mp4"),
            path: String::new(),
            status: Status::Done,
            stage: String::new(),
            error: None,
            duration,
            created_at: 0,
            width: None,
            height: None,
            mode: None,
        }
    }

    fn entry(video_id: &str, kind: UsageKind, seconds: f64, cost_micros: u64) -> VideoUsage {
        VideoUsage {
            video_id: video_id.to_owned(),
            entry: UsageEntry {
                kind,
                step: "s".to_owned(),
                tool: "t".to_owned(),
                seconds,
                calls: 1,
                input_tokens: 10,
                output_tokens: 2,
                cost_micros,
            },
            created_at: 0,
        }
    }

    #[test]
    fn usage_is_split_into_steps_and_questions_and_summed_per_video_and_overall() {
        let usage = vec![
            entry("a", UsageKind::Process, 3.0, 0),
            entry("a", UsageKind::Process, 20.0, 500),
            entry("a", UsageKind::Question, 2.0, 40),
            entry("gone", UsageKind::Process, 9.0, 900),
        ];
        let report = build_report(
            Vec::new(),
            "m".to_owned(),
            Vec::new(),
            vec![video("a", Some(49.0)), video("b", None)],
            usage,
        );
        assert_eq!(report.videos.len(), 2);
        assert_eq!((report.videos[0].steps.len(), report.videos[0].questions.len()), (2, 1));
        assert_eq!(report.videos[0].processing.cost_micros, 500);
        assert_eq!(report.videos[0].asking.cost_micros, 40);
        assert!(report.videos[1].steps.is_empty());
        assert_eq!((report.processing.cost_micros, report.asking.cost_micros), (500, 40));
        assert!((report.processing.seconds - 23.0).abs() < 1e-9);
        assert_eq!((report.videos_measured, report.video_seconds), (1, 49.0));
    }

    #[test]
    fn model_ids_are_checked_for_shape_only() {
        assert!(is_model_id("google/gemma-4-26b-a4b-it"));
        assert!(is_model_id("~z-ai/glm-flash-latest:batch"));
        assert!(!is_model_id(""));
        assert!(!is_model_id("two words"));
        assert!(!is_model_id(&"a".repeat(101)));
    }
}
