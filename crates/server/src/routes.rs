use std::path::{Path as FsPath, PathBuf};

use axum::extract::{DefaultBodyLimit, Multipart, Path, Request, State};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
use tower::ServiceExt;
use tower_http::services::ServeFile;
use vit_ask::{Answer, answer_question, gather_context};
use vit_find::{Found, find_moments};
use vit_store::{Investigation, TimelineRow, UsageEntry, UsageKind, Video};

use crate::AppState;
use crate::error::ApiError;
use crate::jobs::{new_video_id, process_in_background};

const INDEX_HTML: &str = include_str!("../ui/index.html");
const MAX_UPLOAD_BYTES: usize = 8 * 1024 * 1024 * 1024;
const VIDEO_EXTENSIONS: [&str; 7] = ["mp4", "mov", "m4v", "mkv", "webm", "avi", "ts"];

/// Builds the application's routes.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(|| async { Html(INDEX_HTML) }))
        .route("/api/videos", get(list_videos).post(upload_video))
        .route("/api/videos/{id}", get(get_video))
        .route("/api/videos/{id}/timeline", get(get_timeline))
        .route("/api/videos/{id}/file", get(get_file))
        .route("/api/videos/{id}/ask", post(ask))
        .route("/api/videos/{id}/find", post(find))
        .route("/api/settings", get(crate::usage::get_settings))
        .route("/api/usage", get(crate::usage::get_usage))
        .route("/api/investigations", get(list_investigations))
        .route("/api/settings/ask-model", put(crate::usage::set_ask_model))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .with_state(state)
}

async fn blocking<T, E, F>(task: F) -> Result<T, ApiError>
where
    T: Send + 'static,
    E: Into<ApiError> + Send + 'static,
    F: FnOnce() -> Result<T, E> + Send + 'static,
{
    tokio::task::spawn_blocking(task).await?.map_err(Into::into)
}

async fn list_videos(State(state): State<AppState>) -> Result<Json<Vec<Video>>, ApiError> {
    Ok(Json(blocking(move || state.store.videos()).await?))
}

async fn list_investigations(State(state): State<AppState>) -> Result<Json<Vec<Investigation>>, ApiError> {
    Ok(Json(blocking(move || state.store.investigations()).await?))
}

/// Returns the lower-case extension if the file name looks like a video.
fn video_extension(file_name: &str) -> Option<String> {
    let extension = FsPath::new(file_name).extension()?.to_str()?.to_lowercase();
    VIDEO_EXTENSIONS.contains(&extension.as_str()).then_some(extension)
}

/// Keeps only the final path component, so an upload cannot name a directory.
fn display_name(file_name: &str) -> String {
    let name = file_name.rsplit(['/', '\\']).next().unwrap_or(file_name).trim();
    if name.is_empty() { "video".to_owned() } else { name.chars().take(200).collect() }
}

async fn save_upload(
    mut field: axum::extract::multipart::Field<'_>,
    target: &FsPath,
) -> Result<u64, ApiError> {
    let mut file = tokio::fs::File::create(target).await?;
    let mut written = 0_u64;
    while let Some(chunk) =
        field.chunk().await.map_err(|error| ApiError::BadRequest(format!("upload interrupted: {error}")))?
    {
        file.write_all(&chunk).await?;
        written += chunk.len() as u64;
    }
    file.flush().await?;
    Ok(written)
}

async fn upload_video(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Json<Video>, ApiError> {
    let bad_request =
        |error: axum::extract::multipart::MultipartError| ApiError::BadRequest(error.to_string());
    let mut mode = state.config.mode;
    while let Some(field) = multipart.next_field().await.map_err(bad_request)? {
        // The mode field, if sent, comes before the file.
        if field.name() == Some("mode") {
            let text = field.text().await.map_err(bad_request)?;
            mode = vit_pipeline::DescribeMode::parse(&text)
                .ok_or_else(|| ApiError::BadRequest(format!("unknown describe mode: {text}")))?;
            continue;
        }
        if field.name() != Some("file") {
            continue;
        }
        let file_name = field.file_name().unwrap_or_default().to_owned();
        let extension = video_extension(&file_name).ok_or_else(|| {
            ApiError::BadRequest(format!(
                "unsupported file type; expected one of {}",
                VIDEO_EXTENSIONS.join(", ")
            ))
        })?;
        let id = new_video_id(&state);
        let folder = vit_pipeline::video_dir(&state.data_dir, &id);
        tokio::fs::create_dir_all(&folder).await?;
        let target = folder.join(format!("source.{extension}"));
        if save_upload(field, &target).await? == 0 {
            tokio::fs::remove_dir_all(&folder).await?;
            return Err(ApiError::BadRequest("the uploaded file is empty".to_owned()));
        }
        let (store, video_id, name) = (state.store.clone(), id.clone(), display_name(&file_name));
        let path = target.display().to_string();
        let video = blocking(move || {
            store.insert_video(&video_id, &name, &path)?;
            store.video(&video_id)
        })
        .await?;
        process_in_background(state, id, target, mode);
        return Ok(Json(video));
    }
    Err(ApiError::BadRequest("no file field in the upload".to_owned()))
}

async fn get_video(State(state): State<AppState>, Path(id): Path<String>) -> Result<Json<Value>, ApiError> {
    let (video, events) = blocking(move || {
        let video = state.store.video(&id)?;
        let events = state.store.events(&id)?;
        Ok::<_, vit_store::StoreError>((video, events))
    })
    .await?;
    // Each entity's one-line label is worked out here, so the page shows the same text that
    // is stored as the actors of every second.
    let events: Vec<Value> = events
        .iter()
        .map(|event| {
            let mut value = json!(event);
            value["entity_labels"] = json!(event.entity_labels());
            value
        })
        .collect();
    Ok(Json(json!({ "video": video, "events": events })))
}

async fn get_timeline(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Vec<TimelineRow>>, ApiError> {
    Ok(Json(
        blocking(move || {
            state.store.video(&id)?;
            state.store.timeline(&id)
        })
        .await?,
    ))
}

async fn get_file(
    State(state): State<AppState>,
    Path(id): Path<String>,
    request: Request,
) -> Result<Response, ApiError> {
    let video = blocking(move || state.store.video(&id)).await?;
    let path = PathBuf::from(video.path);
    if !path.is_file() {
        return Err(ApiError::NotFound("the video file is no longer on disk".to_owned()));
    }
    match ServeFile::new(path).oneshot(request).await {
        Ok(response) => Ok(response.into_response()),
        Err(never) => match never {},
    }
}

#[derive(Deserialize)]
struct AskRequest {
    question: String,
}

async fn ask(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(request): Json<AskRequest>,
) -> Result<Json<Answer>, ApiError> {
    let (store, question, video_id) = (state.store.clone(), request.question.clone(), id.clone());
    let context = blocking(move || gather_context(&store, &video_id, &question)).await?;
    let _metered = state.ask_meter.lock().await;
    let client = state.ask_client();
    let (started, before) = (std::time::Instant::now(), client.usage());
    let answer = answer_question(&client, &context, &request.question).await?;
    let used = client.usage().since(before);
    let entry = UsageEntry {
        kind: UsageKind::Question,
        step: request.question.trim().chars().take(200).collect(),
        tool: client.model().to_owned(),
        seconds: started.elapsed().as_secs_f64(),
        calls: used.calls,
        input_tokens: used.input_tokens,
        output_tokens: used.output_tokens,
        cost_micros: used.cost_micros,
    };
    let store = state.store.clone();
    // The answer is still returned if its usage cannot be recorded.
    if let Err(error) = blocking(move || store.record_usage(&id, &[entry])).await {
        tracing::error!(?error, "could not record the question's usage");
    }
    Ok(Json(answer))
}

#[derive(Deserialize)]
struct FindRequest {
    question: String,
    /// Name of the decision model to use; the first configured one if absent.
    model: Option<String>,
}

/// Marks a usage entry as a search, so it is counted apart from written answers.
pub const FIND_SUFFIX: &str = " (find)";

async fn find(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(request): Json<FindRequest>,
) -> Result<Json<Found>, ApiError> {
    let finder = match &request.model {
        Some(name) => state.finders.iter().find(|finder| finder.name() == name),
        None => state.finders.first(),
    }
    .ok_or_else(|| {
        ApiError::Conflict(
            "no decision model is set up: add CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_AUTH_TOKEN, or \
             SAGE_API_KEY, to .env and restart"
                .to_owned(),
        )
    })?;
    let (store, video_id) = (state.store.clone(), id.clone());
    let events = blocking(move || {
        store.video(&video_id)?;
        store.events(&video_id)
    })
    .await?;
    let found = find_moments(finder, &events, &request.question).await?;
    let entry = UsageEntry {
        kind: UsageKind::Question,
        step: request.question.trim().chars().take(200).collect(),
        tool: format!("{}{FIND_SUFFIX}", found.model),
        seconds: found.seconds,
        calls: 1,
        input_tokens: found.input_tokens,
        output_tokens: 0,
        cost_micros: found.cost_micros,
    };
    let store = state.store.clone();
    // The result is still returned if its usage cannot be recorded.
    if let Err(error) = blocking(move || store.record_usage(&id, &[entry])).await {
        tracing::error!(?error, "could not record the search's usage");
    }
    Ok(Json(found))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_video_extensions_are_accepted() {
        assert_eq!(video_extension("Clip.MP4").as_deref(), Some("mp4"));
        assert_eq!(video_extension("a.b.webm").as_deref(), Some("webm"));
        assert_eq!(video_extension("notes.txt"), None);
        assert_eq!(video_extension("no_extension"), None);
    }

    #[test]
    fn display_name_drops_directories_and_is_never_empty() {
        assert_eq!(display_name("../../etc/passwd.mp4"), "passwd.mp4");
        assert_eq!(display_name("C:\\videos\\cam.mov"), "cam.mov");
        assert_eq!(display_name("  "), "video");
    }
}
