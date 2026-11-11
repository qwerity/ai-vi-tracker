use std::path::PathBuf;
use std::sync::atomic::Ordering;

use vit_pipeline::{PipelineError, process_video, store_processed};
use vit_store::Status;

use crate::AppState;

/// Returns a new id that is unique within this process and sorts by creation time.
#[must_use]
pub fn new_video_id(state: &AppState) -> String {
    vit_pipeline::new_video_id(state.counter.fetch_add(1, Ordering::Relaxed))
}

fn set_status(state: &AppState, id: &str, status: Status, stage: &str, error: Option<&str>) {
    let (store, id) = (state.store.clone(), id.to_owned());
    let (stage, error) = (stage.to_owned(), error.map(str::to_owned));
    tokio::task::spawn_blocking(move || {
        if let Err(failure) = store.set_status(&id, status, &stage, error.as_deref()) {
            tracing::error!(%failure, video = %id, "could not update video status");
        }
    });
}

/// Processes and stores one video; returns its one-line summary.
async fn run(state: &AppState, id: &str, video: PathBuf) -> Result<String, PipelineError> {
    let work_dir = video.parent().map_or_else(|| state.data_dir.clone(), PathBuf::from);
    let progress = |stage: &str| set_status(state, id, Status::Processing, stage, None);
    let processed =
        process_video(&video, &work_dir, state.describe.clone(), state.config.clone(), progress).await?;
    let summary = processed.summary();
    let (store, video_id) = (state.store.clone(), id.to_owned());
    tokio::task::spawn_blocking(move || store_processed(&store, &video_id, &processed)).await??;
    Ok(summary)
}

/// Queues a stored video for processing and returns immediately.
///
/// The video's status row is updated as it moves through the stages and ends
/// as done or failed; the error text of a failure is kept for the UI.
pub fn process_in_background(state: AppState, id: String, video: PathBuf) {
    tokio::spawn(async move {
        let Ok(_permit) = state.queue.clone().acquire_owned().await else {
            set_status(&state, &id, Status::Failed, "", Some("processing queue is closed"));
            return;
        };
        match run(&state, &id, video).await {
            Ok(summary) => {
                tracing::info!(video = %id, %summary, "processing finished");
                set_status(&state, &id, Status::Done, &summary, None);
            }
            Err(error) => {
                tracing::error!(video = %id, %error, "processing failed");
                set_status(&state, &id, Status::Failed, "", Some(&error.to_string()));
            }
        }
    });
}
