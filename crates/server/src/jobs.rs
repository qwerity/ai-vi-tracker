use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use tokio::sync::mpsc;
use vit_pipeline::{DescribeMode, PipelineConfig, PipelineError, process_video, store_processed};
use vit_store::{Status, Store};

use crate::AppState;

/// Returns a new id that is unique within this process and sorts by creation time.
#[must_use]
pub fn new_video_id(state: &AppState) -> String {
    vit_pipeline::new_video_id(state.counter.fetch_add(1, Ordering::Relaxed))
}

/// One change of a video's status row.
struct StatusUpdate {
    status: Status,
    stage: String,
    error: Option<String>,
}

/// Writes a video's status updates one after another, in the order they were sent.
///
/// Each update used to be its own blocking task, so a late progress update could land after
/// the final one and leave a finished video shown as still processing.
fn status_writer(
    store: Store,
    id: String,
) -> (mpsc::UnboundedSender<StatusUpdate>, tokio::task::JoinHandle<()>) {
    let (sender, mut receiver) = mpsc::unbounded_channel::<StatusUpdate>();
    let writer = tokio::task::spawn_blocking(move || {
        while let Some(update) = receiver.blocking_recv() {
            if let Err(failure) = store.set_status(&id, update.status, &update.stage, update.error.as_deref())
            {
                tracing::error!(%failure, video = %id, "could not update video status");
            }
        }
    });
    (sender, writer)
}

/// Processes and stores one video; returns its one-line summary.
async fn run(
    state: &AppState,
    id: &str,
    video: PathBuf,
    mode: DescribeMode,
    updates: &mpsc::UnboundedSender<StatusUpdate>,
) -> Result<String, PipelineError> {
    let work_dir = vit_pipeline::video_dir(&state.data_dir, id);
    let progress = |stage: &str| {
        // The writer only stops once every sender is gone, so a failed send cannot happen here.
        let _ =
            updates.send(StatusUpdate { status: Status::Processing, stage: stage.to_owned(), error: None });
    };
    let client = if mode.uses_clips() { &state.describe_video } else { &state.describe };
    let config = Arc::new(PipelineConfig { mode, ..(*state.config).clone() });
    let processed = process_video(&video, &work_dir, Arc::clone(client), config, progress).await?;
    let summary = match mode {
        DescribeMode::Frames => processed.summary(),
        DescribeMode::Details => format!("{}, with details of people and vehicles", processed.summary()),
        DescribeMode::EventClips => format!("{}, from event clips", processed.summary()),
        DescribeMode::WholeVideo => format!("{}, from the whole video", processed.summary()),
    };
    let (store, video_id) = (state.store.clone(), id.to_owned());
    tokio::task::spawn_blocking(move || store_processed(&store, &video_id, &processed)).await??;
    Ok(summary)
}

/// Queues a stored video for processing and returns immediately.
///
/// `mode` says what the describing model is shown. The video's status row is updated as it
/// moves through the stages and ends as done or failed; the error text of a failure is kept
/// for the UI.
pub fn process_in_background(state: AppState, id: String, video: PathBuf, mode: DescribeMode) {
    tokio::spawn(async move {
        let (updates, writer) = status_writer(state.store.clone(), id.clone());
        let last = match state.queue.clone().acquire_owned().await {
            Err(_) => StatusUpdate {
                status: Status::Failed,
                stage: String::new(),
                error: Some("processing queue is closed".to_owned()),
            },
            Ok(_permit) => match run(&state, &id, video, mode, &updates).await {
                Ok(summary) => {
                    tracing::info!(video = %id, %summary, "processing finished");
                    StatusUpdate { status: Status::Done, stage: summary, error: None }
                }
                Err(error) => {
                    tracing::error!(video = %id, %error, "processing failed");
                    StatusUpdate {
                        status: Status::Failed,
                        stage: String::new(),
                        error: Some(error.to_string()),
                    }
                }
            },
        };
        let _ = updates.send(last);
        drop(updates);
        if let Err(error) = writer.await {
            tracing::error!(video = %id, %error, "status writer stopped unexpectedly");
        }
    });
}
