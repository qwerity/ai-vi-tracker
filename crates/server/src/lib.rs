//! Local web server: upload a video, watch it being processed, browse its
//! timeline and ask questions about it.

mod error;
mod jobs;
mod routes;
mod usage;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock};

use tokio::sync::{Mutex, Semaphore};
use vit_find::DecisionClient;
use vit_llm::ChatClient;
use vit_pipeline::PipelineConfig;
use vit_store::Store;

pub use jobs::{new_video_id, process_in_background};
pub use routes::router;
pub use usage::{Report, Totals, VideoReport, WorkflowStep, build_report, workflow};

/// Shared state of the server; cheap to clone.
#[derive(Clone)]
pub struct AppState {
    pub store: Store,
    /// Uploaded videos and their frames live under this directory.
    pub data_dir: PathBuf,
    /// Model client used to describe events.
    pub describe: Arc<ChatClient>,
    /// Model client used to describe events from video clips; it must accept video.
    pub describe_video: Arc<ChatClient>,
    /// Model client used to answer questions; replaced when another model is chosen in the UI.
    ask: Arc<RwLock<Arc<ChatClient>>>,
    pub config: Arc<PipelineConfig>,
    /// One video is processed at a time; the detector uses all cores.
    pub queue: Arc<Semaphore>,
    pub counter: Arc<AtomicU64>,
    /// Decision models available for finding moments; empty if no key for one is configured.
    pub finders: Arc<Vec<DecisionClient>>,
    /// Held while a question is answered, so its usage can be read off the shared client.
    pub ask_meter: Arc<Mutex<()>>,
}

impl AppState {
    /// Builds the state with an empty processing queue.
    #[must_use]
    pub fn new(
        store: Store,
        data_dir: PathBuf,
        describe: Arc<ChatClient>,
        ask: Arc<ChatClient>,
        config: Arc<PipelineConfig>,
    ) -> Self {
        Self {
            store,
            data_dir,
            describe_video: Arc::clone(&describe),
            describe,
            ask: Arc::new(RwLock::new(ask)),
            config,
            queue: Arc::new(Semaphore::new(1)),
            counter: Arc::new(AtomicU64::new(0)),
            finders: Arc::new(Vec::new()),
            ask_meter: Arc::new(Mutex::new(())),
        }
    }
}

impl AppState {
    /// Uses `client` for uploads described from video clips.
    #[must_use]
    pub fn with_video_describer(mut self, client: Arc<ChatClient>) -> Self {
        self.describe_video = client;
        self
    }

    /// Makes these decision models available for finding moments.
    #[must_use]
    pub fn with_finders(mut self, finders: Vec<DecisionClient>) -> Self {
        self.finders = Arc::new(finders);
        self
    }

    /// The client currently used to answer questions.
    #[must_use]
    pub fn ask_client(&self) -> Arc<ChatClient> {
        // A poisoned lock still holds a valid client: writers only swap the pointer.
        Arc::clone(&self.ask.read().unwrap_or_else(std::sync::PoisonError::into_inner))
    }

    /// Switches question answering to `client`.
    pub fn set_ask_client(&self, client: Arc<ChatClient>) {
        *self.ask.write().unwrap_or_else(std::sync::PoisonError::into_inner) = client;
    }
}

/// Setting under which the model chosen for answering questions is saved.
pub(crate) const ASK_MODEL_SETTING: &str = "ask_model";

/// Applies the question model saved by an earlier run, if there is one.
async fn restore_ask_model(state: &AppState) {
    let store = state.store.clone();
    let saved = tokio::task::spawn_blocking(move || store.setting(ASK_MODEL_SETTING)).await;
    let Ok(Ok(Some(model))) = saved else { return };
    if model == state.ask_client().model() {
        return;
    }
    match state.ask_client().with_model(&model) {
        Ok(client) => {
            tracing::info!(%model, "answering questions with the model chosen earlier");
            state.set_ask_client(Arc::new(client));
        }
        Err(error) => tracing::error!(%error, %model, "could not restore the saved question model"),
    }
}

/// Serves the UI and API on `address` until the process is stopped.
///
/// Videos left half-processed by an earlier run are marked failed first.
///
/// # Errors
/// Returns an I/O error if the address cannot be bound or the server stops abnormally.
pub async fn serve(state: AppState, address: SocketAddr) -> std::io::Result<()> {
    let store = state.store.clone();
    match tokio::task::spawn_blocking(move || store.fail_interrupted()).await {
        Ok(Ok(count)) if count > 0 => tracing::warn!(count, "marked interrupted videos as failed"),
        Ok(Ok(_)) => {}
        Ok(Err(error)) => tracing::error!(%error, "could not check for interrupted videos"),
        Err(error) => tracing::error!(%error, "startup task failed"),
    }
    restore_ask_model(&state).await;
    let listener = tokio::net::TcpListener::bind(address).await?;
    tracing::info!("listening on http://{address}");
    axum::serve(listener, router(state)).await
}
