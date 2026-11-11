//! Runs the whole chain for one video: sample frames, gate them with the
//! local detector, describe each event with the model, and store the result.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use vit_core::{SecondRecord, SecondUnit, Shot};
use vit_detect::{DetectError, YoloDetector, YoloOptions};
use vit_events::{Event, EventOptions, build_events, gate_units};
use vit_llm::{ChatClient, DescribedEvent, LlmError, describe_event, expand_records};
use vit_store::{Store, StoreError, StoredEvent, Timeline, TimelineRow};
use vit_video::{PrepareOptions, VideoError, VideoInfo, prepare_units, unit_motion};

/// Errors from processing a video.
#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error(transparent)]
    Video(#[from] VideoError),
    #[error(transparent)]
    Detect(#[from] DetectError),
    #[error(transparent)]
    Llm(#[from] LlmError),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error("background task failed: {0}")]
    Task(#[from] tokio::task::JoinError),
}

/// Settings for [`process_video`].
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineConfig {
    /// ONNX detector model.
    pub detector_model: PathBuf,
    pub prepare: PrepareOptions,
    pub detector: YoloOptions,
    pub events: EventOptions,
    /// Events described at the same time.
    pub concurrency: usize,
}

impl PipelineConfig {
    /// Default settings with the given detector model.
    #[must_use]
    pub fn new(detector_model: PathBuf) -> Self {
        Self {
            detector_model,
            prepare: PrepareOptions::default(),
            detector: YoloOptions::default(),
            events: EventOptions::default(),
            concurrency: 4,
        }
    }
}

/// The result of processing one video.
#[derive(Debug, Clone, PartialEq)]
pub struct Processed {
    pub info: VideoInfo,
    pub shots: Vec<Shot>,
    pub rows: Vec<TimelineRow>,
    pub events: Vec<StoredEvent>,
}

impl Processed {
    /// The timeline records without the gate verdicts.
    #[must_use]
    pub fn records(&self) -> Vec<SecondRecord> {
        self.rows.iter().map(|row| row.record.clone()).collect()
    }

    /// One-line outcome shown to the user, e.g. "4 events; 44 of 52 seconds described".
    #[must_use]
    pub fn summary(&self) -> String {
        let described = self.rows.iter().filter(|row| row.active).count();
        format!("{} events; {described} of {} seconds described", self.events.len(), self.rows.len())
    }
}

/// Returns a video id that sorts by creation time; `sequence` separates ids made in the same millisecond.
#[must_use]
pub fn new_video_id(sequence: u64) -> String {
    let millis = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |elapsed| elapsed.as_millis());
    format!("{millis:012x}{:04x}", sequence & 0xffff)
}

fn distinct_shots(units: &[SecondUnit]) -> Vec<Shot> {
    let mut shots: Vec<Shot> = Vec::new();
    for unit in units {
        if shots.last().is_none_or(|last| last.index != unit.shot.index) {
            shots.push(unit.shot);
        }
    }
    shots
}

fn stored_events(units: &[SecondUnit], described: &[DescribedEvent]) -> Vec<StoredEvent> {
    described
        .iter()
        .map(|item| {
            let unit = |index: Option<&usize>| index.and_then(|i| units.get(*i));
            StoredEvent {
                index: item.event.index,
                shot: item.event.shot,
                t_start: unit(item.event.units.first()).map_or(0.0, SecondUnit::t_start),
                t_end: unit(item.event.units.last()).map_or(0.0, SecondUnit::t_end),
                summary: item.description.summary.clone(),
                environment: item.description.environment.clone(),
                lighting: item.description.lighting,
                camera_name: item.description.camera_name.clone(),
                left_behind: item.description.left_items(),
                removed: item.description.removed_items(),
            }
        })
        .collect()
}

/// Decides which units to describe and groups them into events.
///
/// A unit is kept if the detector sees activity in it or the thumbnails show
/// something large moving, which catches vehicles the detector is unsure of.
/// Also returns, per unit, whether the camera moved.
fn gate(config: &PipelineConfig, units: &[SecondUnit]) -> Result<(Vec<Event>, Vec<bool>), PipelineError> {
    let motion = unit_motion(units)?;
    let mut detector = YoloDetector::load(&config.detector_model, config.detector)?;
    let mut verdicts = gate_units(units, &mut detector)?;
    for verdict in &mut verdicts {
        verdict.active |= motion.get(verdict.unit).is_some_and(|unit| unit.large_motion);
    }
    let events = build_events(units, &verdicts, config.events);
    Ok((events, motion.iter().map(|unit| unit.camera_moved).collect()))
}

async fn describe_all(
    client: &Arc<ChatClient>,
    units: &Arc<Vec<SecondUnit>>,
    camera_moved: &Arc<Vec<bool>>,
    events: Vec<Event>,
    concurrency: usize,
) -> Result<Vec<DescribedEvent>, PipelineError> {
    let limit = Arc::new(Semaphore::new(concurrency.max(1)));
    let mut tasks = JoinSet::new();
    for event in events {
        let (client, units, limit) = (Arc::clone(client), Arc::clone(units), Arc::clone(&limit));
        let camera_moved = Arc::clone(camera_moved);
        tasks.spawn(async move {
            // The semaphore is never closed, so acquiring can only fail if that invariant breaks;
            // in that case the event is described without a concurrency limit.
            let _permit = limit.acquire_owned().await.ok();
            let description = describe_event(&client, &units, &event, &camera_moved).await?;
            Ok::<_, LlmError>(DescribedEvent { event, description })
        });
    }
    let mut described = Vec::with_capacity(tasks.len());
    while let Some(joined) = tasks.join_next().await {
        described.push(joined??);
    }
    described.sort_by_key(|item| item.event.index);
    Ok(described)
}

/// Processes one video into a timeline.
///
/// `progress` is called with a short description at the start of each stage.
/// Frame sampling and detection run on blocking threads; events are described
/// concurrently, up to `config.concurrency` at a time.
///
/// # Errors
/// Returns a [`PipelineError`] from whichever stage fails.
pub async fn process_video(
    video: &Path,
    work_dir: &Path,
    client: Arc<ChatClient>,
    config: Arc<PipelineConfig>,
    progress: impl Fn(&str) + Send + Sync,
) -> Result<Processed, PipelineError> {
    progress("Sampling frames");
    let (video_path, frames_dir, options) = (video.to_owned(), work_dir.join("frames"), config.prepare);
    let (info, units) =
        tokio::task::spawn_blocking(move || prepare_units(&video_path, &frames_dir, options)).await??;
    let units = Arc::new(units);

    progress("Detecting activity");
    let (gate_config, gate_units_list) = (Arc::clone(&config), Arc::clone(&units));
    let (events, camera_moved) =
        tokio::task::spawn_blocking(move || gate(&gate_config, &gate_units_list)).await??;
    let camera_moved = Arc::new(camera_moved);

    progress(&format!("Describing {} events", events.len()));
    let described = describe_all(&client, &units, &camera_moved, events, config.concurrency).await?;

    progress("Building timeline");
    let records = expand_records(&units, &described, &camera_moved, client.model())?;
    let mut in_event = vec![false; units.len()];
    for index in described.iter().flat_map(|item| &item.event.units) {
        if let Some(flag) = in_event.get_mut(*index) {
            *flag = true;
        }
    }
    let rows =
        records.into_iter().zip(in_event).map(|(record, active)| TimelineRow { record, active }).collect();
    Ok(Processed { info, shots: distinct_shots(&units), rows, events: stored_events(&units, &described) })
}

/// Saves a processed video's timeline to the knowledge base.
///
/// This is blocking; call it off the async runtime.
///
/// # Errors
/// Returns [`PipelineError::Store`] if the video is unknown or the write fails.
pub fn store_processed(store: &Store, video_id: &str, processed: &Processed) -> Result<(), PipelineError> {
    let timeline = Timeline { shots: &processed.shots, events: &processed.events, rows: &processed.rows };
    Ok(store.save_timeline(video_id, processed.info.duration, &timeline)?)
}

#[cfg(test)]
mod tests {
    use vit_core::Frame;

    use super::*;

    fn unit(second: u32, shot: Shot) -> SecondUnit {
        SecondUnit {
            second,
            shot,
            frames: vec![Frame { time: f64::from(second), path: PathBuf::from("f.jpg") }],
        }
    }

    #[test]
    fn video_ids_are_sixteen_hex_digits_and_keep_the_sequence() {
        let id = new_video_id(0x1_0002);
        assert_eq!(id.len(), 16);
        assert!(id.ends_with("0002"));
        assert!(id.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn shots_are_listed_once_in_order() {
        let (a, b) = (Shot { index: 0, start: 0.0, end: 2.0 }, Shot { index: 1, start: 2.0, end: 3.0 });
        let units = [unit(0, a), unit(1, a), unit(2, b)];
        assert_eq!(distinct_shots(&units), vec![a, b]);
    }

    #[test]
    fn stored_events_take_their_span_from_the_first_and_last_unit() {
        let shot = Shot { index: 0, start: 0.0, end: 9.5 };
        let units: Vec<_> = (0..10).map(|s| unit(s, shot)).collect();
        let described = [DescribedEvent {
            event: Event { index: 0, shot: 0, units: vec![3, 4, 9], frames: Vec::new() },
            description: vit_llm::EventDescription {
                summary: "s".to_owned(),
                environment: "e".to_owned(),
                lighting: vit_core::Lighting::NightIr,
                camera_name: None,
                left_behind: vec![vit_llm::SceneChange { item: "bag".to_owned(), second: 4 }],
                removed: Vec::new(),
                seconds: Vec::new(),
            },
        }];
        let stored = stored_events(&units, &described);
        assert_eq!((stored[0].t_start, stored[0].t_end), (3.0, 9.5));
        assert_eq!(stored[0].lighting, vit_core::Lighting::NightIr);
    }
}
