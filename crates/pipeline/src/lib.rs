//! Runs the whole chain for one video: sample frames, gate them with the
//! local detector, describe each event with the model, and store the result.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use vit_core::{SecondUnit, Shot};
pub use vit_detect::MakeOptions;
use vit_detect::{DetectError, MakeClassifier, RecordedDetector, YoloDetector, YoloOptions, save_close_up};
use vit_events::{Event, EventOptions, UnitActivity, build_events, gate_units, select_close_ups};
use vit_llm::{
    ChatClient, CloseUpImage, DescribedEvent, LlmError, Usage, describe_event, describe_event_clip,
    describe_event_details, expand_records,
};
use vit_store::{Store, StoreError, StoredEvent, Timeline, TimelineRow, UsageEntry, UsageKind};
use vit_video::{ClipOptions, PrepareOptions, VideoError, VideoInfo, cut_clip, prepare_units, unit_motion};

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

/// The local model that suggests a make for the vehicles in close-ups.
#[derive(Debug, Clone, PartialEq)]
pub struct MakeModel {
    /// ONNX image model.
    pub model: PathBuf,
    /// Labels file written next to it by the export script.
    pub labels: PathBuf,
    pub options: MakeOptions,
}

/// Detector labels of the close-ups a make is suggested for.
const MAKE_LABELS: [&str; 3] = ["car", "truck", "bus"];

/// What the describing model is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DescribeMode {
    /// One full-size frame per second of each detected event. Works with any vision model.
    Frames,
    /// Frames as in [`DescribeMode::Frames`], described with a typed list of the people,
    /// vehicles and animals in each event, helped by close-ups cut out by the detector.
    #[default]
    Details,
    /// A short video clip of each detected event. Needs a model that accepts video.
    EventClips,
    /// Clips of the whole video, with no detector step: every second is described.
    WholeVideo,
}

impl DescribeMode {
    /// Name used on the command line and in the API.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Frames => "frames",
            Self::Details => "details",
            Self::EventClips => "event-clips",
            Self::WholeVideo => "whole-video",
        }
    }

    /// Parses [`DescribeMode::as_str`] names.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        [Self::Frames, Self::Details, Self::EventClips, Self::WholeVideo]
            .into_iter()
            .find(|mode| mode.as_str() == text)
    }

    /// True if the model is sent video clips instead of frames.
    #[must_use]
    pub fn uses_clips(self) -> bool {
        matches!(self, Self::EventClips | Self::WholeVideo)
    }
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
    pub mode: DescribeMode,
    /// How clips are encoded in the clip modes.
    pub clip: ClipOptions,
    /// Most close-ups shown with one event in the details mode; 0 sends none.
    pub close_ups: usize,
    /// Detections saved by another detector, replayed in place of the detector model: for
    /// comparing detectors through the same gate and close-up rules.
    pub detections: Option<PathBuf>,
    /// Suggestions from a classifier, by close-up file name (e.g. `e_0003_1.jpg`), passed to
    /// the describing model with that close-up: for testing classifiers before porting them.
    pub hints: HashMap<String, String>,
    /// Suggests a make for the vehicles in close-ups, passed to the describing model like a
    /// hint; `None` runs without it.
    pub makes: Option<MakeModel>,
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
            mode: DescribeMode::default(),
            clip: ClipOptions::default(),
            close_ups: 6,
            detections: None,
            hints: HashMap::new(),
            makes: None,
        }
    }
}

/// Step names, in the order the pipeline runs them; also shown as progress.
pub const STEP_SAMPLE: &str = "Sampling frames";
pub const STEP_DETECT: &str = "Detecting activity";
pub const STEP_DESCRIBE: &str = "Describing events";
pub const STEP_TIMELINE: &str = "Building timeline";
pub const STEP_SAVE: &str = "Saving timeline";

/// The result of processing one video.
#[derive(Debug, Clone, PartialEq)]
pub struct Processed {
    pub info: VideoInfo,
    pub shots: Vec<Shot>,
    pub rows: Vec<TimelineRow>,
    pub events: Vec<StoredEvent>,
    /// Time, tokens and cost of each step, in the order they ran.
    pub steps: Vec<UsageEntry>,
    /// What the describing model was shown.
    pub mode: DescribeMode,
}

/// A usage entry for a processing step; `usage` is zero for steps that run locally.
fn step(name: &str, tool: &str, started: Instant, usage: Usage) -> UsageEntry {
    UsageEntry {
        kind: UsageKind::Process,
        step: name.to_owned(),
        tool: tool.to_owned(),
        seconds: started.elapsed().as_secs_f64(),
        calls: usage.calls,
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        cost_micros: usage.cost_micros,
    }
}

impl Processed {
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

/// Folder holding one video's upload and sampled frames.
#[must_use]
pub fn video_dir(data_dir: &Path, id: &str) -> PathBuf {
    data_dir.join("videos").join(id)
}

fn distinct_shots(units: &[SecondUnit]) -> Vec<Shot> {
    let mut shots: Vec<Shot> = units.iter().map(|unit| unit.shot).collect();
    shots.dedup_by_key(|shot| shot.index);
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
                entities: item.description.entities.clone(),
            }
        })
        .collect()
}

/// What the gate hands to the describing step.
struct Gated {
    events: Vec<Event>,
    /// Per unit, whether the camera moved.
    camera_moved: Vec<bool>,
    /// Per event, the close-ups to show with it; empty lists outside the details mode.
    close_ups: Vec<Vec<CloseUpImage>>,
}

/// Saves, for each event, close-ups of the people and vehicles the detector found in it.
///
/// Returns one list per event, in event order. Nothing is cut outside the details mode or
/// when `config.close_ups` is 0.
fn cut_close_ups(
    config: &PipelineConfig,
    verdicts: &[UnitActivity],
    events: &[Event],
    folder: &Path,
) -> Result<Vec<Vec<CloseUpImage>>, PipelineError> {
    if config.mode != DescribeMode::Details || config.close_ups == 0 {
        return Ok(vec![Vec::new(); events.len()]);
    }
    std::fs::create_dir_all(folder).map_err(|source| VideoError::Io { path: folder.to_owned(), source })?;
    let mut classifier = match &config.makes {
        Some(makes) if !events.is_empty() => {
            Some(MakeClassifier::load(&makes.model, &makes.labels, makes.options)?)
        }
        _ => None,
    };
    let by_unit: HashMap<usize, &UnitActivity> =
        verdicts.iter().map(|verdict| (verdict.unit, verdict)).collect();
    events
        .iter()
        .map(|event| {
            let sightings = event
                .units
                .iter()
                .filter_map(|unit| by_unit.get(unit))
                .flat_map(|verdict| &verdict.sightings);
            select_close_ups(sightings, config.close_ups)
                .into_iter()
                .enumerate()
                .map(|(number, close_up)| {
                    let name = format!("e_{:04}_{number}.jpg", event.index);
                    let path = folder.join(&name);
                    let enlarged = save_close_up(&close_up.frame.path, &close_up.bbox, &path)?;
                    let mut hint = config.hints.get(&name).cloned();
                    if let (None, Some(classifier), true) =
                        (&hint, classifier.as_mut(), MAKE_LABELS.contains(&close_up.label))
                    {
                        hint = classifier
                            .classify(&path, enlarged)?
                            .map(|(make, _)| format!("the make is probably {make}"));
                    }
                    Ok(CloseUpImage {
                        path,
                        label: close_up.label.to_owned(),
                        second: close_up.frame.second(),
                        hint,
                    })
                })
                .collect()
        })
        .collect()
}

/// Decides which units to describe and groups them into events.
///
/// A unit is kept if the detector sees activity in it or the thumbnails show
/// something large moving, which catches vehicles the detector is unsure of.
/// In whole-video mode the detector is not loaded and every unit is kept.
/// Also reports, per unit, whether the camera moved, and in the details mode cuts each
/// event's close-ups into `close_up_dir`.
fn gate(config: &PipelineConfig, units: &[SecondUnit], close_up_dir: &Path) -> Result<Gated, PipelineError> {
    let motion = unit_motion(units)?;
    let verdicts = if config.mode == DescribeMode::WholeVideo {
        units
            .iter()
            .enumerate()
            .filter_map(|(unit, item)| {
                let frame = item.frames.get(item.frames.len() / 2)?.clone();
                Some(UnitActivity { unit, active: true, frame, sightings: Vec::new() })
            })
            .collect()
    } else {
        let mut verdicts = match &config.detections {
            Some(recording) => {
                gate_units(units, &mut RecordedDetector::load(recording, config.detector.confidence)?)?
            }
            None => gate_units(units, &mut YoloDetector::load(&config.detector_model, config.detector)?)?,
        };
        for verdict in &mut verdicts {
            verdict.active |= motion.get(verdict.unit).is_some_and(|unit| unit.large_motion);
        }
        verdicts
    };
    let events = build_events(units, &verdicts, config.events);
    let close_ups = cut_close_ups(config, &verdicts, &events, close_up_dir)?;
    Ok(Gated { events, camera_moved: motion.iter().map(|unit| unit.camera_moved).collect(), close_ups })
}

/// Everything a describing task needs; shared by all events of one video.
struct DescribeJob {
    client: Arc<ChatClient>,
    units: Arc<Vec<SecondUnit>>,
    camera_moved: Arc<Vec<bool>>,
    shown: Shown,
}

/// What the model is shown of each event.
enum Shown {
    Frames,
    /// Frames plus each event's close-ups, indexed by event.
    Details(Vec<Vec<CloseUpImage>>),
    /// A clip of each event, cut from the source video into a folder.
    Clips {
        video: PathBuf,
        folder: PathBuf,
        options: ClipOptions,
    },
}

impl DescribeJob {
    async fn describe(&self, event: &Event) -> Result<vit_llm::EventDescription, PipelineError> {
        let (video, folder, options) = match &self.shown {
            Shown::Frames => {
                return Ok(describe_event(&self.client, &self.units, event, &self.camera_moved).await?);
            }
            Shown::Details(close_ups) => {
                let shown = close_ups.get(event.index).map_or(&[][..], Vec::as_slice);
                return Ok(describe_event_details(
                    &self.client,
                    &self.units,
                    event,
                    &self.camera_moved,
                    shown,
                )
                .await?);
            }
            Shown::Clips { video, folder, options } => (video, folder, options),
        };
        let span = |index: Option<&usize>| index.and_then(|i| self.units.get(*i));
        let start = span(event.units.first()).map_or(0.0, SecondUnit::t_start);
        let end = span(event.units.last()).map_or(start, SecondUnit::t_end);
        let clip = folder.join(format!("e_{:04}.mp4", event.index));
        let (source, target, options) = (video.clone(), clip.clone(), *options);
        tokio::task::spawn_blocking(move || cut_clip(&source, start, end - start, &target, options))
            .await??;
        Ok(describe_event_clip(&self.client, &self.units, event, &self.camera_moved, &clip).await?)
    }
}

async fn describe_all(
    job: DescribeJob,
    events: Vec<Event>,
    concurrency: usize,
) -> Result<Vec<DescribedEvent>, PipelineError> {
    let (job, limit) = (Arc::new(job), Arc::new(Semaphore::new(concurrency.max(1))));
    let mut tasks = JoinSet::new();
    for event in events {
        let (job, limit) = (Arc::clone(&job), Arc::clone(&limit));
        tasks.spawn(async move {
            // The semaphore is never closed, so acquiring can only fail if that invariant breaks;
            // in that case the event is described without a concurrency limit.
            let _permit = limit.acquire_owned().await.ok();
            let description = job.describe(&event).await?;
            Ok::<_, PipelineError>(DescribedEvent { event, description })
        });
    }
    let mut described = Vec::with_capacity(tasks.len());
    while let Some(joined) = tasks.join_next().await {
        described.push(joined??);
    }
    described.sort_by_key(|item| item.event.index);
    Ok(described)
}

/// What would be described, worked out without calling a model.
#[derive(Debug, Clone, PartialEq)]
pub struct GatePlan {
    /// Second of the video of every sampled unit, in order.
    pub seconds: Vec<u32>,
    /// The events, with the seconds each covers.
    pub events: Vec<Vec<u32>>,
    /// Per event, the close-ups that would be shown with it.
    pub close_ups: Vec<Vec<CloseUpImage>>,
}

/// Samples a video and runs the gate only: which seconds would be described, grouped into
/// which events, with which close-ups. Costs nothing; used to compare detectors.
///
/// Frames are kept in `work_dir/frames` and close-ups in `work_dir/closeups`.
///
/// # Errors
/// Returns a [`PipelineError`] if sampling or the detector fails.
pub async fn plan_video(
    video: &Path,
    work_dir: &Path,
    config: Arc<PipelineConfig>,
) -> Result<GatePlan, PipelineError> {
    let (video_path, frames_dir, options) = (video.to_owned(), work_dir.join("frames"), config.prepare);
    let close_up_dir = work_dir.join("closeups");
    tokio::task::spawn_blocking(move || {
        let (_, units) = prepare_units(&video_path, &frames_dir, options)?;
        let gated = gate(&config, &units, &close_up_dir)?;
        let second = |unit: &usize| units.get(*unit).map(|unit| unit.second);
        Ok(GatePlan {
            seconds: units.iter().map(|unit| unit.second).collect(),
            events: gated
                .events
                .iter()
                .map(|event| event.units.iter().filter_map(second).collect())
                .collect(),
            close_ups: gated.close_ups,
        })
    })
    .await?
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
    let mut steps = Vec::with_capacity(5);
    let detector_name =
        config.detector_model.file_stem().and_then(|name| name.to_str()).unwrap_or("detector").to_owned();

    progress(STEP_SAMPLE);
    let started = Instant::now();
    let (video_path, frames_dir, options) = (video.to_owned(), work_dir.join("frames"), config.prepare);
    let (info, units) =
        tokio::task::spawn_blocking(move || prepare_units(&video_path, &frames_dir, options)).await??;
    let units = Arc::new(units);
    steps.push(step(STEP_SAMPLE, "ffmpeg", started, Usage::default()));

    progress(STEP_DETECT);
    let started = Instant::now();
    let (gate_config, gate_units_list) = (Arc::clone(&config), Arc::clone(&units));
    let close_up_dir = work_dir.join("closeups");
    let Gated { events, camera_moved, close_ups } =
        tokio::task::spawn_blocking(move || gate(&gate_config, &gate_units_list, &close_up_dir)).await??;
    let camera_moved = Arc::new(camera_moved);
    let recorded_name = config.detections.as_deref().and_then(Path::file_stem).and_then(|name| name.to_str());
    let gate_tool = match (config.mode, recorded_name) {
        (DescribeMode::WholeVideo, _) => "not used",
        (_, Some(recording)) => recording,
        (_, None) => &detector_name,
    };
    steps.push(step(STEP_DETECT, gate_tool, started, Usage::default()));

    progress(&format!("Describing {} events", events.len()));
    let (started, before) = (Instant::now(), client.usage());
    let shown = match config.mode {
        DescribeMode::Frames => Shown::Frames,
        DescribeMode::Details => Shown::Details(close_ups),
        DescribeMode::EventClips | DescribeMode::WholeVideo => {
            let folder = work_dir.join("clips");
            std::fs::create_dir_all(&folder)
                .map_err(|source| VideoError::Io { path: folder.clone(), source })?;
            Shown::Clips { video: video.to_owned(), folder, options: config.clip }
        }
    };
    let job = DescribeJob {
        client: Arc::clone(&client),
        units: Arc::clone(&units),
        camera_moved: Arc::clone(&camera_moved),
        shown,
    };
    let described = describe_all(job, events, config.concurrency).await?;
    steps.push(step(STEP_DESCRIBE, client.model(), started, client.usage().since(before)));

    progress(STEP_TIMELINE);
    let started = Instant::now();
    let records = expand_records(&units, &described, &camera_moved, client.model())?;
    let mut in_event = vec![false; units.len()];
    for index in described.iter().flat_map(|item| &item.event.units) {
        if let Some(flag) = in_event.get_mut(*index) {
            *flag = true;
        }
    }
    let rows =
        records.into_iter().zip(in_event).map(|(record, active)| TimelineRow { record, active }).collect();
    steps.push(step(STEP_TIMELINE, "local", started, Usage::default()));
    Ok(Processed {
        info,
        shots: distinct_shots(&units),
        rows,
        events: stored_events(&units, &described),
        steps,
        mode: config.mode,
    })
}

/// Saves a processed video's timeline and the usage of each step to the knowledge base.
///
/// This is blocking; call it off the async runtime.
///
/// # Errors
/// Returns [`PipelineError::Store`] if the video is unknown or the write fails.
pub fn store_processed(store: &Store, video_id: &str, processed: &Processed) -> Result<(), PipelineError> {
    let started = Instant::now();
    let timeline = Timeline {
        size: (processed.info.width, processed.info.height),
        mode: processed.mode.as_str(),
        shots: &processed.shots,
        events: &processed.events,
        rows: &processed.rows,
    };
    store.save_timeline(video_id, processed.info.duration, &timeline)?;
    let mut steps = processed.steps.clone();
    steps.push(step(STEP_SAVE, "sqlite", started, Usage::default()));
    Ok(store.record_usage(video_id, &steps)?)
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
    fn mode_names_parse_back_and_only_the_clip_modes_use_clips() {
        let modes =
            [DescribeMode::Frames, DescribeMode::Details, DescribeMode::EventClips, DescribeMode::WholeVideo];
        for mode in modes {
            assert_eq!(DescribeMode::parse(mode.as_str()), Some(mode));
        }
        assert_eq!(modes.map(DescribeMode::uses_clips), [false, false, true, true]);
        assert_eq!(DescribeMode::parse("other"), None);
    }

    #[test]
    fn close_ups_are_cut_only_in_the_details_mode_and_only_when_asked_for() {
        let events = [Event { index: 0, shot: 0, units: vec![0], frames: Vec::new() }];
        let folder = std::env::temp_dir().join(format!("vit-pipeline-close-ups-{}", std::process::id()));
        let mut config = PipelineConfig::new(PathBuf::from("detector.onnx"));
        config.mode = DescribeMode::Frames;
        let cut = |config: &PipelineConfig| cut_close_ups(config, &[], &events, &folder);
        assert_eq!(cut(&config).expect("nothing to cut"), vec![Vec::new()]);
        config.mode = DescribeMode::Details;
        config.close_ups = 0;
        assert_eq!(cut(&config).expect("nothing to cut"), vec![Vec::new()]);
        assert!(!folder.exists(), "no folder is made when no close-ups are wanted");
        config.close_ups = 6;
        assert_eq!(cut(&config).expect("no detections, so nothing to cut"), vec![Vec::new()]);
        std::fs::remove_dir_all(&folder).expect("invariant: temp dir is removable");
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
                entities: Vec::new(),
            },
        }];
        let stored = stored_events(&units, &described);
        assert_eq!((stored[0].t_start, stored[0].t_end), (3.0, 9.5));
        assert_eq!(stored[0].lighting, vit_core::Lighting::NightIr);
    }
}
