//! Video metadata, shot segmentation and frame sampling.
//!
//! All decoding is delegated to the `ffmpeg` and `ffprobe` binaries, which
//! must be on `PATH`.

mod clip;
mod frames;
mod motion;
mod probe;
mod shots;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

pub use clip::{ClipOptions, cut_clip};
pub use frames::{extract_frames, group_by_second};
pub use motion::{THUMB_SIZE, Thumb, UnitMotion, camera_shift, largest_moving_blob, thumb_path, unit_motion};
pub use probe::{VideoInfo, probe};
pub use shots::{MIN_SHOT_SECONDS, build_shots, detect_cuts};
use vit_core::SecondUnit;

/// Errors from reading or processing a video.
#[derive(Debug, thiserror::Error)]
pub enum VideoError {
    #[error("video not found: {0}")]
    NotFound(PathBuf),
    #[error("{0} is not installed or not on PATH")]
    ToolMissing(&'static str),
    #[error("{tool} failed: {message}")]
    ToolFailed { tool: &'static str, message: String },
    #[error("no video stream or incomplete metadata in {0}")]
    BadMetadata(PathBuf),
    #[error("no frames extracted from {0}")]
    NoFrames(PathBuf),
    #[error("invalid argument: {0}")]
    InvalidArgument(&'static str),
    #[error("file system error at {path}: {source}")]
    Io { path: PathBuf, source: std::io::Error },
}

/// Sampling and segmentation settings for [`prepare_units`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrepareOptions {
    /// Frames sampled for each second of video.
    pub per_second: u32,
    /// Scene-change sensitivity in (0, 1); lower reports more cuts. 0.3 is a compromise:
    /// it splits a stepping pan-tilt camera's jumps into extra shots, while 0.45 misses
    /// most cuts between similar views of the same street.
    pub cut_threshold: f64,
    /// Frames wider than this are downscaled.
    pub max_width: u32,
}

impl Default for PrepareOptions {
    fn default() -> Self {
        Self { per_second: 5, cut_threshold: 0.3, max_width: 1920 }
    }
}

/// Probes a video, splits it into shots and samples frames for every second.
///
/// # Errors
/// Returns a [`VideoError`] if the file is unreadable or ffmpeg fails.
pub fn prepare_units(
    video: &Path,
    frames_dir: &Path,
    options: PrepareOptions,
) -> Result<(VideoInfo, Vec<SecondUnit>), VideoError> {
    let info = probe(video)?;
    // Cut detection and frame sampling each decode the whole video; run them side by side.
    let (cuts, frames) = std::thread::scope(|scope| {
        let cuts = scope.spawn(|| detect_cuts(video, options.cut_threshold));
        let frames = extract_frames(&info, frames_dir, options.per_second, options.max_width);
        (cuts.join(), frames)
    });
    let cuts = cuts.map_err(|_| VideoError::ToolFailed {
        tool: "ffmpeg",
        message: "cut detection thread panicked".to_owned(),
    })??;
    let shots = build_shots(info.duration, &cuts)?;
    Ok((info, group_by_second(&frames?, &shots)))
}

fn run_tool(tool: &'static str, args: &[&str]) -> Result<Output, VideoError> {
    let output = Command::new(tool).args(args).output().map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            VideoError::ToolMissing(tool)
        } else {
            VideoError::ToolFailed { tool, message: error.to_string() }
        }
    })?;
    if output.status.success() {
        return Ok(output);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let start = stderr.char_indices().rev().nth(499).map_or(0, |(index, _)| index);
    Err(VideoError::ToolFailed { tool, message: stderr[start..].trim().to_owned() })
}

fn io_error(path: &Path, source: std::io::Error) -> VideoError {
    VideoError::Io { path: path.to_owned(), source }
}

fn path_str(path: &Path) -> Result<&str, VideoError> {
    path.to_str().ok_or(VideoError::InvalidArgument("path is not valid UTF-8"))
}
