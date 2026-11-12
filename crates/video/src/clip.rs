use std::path::Path;

use crate::{VideoError, path_str, run_tool};

/// How a clip is re-encoded before it is sent to a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClipOptions {
    /// Frames per second kept in the clip.
    pub fps: u32,
    /// Clips wider than this are downscaled.
    pub max_width: u32,
    /// H.264 quality: lower is better and larger. 26 shows no visible loss on CCTV footage.
    pub crf: u32,
}

impl Default for ClipOptions {
    fn default() -> Self {
        Self { fps: 5, max_width: 1920, crf: 26 }
    }
}

/// Cuts `duration` seconds starting at `start` out of a video into a small silent MP4.
///
/// Camera files are far larger than a model needs: at the default settings a 20 Mbit/s
/// recording shrinks about sevenfold with the picture size unchanged.
///
/// # Errors
/// Returns [`VideoError::InvalidArgument`] for a negative start, a non-positive duration or
/// zero settings, and a tool error if ffmpeg fails.
pub fn cut_clip(
    video: &Path,
    start: f64,
    duration: f64,
    out: &Path,
    options: ClipOptions,
) -> Result<(), VideoError> {
    if !(start >= 0.0 && duration > 0.0) || options.fps == 0 || options.max_width == 0 {
        return Err(VideoError::InvalidArgument("clip needs a start at or after 0 and a positive length"));
    }
    let filter = format!("fps={},scale='min({},iw)':-2", options.fps, options.max_width);
    run_tool(
        "ffmpeg",
        &[
            "-hide_banner",
            "-nostdin",
            "-y",
            "-ss",
            &format!("{start:.3}"),
            "-t",
            &format!("{duration:.3}"),
            "-i",
            path_str(video)?,
            "-an",
            "-vf",
            &filter,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            &options.crf.to_string(),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            path_str(out)?,
        ],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonsense_ranges_and_settings_are_rejected_before_ffmpeg_runs() {
        let (video, out) = (Path::new("missing.mp4"), Path::new("out.mp4"));
        for (start, duration, fps) in [(-1.0, 5.0, 5), (0.0, 0.0, 5), (f64::NAN, 5.0, 5), (0.0, 5.0, 0)] {
            let options = ClipOptions { fps, ..ClipOptions::default() };
            assert!(matches!(
                cut_clip(video, start, duration, out, options),
                Err(VideoError::InvalidArgument(_))
            ));
        }
    }
}
