use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::{VideoError, path_str, run_tool};

/// Basic properties of a video file's first video stream.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoInfo {
    pub path: PathBuf,
    pub duration: f64,
    pub fps: f64,
    pub width: u32,
    pub height: u32,
}

#[derive(Deserialize)]
struct ProbeOutput {
    #[serde(default)]
    streams: Vec<ProbeStream>,
    format: Option<ProbeFormat>,
}

#[derive(Deserialize)]
struct ProbeStream {
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
}

#[derive(Deserialize)]
struct ProbeFormat {
    duration: Option<String>,
}

/// Reads duration, frame rate and resolution of a video.
///
/// # Errors
/// Returns [`VideoError::NotFound`] for a missing file and
/// [`VideoError::BadMetadata`] when there is no usable video stream.
pub fn probe(path: &Path) -> Result<VideoInfo, VideoError> {
    if !path.is_file() {
        return Err(VideoError::NotFound(path.to_owned()));
    }
    let output = run_tool(
        "ffprobe",
        &[
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate:format=duration",
            "-of",
            "json",
            path_str(path)?,
        ],
    )?;
    parse_probe(path, &output.stdout).ok_or_else(|| VideoError::BadMetadata(path.to_owned()))
}

fn parse_probe(path: &Path, json: &[u8]) -> Option<VideoInfo> {
    let parsed: ProbeOutput = serde_json::from_slice(json).ok()?;
    let stream = parsed.streams.first()?;
    let duration: f64 = parsed.format?.duration?.parse().ok()?;
    let fps = parse_rate(stream.r_frame_rate.as_deref()?)?;
    (duration > 0.0).then_some(VideoInfo {
        path: path.to_owned(),
        duration,
        fps,
        width: stream.width?,
        height: stream.height?,
    })
}

fn parse_rate(text: &str) -> Option<f64> {
    let (numerator, denominator) = text.split_once('/').unwrap_or((text, "1"));
    let (numerator, denominator): (f64, f64) = (numerator.parse().ok()?, denominator.parse().ok()?);
    (denominator > 0.0 && numerator > 0.0).then(|| numerator / denominator)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fraction_and_plain_rates() {
        assert_eq!(parse_rate("30/1"), Some(30.0));
        assert_eq!(parse_rate("30000/1001").map(|r| (r * 100.0).round()), Some(2997.0));
        assert_eq!(parse_rate("25"), Some(25.0));
        assert_eq!(parse_rate("0/0"), None);
    }

    #[test]
    fn parses_ffprobe_json_and_rejects_incomplete_output() {
        let json = br#"{"streams":[{"width":640,"height":360,"r_frame_rate":"30/1"}],
            "format":{"duration":"49.366667"}}"#;
        let info = parse_probe(Path::new("v.mp4"), json).expect("invariant: complete fixture");
        assert_eq!((info.width, info.height, info.fps), (640, 360, 30.0));
        assert!(parse_probe(Path::new("v.mp4"), br#"{"streams":[],"format":{}}"#).is_none());
    }

    #[test]
    fn missing_file_is_reported() {
        let error = probe(Path::new("/nonexistent/video.mp4")).expect_err("file does not exist");
        assert!(matches!(error, VideoError::NotFound(_)));
    }
}
