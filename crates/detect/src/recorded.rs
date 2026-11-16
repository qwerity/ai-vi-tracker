use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;
use vit_core::Frame;

use crate::decode::COCO_CLASSES;
use crate::{DetectError, Detection, FrameDetector};

#[derive(Deserialize)]
struct RecordedBox {
    label: String,
    confidence: f32,
    bbox: [f32; 4],
}

#[derive(Deserialize)]
struct Recording {
    frames: HashMap<String, Vec<RecordedBox>>,
}

/// Detections saved to a file by another detector, replayed frame by frame.
///
/// This lets any detector be compared through the same gate and close-up rules without
/// porting it first. The file is JSON: `{"frames": {"f_000001.jpg": [{"label": "person",
/// "confidence": 0.8, "bbox": [x1, y1, x2, y2]}]}}`, keyed by frame file name, with boxes as
/// fractions of the frame size. Labels outside the COCO class names are dropped.
pub struct RecordedDetector {
    frames: HashMap<String, Vec<Detection>>,
}

impl RecordedDetector {
    /// Reads a recording, keeping detections that score at least `min_confidence`.
    ///
    /// # Errors
    /// Returns [`DetectError::Recorded`] if the file cannot be read or is not a recording.
    pub fn load(path: &Path, min_confidence: f32) -> Result<Self, DetectError> {
        let failed = |message: String| DetectError::Recorded { path: path.display().to_string(), message };
        let text = std::fs::read_to_string(path).map_err(|error| failed(error.to_string()))?;
        let recording: Recording = serde_json::from_str(&text).map_err(|error| failed(error.to_string()))?;
        let frames = recording
            .frames
            .into_iter()
            .map(|(name, boxes)| {
                let detections = boxes
                    .into_iter()
                    .filter(|recorded| recorded.confidence >= min_confidence)
                    .filter_map(|recorded| {
                        let label = COCO_CLASSES.iter().find(|class| **class == recorded.label)?;
                        Some(Detection { label, confidence: recorded.confidence, bbox: recorded.bbox })
                    })
                    .collect();
                (name, detections)
            })
            .collect();
        Ok(Self { frames })
    }
}

impl FrameDetector for RecordedDetector {
    /// Returns what was recorded for the frame with this file name.
    ///
    /// A frame the recording does not list is an error: it means the recording was made
    /// from another video or another sampling rate.
    fn detect(&mut self, frame: &Frame) -> Result<Vec<Detection>, DetectError> {
        let name = frame.path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
        self.frames.get(name).cloned().ok_or_else(|| DetectError::Recorded {
            path: frame.path.display().to_string(),
            message: "the recording has no entry for this frame".to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn a_recording_is_replayed_by_frame_name_and_filtered() {
        let folder = std::env::temp_dir().join(format!("vit-recorded-{}", std::process::id()));
        std::fs::create_dir_all(&folder).expect("invariant: temp dir is writable");
        let file = folder.join("boxes.json");
        let text = r#"{"model": "any", "frames": {
            "f_000001.jpg": [{"label": "person", "confidence": 0.8, "bbox": [0.1, 0.2, 0.3, 0.4]},
                             {"label": "car", "confidence": 0.05, "bbox": [0.0, 0.0, 0.5, 0.5]},
                             {"label": "unicorn", "confidence": 0.9, "bbox": [0.0, 0.0, 0.5, 0.5]}],
            "f_000002.jpg": []}}"#;
        std::fs::write(&file, text).expect("invariant: temp file is writable");
        let mut detector = RecordedDetector::load(&file, 0.1).expect("recording loads");
        let frame = |name: &str| Frame { time: 0.0, path: PathBuf::from("frames").join(name) };
        let seen = detector.detect(&frame("f_000001.jpg")).expect("frame is recorded");
        assert_eq!(seen.iter().map(|d| d.label).collect::<Vec<_>>(), vec!["person"]);
        assert!(detector.detect(&frame("f_000002.jpg")).expect("frame is recorded").is_empty());
        assert!(matches!(detector.detect(&frame("f_000003.jpg")), Err(DetectError::Recorded { .. })));
        assert!(matches!(
            RecordedDetector::load(&folder.join("missing.json"), 0.1),
            Err(DetectError::Recorded { .. })
        ));
        std::fs::remove_dir_all(&folder).expect("invariant: temp dir is removable");
    }
}
