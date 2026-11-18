//! Local object detection used to decide which seconds are worth describing.

mod closeup;
mod decode;
mod makes;
mod recorded;
mod yolo;

use vit_core::Frame;

pub use closeup::save_close_up;
pub use decode::{COCO_CLASSES, Letterbox, decode_predictions};
pub use makes::{MakeClassifier, MakeOptions};
pub use recorded::RecordedDetector;
pub use yolo::{YoloDetector, YoloOptions};

/// Errors from loading or running the detector.
#[derive(Debug, thiserror::Error)]
pub enum DetectError {
    #[error("cannot load detector model {path}: {message}")]
    Load { path: String, message: String },
    #[error("cannot read frame {path}: {message}")]
    Image { path: String, message: String },
    #[error("cannot save close-up {path}: {message}")]
    CloseUp { path: String, message: String },
    #[error("cannot use recorded detections {path}: {message}")]
    Recorded { path: String, message: String },
    #[error("detector inference failed: {0}")]
    Inference(String),
    #[error("unexpected detector output shape {0:?}")]
    OutputShape(Vec<i64>),
}

/// Reads a saved frame as an RGB picture.
fn open_rgb(path: &std::path::Path) -> Result<image::RgbImage, DetectError> {
    let opened = image::open(path).map_err(|error| DetectError::Image {
        path: path.display().to_string(),
        message: error.to_string(),
    })?;
    Ok(opened.into_rgb8())
}

/// One detected object; `bbox` is `[x1, y1, x2, y2]` as fractions of the frame size.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub label: &'static str,
    pub confidence: f32,
    pub bbox: [f32; 4],
}

impl Detection {
    /// Share of the frame the box covers, in [0, 1].
    #[must_use]
    pub fn area(&self) -> f32 {
        box_area(&self.bbox)
    }
}

/// Area of an `[x1, y1, x2, y2]` box; zero for an inverted box.
#[must_use]
pub fn box_area(bbox: &[f32; 4]) -> f32 {
    (bbox[2] - bbox[0]).max(0.0) * (bbox[3] - bbox[1]).max(0.0)
}

/// Intersection over union of two boxes, in [0, 1].
#[must_use]
pub fn overlap(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let width = a[2].min(b[2]) - a[0].max(b[0]);
    let height = a[3].min(b[3]) - a[1].max(b[1]);
    if width <= 0.0 || height <= 0.0 {
        return 0.0;
    }
    let shared = width * height;
    shared / (box_area(a) + box_area(b) - shared)
}

/// Anything that can list the objects in a frame.
pub trait FrameDetector {
    /// Returns the detections for one frame.
    ///
    /// # Errors
    /// Returns a [`DetectError`] if the frame cannot be read or inference fails.
    fn detect(&mut self, frame: &Frame) -> Result<Vec<Detection>, DetectError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_of_identical_disjoint_and_half_shifted_boxes() {
        let a = [0.0, 0.0, 0.5, 0.5];
        assert!((overlap(&a, &a) - 1.0).abs() < 1e-6);
        assert_eq!(overlap(&a, &[0.6, 0.6, 0.9, 0.9]), 0.0);
        let shifted = [0.25, 0.0, 0.75, 0.5];
        assert!((overlap(&a, &shifted) - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn area_is_never_negative() {
        let inverted = Detection { label: "person", confidence: 0.5, bbox: [0.5, 0.5, 0.4, 0.4] };
        assert_eq!(inverted.area(), 0.0);
    }
}
