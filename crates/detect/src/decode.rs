//! Turning raw YOLO output into detections: score filtering, undoing the
//! letterbox and class-wise non-maximum suppression.

use crate::{Detection, overlap};

/// The 80 COCO class names, in model output order.
pub const COCO_CLASSES: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

/// How a frame was scaled and padded to fit the model input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Letterbox {
    /// Factor from source pixels to model pixels.
    pub scale: f32,
    /// Padding added on the left and top, in model pixels.
    pub pad_x: f32,
    pub pad_y: f32,
    /// Source frame size in pixels.
    pub source_width: f32,
    pub source_height: f32,
}

impl Letterbox {
    /// Computes the letterbox that fits a source frame into a model input, centred.
    #[must_use]
    pub fn fit(source: (u32, u32), input: (u32, u32)) -> Self {
        let (sw, sh) = (source.0 as f32, source.1 as f32);
        let scale = (input.0 as f32 / sw).min(input.1 as f32 / sh);
        Self {
            scale,
            pad_x: (input.0 as f32 - sw * scale) / 2.0,
            pad_y: (input.1 as f32 - sh * scale) / 2.0,
            source_width: sw,
            source_height: sh,
        }
    }

    fn to_fraction(self, model_box: [f32; 4]) -> [f32; 4] {
        let x = |v: f32| ((v - self.pad_x) / self.scale / self.source_width).clamp(0.0, 1.0);
        let y = |v: f32| ((v - self.pad_y) / self.scale / self.source_height).clamp(0.0, 1.0);
        [x(model_box[0]), y(model_box[1]), x(model_box[2]), y(model_box[3])]
    }
}

/// Decodes a YOLO output tensor of shape `[4 + classes, anchors]` (row-major).
///
/// Rows 0–3 hold box centre x, centre y, width and height in model pixels;
/// the remaining rows hold one score per class. Boxes scoring below
/// `confidence` are dropped, then overlapping boxes of the same class are
/// reduced to the best one.
///
/// Returns an empty list if `output` is shorter than `(4 + classes) * anchors`.
#[must_use]
pub fn decode_predictions(
    output: &[f32],
    anchors: usize,
    letterbox: Letterbox,
    confidence: f32,
    nms_overlap: f32,
) -> Vec<Detection> {
    let classes = COCO_CLASSES.len();
    if anchors == 0 || output.len() < (4 + classes) * anchors {
        return Vec::new();
    }
    // Best class per anchor, sweeping one class row at a time: each row is contiguous in memory.
    let mut best = vec![(f32::MIN, 0_usize); anchors];
    for (class, scores) in output[4 * anchors..(4 + classes) * anchors].chunks_exact(anchors).enumerate() {
        for (slot, score) in best.iter_mut().zip(scores) {
            if *score > slot.0 {
                *slot = (*score, class);
            }
        }
    }
    let at = |row: usize, anchor: usize| output[row * anchors + anchor];
    let mut candidates: Vec<Detection> = best
        .iter()
        .enumerate()
        .filter(|(_, (score, _))| *score >= confidence)
        .map(|(anchor, (score, class))| {
            let (cx, cy, w, h) = (at(0, anchor), at(1, anchor), at(2, anchor), at(3, anchor));
            let bbox = letterbox.to_fraction([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]);
            Detection { label: COCO_CLASSES[*class], confidence: *score, bbox }
        })
        .collect();
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Detection> = Vec::new();
    for candidate in candidates {
        let duplicate = kept
            .iter()
            .any(|k| k.label == candidate.label && overlap(&k.bbox, &candidate.bbox) > nms_overlap);
        if !duplicate {
            kept.push(candidate);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUT: (u32, u32) = (1920, 1088);

    fn tensor(boxes: &[([f32; 4], usize, f32)]) -> Vec<f32> {
        let anchors = boxes.len();
        let mut data = vec![0.0; 84 * anchors];
        for (i, (cxcywh, class, score)) in boxes.iter().enumerate() {
            for (row, value) in cxcywh.iter().enumerate() {
                data[row * anchors + i] = *value;
            }
            data[(4 + class) * anchors + i] = *score;
        }
        data
    }

    #[test]
    fn letterbox_centres_a_1080p_frame_with_four_pixels_of_padding() {
        let fit = Letterbox::fit((1920, 1080), INPUT);
        assert_eq!((fit.scale, fit.pad_x, fit.pad_y), (1.0, 0.0, 4.0));
        let small = Letterbox::fit((640, 360), INPUT);
        assert_eq!((small.scale, small.pad_y), (3.0, 4.0));
    }

    #[test]
    fn boxes_are_mapped_back_to_frame_fractions() {
        let fit = Letterbox::fit((1920, 1080), INPUT);
        let data = tensor(&[([960.0, 544.0, 192.0, 108.0], 0, 0.9)]);
        let found = decode_predictions(&data, 1, fit, 0.25, 0.7);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].label, "person");
        let expected = [0.45, 0.45, 0.55, 0.55];
        for (value, want) in found[0].bbox.iter().zip(expected) {
            assert!((value - want).abs() < 1e-4, "{value} vs {want}");
        }
    }

    #[test]
    fn low_scores_are_dropped_and_duplicates_suppressed_per_class() {
        let fit = Letterbox::fit((1920, 1080), INPUT);
        let data = tensor(&[
            ([500.0, 500.0, 100.0, 200.0], 0, 0.9),
            ([505.0, 500.0, 100.0, 200.0], 0, 0.6),
            ([505.0, 500.0, 100.0, 200.0], 7, 0.5),
            ([1500.0, 300.0, 50.0, 50.0], 0, 0.05),
        ]);
        let found = decode_predictions(&data, 4, fit, 0.1, 0.7);
        let labels: Vec<_> = found.iter().map(|d| (d.label, d.confidence)).collect();
        assert_eq!(labels, vec![("person", 0.9), ("truck", 0.5)]);
    }

    #[test]
    fn short_or_empty_output_yields_nothing() {
        let fit = Letterbox::fit((1920, 1080), INPUT);
        assert!(decode_predictions(&[0.0; 10], 1, fit, 0.1, 0.7).is_empty());
        assert!(decode_predictions(&[], 0, fit, 0.1, 0.7).is_empty());
    }
}
