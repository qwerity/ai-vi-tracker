use std::path::Path;
use std::sync::OnceLock;

use image::imageops::FilterType;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use vit_core::Frame;

use crate::decode::{COCO_CLASSES, Letterbox, decode_predictions};
use crate::{DetectError, Detection, FrameDetector};

const PAD_VALUE: f32 = 114.0 / 255.0;

/// ONNX Runtime allows one environment per process, so it is created once and shared by every
/// detector that is loaded afterwards (one per processed video).
fn environment() -> Result<&'static Environment, String> {
    static ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| {
            ort::environment::init().with_name("vi-tracker").build().map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Settings for [`YoloDetector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YoloOptions {
    /// Model input width and height in pixels; must match the exported model.
    pub input: (u32, u32),
    /// Minimum score to keep a detection. 0.10 is deliberately low: on night
    /// infrared footage the usual 0.25 misses most people.
    pub confidence: f32,
    /// Boxes of one class overlapping more than this are merged.
    pub nms_overlap: f32,
}

impl Default for YoloOptions {
    fn default() -> Self {
        Self { input: (1920, 1088), confidence: 0.10, nms_overlap: 0.7 }
    }
}

/// YOLO detector running locally through ONNX Runtime.
pub struct YoloDetector {
    session: Session,
    options: YoloOptions,
    input_name: String,
    buffer: Vec<f32>,
    last_fit: Option<Letterbox>,
}

impl YoloDetector {
    /// Loads an ONNX model exported with a fixed input size.
    ///
    /// # Errors
    /// Returns [`DetectError::Load`] if the file is missing or not a usable model.
    pub fn load(model: &Path, options: YoloOptions) -> Result<Self, DetectError> {
        let load_error = |message: String| DetectError::Load { path: model.display().to_string(), message };
        if !model.is_file() {
            return Err(load_error("file not found".to_owned()));
        }
        let session = Session::builder(environment().map_err(&load_error)?)
            .and_then(|builder| {
                // CoreML uses the Apple GPU and neural engine; elsewhere, or if it cannot
                // take the model, ONNX Runtime falls back to the CPU.
                builder.with_execution_providers([ort::ep::CoreML::default().build()]).map_err(Into::into)
            })
            .and_then(|mut builder| builder.commit_from_file(model))
            .map_err(|error| load_error(error.to_string()))?;
        let input_name = session
            .inputs()
            .first()
            .map(|input| input.name().to_owned())
            .ok_or_else(|| load_error("model has no inputs".to_owned()))?;
        let size = 3 * options.input.0 as usize * options.input.1 as usize;
        Ok(Self { session, options, input_name, buffer: vec![PAD_VALUE; size], last_fit: None })
    }

    /// Fills the reusable input buffer with the letterboxed frame in CHW order.
    fn preprocess(&mut self, path: &Path) -> Result<Letterbox, DetectError> {
        let image = image::open(path)
            .map_err(|error| DetectError::Image {
                path: path.display().to_string(),
                message: error.to_string(),
            })?
            .into_rgb8();
        let (input_w, input_h) = self.options.input;
        let fit = Letterbox::fit(image.dimensions(), self.options.input);
        // Rounding to whole pixels is intended; sizes are far below u32::MAX.
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (scaled_w, scaled_h) = (
            ((fit.source_width * fit.scale).round() as u32).clamp(1, input_w),
            ((fit.source_height * fit.scale).round() as u32).clamp(1, input_h),
        );
        let scaled = if (scaled_w, scaled_h) == image.dimensions() {
            image
        } else {
            image::imageops::resize(&image, scaled_w, scaled_h, FilterType::Triangle)
        };
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (offset_x, offset_y) = (fit.pad_x.floor() as usize, fit.pad_y.floor() as usize);
        let (width, plane) = (input_w as usize, input_w as usize * input_h as usize);
        // The padding only needs repainting when the picture lands somewhere else than last time.
        if self.last_fit != Some(fit) {
            self.buffer.fill(PAD_VALUE);
            self.last_fit = Some(fit);
        }
        let (red, rest) = self.buffer.split_at_mut(plane);
        let (green, blue) = rest.split_at_mut(plane);
        let row_length = scaled.width() as usize;
        for (y, row) in scaled.as_raw().chunks_exact(row_length * 3).enumerate() {
            let start = (y + offset_y) * width + offset_x;
            let planes = red[start..start + row_length]
                .iter_mut()
                .zip(&mut green[start..start + row_length])
                .zip(&mut blue[start..start + row_length]);
            for (((r, g), b), pixel) in planes.zip(row.as_chunks::<3>().0) {
                *r = f32::from(pixel[0]) / 255.0;
                *g = f32::from(pixel[1]) / 255.0;
                *b = f32::from(pixel[2]) / 255.0;
            }
        }
        Ok(fit)
    }
}

impl FrameDetector for YoloDetector {
    fn detect(&mut self, frame: &Frame) -> Result<Vec<Detection>, DetectError> {
        let fit = self.preprocess(&frame.path)?;
        let (input_w, input_h) = self.options.input;
        let shape = [1_usize, 3, input_h as usize, input_w as usize];
        let inference = |error: ort::Error| DetectError::Inference(error.to_string());
        let tensor = TensorRef::from_array_view((shape, self.buffer.as_slice())).map_err(inference)?;
        let outputs =
            self.session.run(ort::inputs![self.input_name.as_str() => tensor]).map_err(inference)?;
        let (dims, data) = outputs[0].try_extract_tensor::<f32>().map_err(inference)?;
        let dims: Vec<i64> = dims.iter().copied().collect();
        let detections = match dims.as_slice() {
            [1, rows, anchors] if *rows as usize == 4 + COCO_CLASSES.len() && *anchors > 0 => {
                #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let anchors = *anchors as usize;
                decode_predictions(data, anchors, fit, self.options.confidence, self.options.nms_overlap)
            }
            _ => return Err(DetectError::OutputShape(dims)),
        };
        Ok(detections)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every processed video loads its own detector, so loading must work repeatedly.
    #[test]
    fn the_detector_can_be_loaded_more_than_once_in_a_process() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/yolo26s.onnx");
        if !model.is_file() {
            // The model is not in git; without it there is nothing to load.
            return;
        }
        for _ in 0..2 {
            assert!(YoloDetector::load(&model, YoloOptions::default()).is_ok());
        }
    }
}
