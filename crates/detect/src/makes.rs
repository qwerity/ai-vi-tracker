//! Names the make of a vehicle in a close-up with the image half of a SigLIP model.
//!
//! The text half is not needed at run time: the embedding of one prompt per make is computed
//! when the model is exported (`tools/export_make_classifier.py`) and read from a JSON file.

use std::path::Path;

use image::imageops::FilterType;
use ort::session::Session;
use ort::value::TensorRef;
use serde::Deserialize;

use crate::DetectError;

/// When a [`MakeClassifier`] answers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MakeOptions {
    /// Lowest probability of the best make for it to be reported. Measured on the street
    /// test video: at 0.85 no known vehicle was named wrongly.
    pub min_score: f32,
    /// Narrower close-ups are not classified, in pixels.
    pub min_width: u32,
    /// Close-ups less wide than this many times their height are not classified. A vehicle
    /// cut off by the frame edge or hidden behind another gives a tall, narrow close-up,
    /// and on those the model answers confidently and wrongly.
    pub min_aspect: f32,
    /// Close-ups enlarged more than this many times are not classified: a small, distant
    /// vehicle is blurred after enlarging, and the model still answers confidently. On the
    /// street test video every supported answer came from a close-up enlarged at most 1.7
    /// times and the doubtful ones from 2.2 times or more.
    pub max_enlargement: f32,
}

impl Default for MakeOptions {
    fn default() -> Self {
        Self { min_score: 0.85, min_width: 500, min_aspect: 1.2, max_enlargement: 2.0 }
    }
}

/// The labels file written next to the exported model.
#[derive(Deserialize)]
struct MakeFile {
    /// Input width and height of the model in pixels.
    size: u32,
    /// Factor the similarities are multiplied by before the softmax.
    scale: f32,
    labels: Vec<String>,
    /// One unit-length text embedding per label.
    embeddings: Vec<Vec<f32>>,
}

/// Zero-shot vehicle-make classifier running locally through ONNX Runtime.
pub struct MakeClassifier {
    session: Session,
    input_name: String,
    file: MakeFile,
    options: MakeOptions,
    buffer: Vec<f32>,
}

impl MakeClassifier {
    /// Loads the exported image model and its labels file.
    ///
    /// # Errors
    /// Returns [`DetectError::Load`] if either file is missing or unusable.
    pub fn load(model: &Path, labels: &Path, options: MakeOptions) -> Result<Self, DetectError> {
        let failed =
            |path: &Path, message: String| DetectError::Load { path: path.display().to_string(), message };
        let text = std::fs::read_to_string(labels).map_err(|error| failed(labels, error.to_string()))?;
        let file: MakeFile =
            serde_json::from_str(&text).map_err(|error| failed(labels, error.to_string()))?;
        let width = file.embeddings.first().map_or(0, Vec::len);
        if file.size == 0
            || width == 0
            || file.labels.len() != file.embeddings.len()
            || file.embeddings.iter().any(|row| row.len() != width)
        {
            return Err(failed(labels, "labels and embeddings do not match".to_owned()));
        }
        let session = Session::builder(crate::yolo::environment().map_err(|message| failed(model, message))?)
            .and_then(|mut builder| builder.commit_from_file(model))
            .map_err(|error| failed(model, error.to_string()))?;
        let input_name = session
            .inputs()
            .first()
            .map(|input| input.name().to_owned())
            .ok_or_else(|| failed(model, "model has no inputs".to_owned()))?;
        let side = file.size as usize;
        Ok(Self { session, input_name, file, options, buffer: vec![0.0; 3 * side * side] })
    }

    /// The make of the vehicle in a saved close-up and its probability, or `None` when the
    /// close-up is not a whole view, was enlarged too much, or no make is likely enough.
    ///
    /// `enlarged` is how many times the close-up was enlarged when it was cut, as returned
    /// by [`crate::save_close_up`].
    ///
    /// # Errors
    /// Returns a [`DetectError`] if the close-up cannot be read or inference fails.
    pub fn classify(&mut self, close_up: &Path, enlarged: f32) -> Result<Option<(&str, f32)>, DetectError> {
        if enlarged > self.options.max_enlargement {
            return Ok(None);
        }
        let image = crate::open_rgb(close_up)?;
        let (width, height) = image.dimensions();
        #[expect(clippy::cast_precision_loss)]
        let aspect = width as f32 / height.max(1) as f32;
        if width < self.options.min_width || aspect < self.options.min_aspect {
            return Ok(None);
        }
        let side = self.file.size;
        // The model was trained on pictures squeezed to a square, not letterboxed.
        let sized = image::imageops::resize(&image, side, side, FilterType::Triangle);
        let plane = side as usize * side as usize;
        let (red, rest) = self.buffer.split_at_mut(plane);
        let (green, blue) = rest.split_at_mut(plane);
        let planes = red.iter_mut().zip(green).zip(blue);
        for (((r, g), b), pixel) in planes.zip(sized.as_raw().as_chunks::<3>().0) {
            *r = f32::from(pixel[0]) / 127.5 - 1.0;
            *g = f32::from(pixel[1]) / 127.5 - 1.0;
            *b = f32::from(pixel[2]) / 127.5 - 1.0;
        }
        let inference = |error: ort::Error| DetectError::Inference(error.to_string());
        let shape = [1_usize, 3, side as usize, side as usize];
        let tensor = TensorRef::from_array_view((shape, self.buffer.as_slice())).map_err(inference)?;
        let outputs =
            self.session.run(ort::inputs![self.input_name.as_str() => tensor]).map_err(inference)?;
        let (dims, embedding) = outputs[0].try_extract_tensor::<f32>().map_err(inference)?;
        if embedding.len() != self.file.embeddings[0].len() {
            return Err(DetectError::OutputShape(dims.iter().copied().collect()));
        }
        let best = best_label(embedding, &self.file.embeddings, self.file.scale);
        Ok(best
            .filter(|(_, score)| *score >= self.options.min_score)
            .map(|(index, score)| (self.file.labels[index].as_str(), score)))
    }
}

/// Index and softmax probability of the text embedding most similar to an image embedding.
///
/// `texts` are unit-length; the image embedding is normalised here. `None` when `texts` is
/// empty or the image embedding is all zeros.
fn best_label(image: &[f32], texts: &[Vec<f32>], scale: f32) -> Option<(usize, f32)> {
    let norm = image.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm == 0.0 {
        return None;
    }
    let logits: Vec<f32> = texts
        .iter()
        .map(|text| scale * image.iter().zip(text).map(|(a, b)| a * b).sum::<f32>() / norm)
        .collect();
    let (index, top) = logits.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1))?;
    let total: f32 = logits.iter().map(|logit| (logit - top).exp()).sum();
    Some((index, 1.0 / total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_most_similar_text_wins_with_a_softmax_probability() {
        let texts = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let (index, score) = best_label(&[0.0, 3.0], &texts, 2.0).expect("two labels");
        assert_eq!(index, 1);
        let expected = 1.0 / (1.0 + (-2.0_f32).exp());
        assert!((score - expected).abs() < 1e-6);
        assert_eq!(best_label(&[0.0, 0.0], &texts, 2.0), None);
        assert_eq!(best_label(&[1.0, 0.0], &[], 2.0), None);
    }

    #[test]
    fn a_labels_file_that_does_not_match_its_embeddings_is_refused() {
        let folder = std::env::temp_dir().join(format!("vit-detect-makes-{}", std::process::id()));
        std::fs::create_dir_all(&folder).expect("invariant: temp dir is writable");
        let labels = folder.join("makes.json");
        std::fs::write(
            &labels,
            r#"{"size":384,"scale":100.0,"labels":["Audi","Kia"],"embeddings":[[1.0,0.0]]}"#,
        )
        .expect("invariant: temp dir is writable");
        let loaded = MakeClassifier::load(&folder.join("missing.onnx"), &labels, MakeOptions::default());
        assert!(matches!(loaded, Err(DetectError::Load { message, .. }) if message.contains("do not match")));
        std::fs::remove_dir_all(&folder).expect("invariant: temp dir is removable");
    }
}
