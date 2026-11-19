use std::path::Path;

use image::imageops::FilterType;

use crate::{DetectError, open_rgb};

/// Extra picture kept around the box, as a share of the box's width and height, so what a
/// person carries or stands next to stays in view.
const MARGIN: f32 = 0.15;
/// Small close-ups are enlarged until their longer side is this many pixels.
const TARGET_SIDE: u32 = 512;
/// Enlarging is limited to this factor: beyond it the picture only gets blurrier.
const MAX_SCALE: f32 = 4.0;
/// Close-ups with a longer side above this are reduced to it.
const MAX_SIDE: u32 = 768;

/// The pixel rectangle `(x, y, width, height)` of `bbox` grown by `margin` inside a picture.
///
/// `bbox` is `[x1, y1, x2, y2]` as fractions of the picture size. Returns `None` for a box
/// with no area inside the picture.
fn crop_rectangle(bbox: &[f32; 4], size: (u32, u32), margin: f32) -> Option<(u32, u32, u32, u32)> {
    let (pad_x, pad_y) = ((bbox[2] - bbox[0]) * margin, (bbox[3] - bbox[1]) * margin);
    // Rounding to whole pixels is intended; the values are clamped to the picture first.
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    let pixel = |fraction: f32, side: u32| (fraction.clamp(0.0, 1.0) * side as f32).round() as u32;
    let (left, top) = (pixel(bbox[0] - pad_x, size.0), pixel(bbox[1] - pad_y, size.1));
    let (right, bottom) = (pixel(bbox[2] + pad_x, size.0), pixel(bbox[3] + pad_y, size.1));
    (right > left && bottom > top).then(|| (left, top, right - left, bottom - top))
}

/// The size a `width` x `height` crop is saved at.
fn output_size(width: u32, height: u32) -> (u32, u32) {
    #[expect(clippy::cast_precision_loss)]
    let longer = width.max(height) as f32;
    #[expect(clippy::cast_precision_loss)]
    let scale = (TARGET_SIDE as f32 / longer).clamp(1.0, MAX_SCALE).min(MAX_SIDE as f32 / longer);
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    let scaled = |side: u32| ((side as f32 * scale).round() as u32).max(1);
    (scaled(width), scaled(height))
}

/// Cuts the box `bbox` out of a saved frame, enlarges it if it is small, and writes it as a JPEG.
///
/// `bbox` is `[x1, y1, x2, y2]` as fractions of the frame size, as in [`crate::Detection`].
/// Returns how many times the cut-out was enlarged (below 1 if it was reduced).
///
/// # Errors
/// Returns [`DetectError::Image`] if the frame cannot be read and [`DetectError::CloseUp`] if
/// the box lies outside the frame or the file cannot be written.
pub fn save_close_up(frame: &Path, bbox: &[f32; 4], target: &Path) -> Result<f32, DetectError> {
    let image = open_rgb(frame)?;
    let failed = |message: String| DetectError::CloseUp { path: target.display().to_string(), message };
    let (x, y, width, height) = crop_rectangle(bbox, image.dimensions(), MARGIN)
        .ok_or_else(|| failed("the box is outside the frame".to_owned()))?;
    let crop = image::imageops::crop_imm(&image, x, y, width, height).to_image();
    let (out_width, out_height) = output_size(width, height);
    let sized = if (out_width, out_height) == (width, height) {
        crop
    } else {
        image::imageops::resize(&crop, out_width, out_height, FilterType::CatmullRom)
    };
    sized.save(target).map_err(|error| failed(error.to_string()))?;
    #[expect(clippy::cast_precision_loss)]
    Ok(out_width as f32 / width as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rectangle_grows_by_the_margin_and_stays_inside_the_picture() {
        assert_eq!(crop_rectangle(&[0.25, 0.25, 0.75, 0.75], (200, 100), 0.1), Some((40, 20, 120, 60)));
        assert_eq!(crop_rectangle(&[0.0, 0.0, 0.5, 1.0], (200, 100), 0.5), Some((0, 0, 150, 100)));
        assert_eq!(crop_rectangle(&[0.5, 0.5, 0.5, 0.9], (200, 100), 0.0), None);
        assert_eq!(crop_rectangle(&[1.2, 0.1, 1.4, 0.3], (200, 100), 0.0), None);
    }

    #[test]
    fn small_crops_are_enlarged_up_to_the_limit_and_large_ones_reduced() {
        assert_eq!(output_size(256, 128), (512, 256));
        assert_eq!(output_size(50, 100), (200, 400));
        assert_eq!(output_size(600, 300), (600, 300));
        assert_eq!(output_size(1536, 768), (768, 384));
    }

    #[test]
    fn a_close_up_is_cut_enlarged_and_saved() {
        let folder = std::env::temp_dir().join(format!("vit-close-up-{}", std::process::id()));
        std::fs::create_dir_all(&folder).expect("invariant: temp dir is writable");
        let (frame, target) = (folder.join("frame.jpg"), folder.join("close.jpg"));
        image::RgbImage::from_pixel(400, 200, image::Rgb([200, 30, 30])).save(&frame).expect("frame saved");
        let enlarged = save_close_up(&frame, &[0.25, 0.25, 0.5, 0.75], &target).expect("close-up saved");
        assert!((enlarged - 512.0 / 130.0).abs() < 1e-3);
        // A 100 x 100 box grown by the margin is 130 x 130, enlarged to the target side.
        assert_eq!(image::image_dimensions(&target).expect("close-up readable"), (512, 512));
        let outside = save_close_up(&frame, &[1.5, 0.0, 1.8, 0.2], &target);
        assert!(matches!(outside, Err(DetectError::CloseUp { .. })));
        std::fs::remove_dir_all(&folder).expect("invariant: temp dir is removable");
    }
}
