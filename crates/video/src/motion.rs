//! Detects camera movement by comparing small grayscale thumbnails of
//! consecutive frames: a change that a whole-image shift explains much
//! better than no shift is the camera moving, not the scene.

use std::path::{Path, PathBuf};

use vit_core::SecondUnit;

use crate::VideoError;

/// Thumbnail size written next to each sampled frame.
pub const THUMB_SIZE: (u32, u32) = (160, 90);
const MAX_SHIFT_X: i32 = 24;
const MAX_SHIFT_Y: i32 = 8;
/// Below this mean difference two frames are considered the same view.
const MIN_CHANGE: f32 = 15.0;
/// A shift must reduce the difference to this share of the unshifted one.
const SHIFT_GAIN: f32 = 0.8;
const MIN_SHIFT: i32 = 3;
/// Side of a grid cell, in thumbnail pixels, for the large-motion test.
const BLOB_CELL: usize = 8;
/// A pixel counts as changed when its brightness differs by more than this.
const BLOB_PIXEL_CHANGE: u8 = 30;
/// A cell counts as changed when at least this share of its pixels changed.
const BLOB_CELL_SHARE_PERCENT: usize = 60;
/// Adjacent changed cells needed to call it large motion. Wind in foliage reaches one
/// cell on the test footage; a vehicle pulling away reaches five or more.
const MIN_BLOB_CELLS: usize = 2;
/// Bottom rows are ignored: burned-in overlays change every second.
const USED_HEIGHT_SHARE: f32 = 0.88;

/// A small grayscale image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Thumb {
    width: usize,
    height: usize,
    data: Vec<u8>,
}

/// Path of the thumbnail that belongs to a sampled frame (`f_000001.jpg` -> `t_000001.pgm`).
#[must_use]
pub fn thumb_path(frame: &Path) -> PathBuf {
    let name = frame.file_stem().and_then(|stem| stem.to_str()).unwrap_or_default();
    frame.with_file_name(format!("t_{}.pgm", name.trim_start_matches("f_")))
}

impl Thumb {
    /// Builds a thumbnail from raw 8-bit pixels; `None` if the size does not match.
    #[must_use]
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Option<Self> {
        (width > 0 && height > 0 && data.len() == width * height).then_some(Self { width, height, data })
    }

    /// Parses a binary PGM (`P5`) image with 8-bit samples.
    #[must_use]
    pub fn parse_pgm(bytes: &[u8]) -> Option<Self> {
        let mut fields = [0_usize; 3];
        let mut position = bytes.strip_prefix(b"P5").map(|_| 2)?;
        for field in &mut fields {
            while bytes.get(position).is_some_and(u8::is_ascii_whitespace) {
                position += 1;
            }
            let start = position;
            while bytes.get(position).is_some_and(u8::is_ascii_digit) {
                position += 1;
            }
            *field = std::str::from_utf8(bytes.get(start..position)?).ok()?.parse().ok()?;
        }
        let [width, height, max_value] = fields;
        if max_value != 255 {
            return None;
        }
        let pixels = bytes.get(position + 1..position + 1 + width.checked_mul(height)?)?;
        Self::new(width, height, pixels.to_vec())
    }

    /// Reads the thumbnail of a sampled frame.
    ///
    /// # Errors
    /// Returns [`VideoError::Io`] if the file is missing and
    /// [`VideoError::BadMetadata`] if it is not an 8-bit binary PGM.
    pub fn read(path: &Path) -> Result<Self, VideoError> {
        let bytes = std::fs::read(path).map_err(|source| crate::io_error(path, source))?;
        Self::parse_pgm(&bytes).ok_or_else(|| VideoError::BadMetadata(path.to_owned()))
    }

    /// Mean absolute difference to `other` when `other` is moved by `(dx, dy)` pixels.
    fn difference(&self, other: &Self, dx: i32, dy: i32) -> Option<f32> {
        if (self.width, self.height) != (other.width, other.height) {
            return None;
        }
        let (width, height) = (i32::try_from(self.width).ok()?, i32::try_from(self.height).ok()?);
        let (x0, x1) = (dx.max(0), (width + dx).min(width));
        let y0 = dy.max(0);
        // Truncation is intended: only whole rows are compared.
        #[expect(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let y1 = y0 + (((height + dy).min(height) - y0) as f32 * USED_HEIGHT_SHARE) as i32;
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        // Non-negative by construction: x0 = max(dx, 0), so x0 - dx >= 0, and the ranges stay inside both images.
        #[expect(clippy::cast_sign_loss)]
        let (from, other_from, length) = (x0 as usize, (x0 - dx) as usize, (x1 - x0) as usize);
        let mut total = 0_u64;
        for y in y0..y1 {
            #[expect(clippy::cast_sign_loss)]
            let (row, other_row) = ((y * width) as usize, ((y - dy) * width) as usize);
            let ours = &self.data[row + from..][..length];
            let theirs = &other.data[other_row + other_from..][..length];
            total += u64::from(ours.iter().zip(theirs).map(|(a, b)| u32::from(a.abs_diff(*b))).sum::<u32>());
        }
        #[expect(clippy::cast_precision_loss)]
        let count = ((x1 - x0) * (y1 - y0)) as f32;
        #[expect(clippy::cast_precision_loss)]
        Some(total as f32 / count)
    }
}

/// Returns the shift `(dx, dy)` in thumbnail pixels if the camera moved between two frames.
///
/// The camera is judged to have moved when the frames differ clearly and
/// shifting the second one by at least a few pixels explains most of that
/// difference. An unchanged view, or a change no shift explains (a cut, or a
/// large object crossing), returns `None`.
#[must_use]
pub fn camera_shift(before: &Thumb, after: &Thumb) -> Option<(i32, i32)> {
    let unshifted = after.difference(before, 0, 0)?;
    if unshifted < MIN_CHANGE {
        return None;
    }
    let (mut best, mut best_shift) = (unshifted, (0, 0));
    for dy in -MAX_SHIFT_Y..=MAX_SHIFT_Y {
        for dx in -MAX_SHIFT_X..=MAX_SHIFT_X {
            if let Some(value) = after.difference(before, dx, dy)
                && value < best
            {
                (best, best_shift) = (value, (dx, dy));
            }
        }
    }
    let moved = best_shift.0.abs().max(best_shift.1.abs()) >= MIN_SHIFT && best < unshifted * SHIFT_GAIN;
    moved.then_some(best_shift)
}

/// Largest group of adjacent grid cells in which most pixels changed between two frames.
///
/// Wind in foliage changes many scattered pixels; a vehicle or other large
/// object moving changes a compact area. Counting connected, mostly-changed
/// cells tells the two apart where the share of changed pixels cannot.
#[must_use]
pub fn largest_moving_blob(before: &Thumb, after: &Thumb) -> usize {
    if (before.width, before.height) != (after.width, after.height) {
        return 0;
    }
    // Truncation is intended: only whole cells above the overlay strip are used.
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    let rows = (before.height as f32 * USED_HEIGHT_SHARE) as usize / BLOB_CELL;
    let columns = before.width / BLOB_CELL;
    let needed = BLOB_CELL * BLOB_CELL * BLOB_CELL_SHARE_PERCENT / 100;
    let changed_cell = |row: usize, column: usize| {
        let changed = (0..BLOB_CELL)
            .flat_map(|y| (0..BLOB_CELL).map(move |x| (row * BLOB_CELL + y, column * BLOB_CELL + x)))
            .filter(|(y, x)| {
                let index = y * before.width + x;
                before.data[index].abs_diff(after.data[index]) > BLOB_PIXEL_CHANGE
            })
            .count();
        changed >= needed
    };
    let mut cells: Vec<bool> = (0..rows)
        .flat_map(|row| (0..columns).map(move |column| (row, column)))
        .map(|(r, c)| changed_cell(r, c))
        .collect();
    let mut largest = 0;
    let mut stack = Vec::new();
    for start in 0..cells.len() {
        if !cells[start] {
            continue;
        }
        cells[start] = false;
        stack.push(start);
        let mut size = 0;
        while let Some(cell) = stack.pop() {
            size += 1;
            let (row, column) = (cell / columns, cell % columns);
            let neighbours = [
                (row > 0).then(|| cell - columns),
                (row + 1 < rows).then(|| cell + columns),
                (column > 0).then(|| cell - 1),
                (column + 1 < columns).then(|| cell + 1),
            ];
            for neighbour in neighbours.into_iter().flatten() {
                if cells[neighbour] {
                    cells[neighbour] = false;
                    stack.push(neighbour);
                }
            }
        }
        largest = largest.max(size);
    }
    largest
}

/// What the thumbnails show for one unit, independent of any object detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UnitMotion {
    /// The camera itself moved (a pan or re-framing).
    pub camera_moved: bool,
    /// A large, compact part of the picture changed: something big moved.
    pub large_motion: bool,
}

/// Measures camera movement and large motion for every unit.
///
/// Consecutive frames are compared within a shot; the first frame of a shot
/// has nothing to be compared with. A unit is marked if any of its frames
/// differs in that way from the frame before it.
///
/// # Errors
/// Returns a [`VideoError`] if a thumbnail is missing or unreadable.
pub fn unit_motion(units: &[SecondUnit]) -> Result<Vec<UnitMotion>, VideoError> {
    let mut motion = vec![UnitMotion::default(); units.len()];
    let mut previous: Option<(usize, Thumb)> = None;
    for (index, unit) in units.iter().enumerate() {
        for frame in &unit.frames {
            let thumb = Thumb::read(&thumb_path(&frame.path))?;
            if let Some((shot, before)) = &previous
                && *shot == unit.shot.index
            {
                motion[index].camera_moved |= camera_shift(before, &thumb).is_some();
                motion[index].large_motion |= largest_moving_blob(before, &thumb) >= MIN_BLOB_CELLS;
            }
            previous = Some((unit.shot.index, thumb));
        }
    }
    Ok(motion)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 160;
    const H: usize = 90;

    /// A textured scene; `offset` slides it sideways as a camera pan would.
    fn scene(offset: usize) -> Thumb {
        // A hash of the position gives a texture with no repeating pattern to alias on.
        let texture =
            |x: usize, y: usize| (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503) ^ (x * y)) % 256;
        let data = (0..H).flat_map(|y| (0..W).map(move |x| texture(x + offset, y) as u8)).collect();
        Thumb::new(W, H, data).expect("invariant: data matches the size")
    }

    #[test]
    fn a_shifted_scene_is_reported_as_camera_movement() {
        let shift = camera_shift(&scene(0), &scene(10)).expect("the view slid by ten pixels");
        assert_eq!(shift, (-10, 0));
    }

    #[test]
    fn an_unchanged_view_and_an_unrelated_frame_are_not_camera_movement() {
        assert_eq!(camera_shift(&scene(0), &scene(0)), None);
        let unrelated = Thumb::new(W, H, (0..W * H).map(|i| ((i * 7919) % 255) as u8).collect())
            .expect("invariant: data matches the size");
        assert_eq!(camera_shift(&scene(0), &unrelated), None);
    }

    #[test]
    fn pgm_is_parsed_and_malformed_input_rejected() {
        let mut bytes = b"P5\n3 2\n255\n".to_vec();
        bytes.extend([1, 2, 3, 4, 5, 6]);
        let thumb = Thumb::parse_pgm(&bytes).expect("valid pgm");
        assert_eq!((thumb.width, thumb.height, thumb.data.len()), (3, 2, 6));
        assert!(Thumb::parse_pgm(b"P6\n3 2\n255\n123456").is_none());
        assert!(Thumb::parse_pgm(b"P5\n3 2\n255\n12").is_none());
        assert!(Thumb::parse_pgm(b"P5\n3 2\n65535\n123456").is_none());
        assert!(Thumb::new(2, 2, vec![0; 3]).is_none());
    }

    #[test]
    fn thumbnail_path_sits_next_to_the_frame() {
        assert_eq!(thumb_path(Path::new("/d/frames/f_000012.jpg")), PathBuf::from("/d/frames/t_000012.pgm"));
    }

    #[test]
    fn a_compact_changed_area_is_large_motion_but_scattered_change_is_not() {
        let flat = Thumb::new(W, H, vec![100; W * H]).expect("invariant: data matches the size");
        let mut block = vec![100_u8; W * H];
        for y in 16..40 {
            for x in 32..64 {
                block[y * W + x] = 220;
            }
        }
        let moved = Thumb::new(W, H, block).expect("invariant: data matches the size");
        assert_eq!(largest_moving_blob(&flat, &moved), 12);
        let speckle = (0..W * H).map(|i| if i % 3 == 0 { 220 } else { 100 }).collect();
        let scattered = Thumb::new(W, H, speckle).expect("invariant: data matches the size");
        assert_eq!(largest_moving_blob(&flat, &scattered), 0);
        assert_eq!(largest_moving_blob(&flat, &flat), 0);
    }

    #[test]
    fn change_in_the_overlay_strip_is_ignored() {
        let flat = Thumb::new(W, H, vec![100; W * H]).expect("invariant: data matches the size");
        let mut overlay = vec![100_u8; W * H];
        for pixel in &mut overlay[80 * W..] {
            *pixel = 255;
        }
        let stamped = Thumb::new(W, H, overlay).expect("invariant: data matches the size");
        assert_eq!(largest_moving_blob(&flat, &stamped), 0);
    }
}
