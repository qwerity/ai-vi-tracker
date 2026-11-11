use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use vit_core::{Frame, SecondUnit, Shot};

use crate::motion::{THUMB_SIZE, thumb_path};
use crate::{VideoError, VideoInfo, io_error, path_str, run_tool};

/// Samples frames at a fixed rate and saves them as JPEG files, each with a
/// small grayscale thumbnail used for camera-movement detection.
///
/// Frames are picked by source frame index, so each reported time is the
/// exact position of that frame. Resampling by time can return a frame from
/// the far side of a cut. The video is assumed to have a constant frame rate.
///
/// # Errors
/// Returns [`VideoError::InvalidArgument`] for a zero rate or width, and
/// [`VideoError::NoFrames`] if ffmpeg writes nothing.
pub fn extract_frames(
    info: &VideoInfo,
    out_dir: &Path,
    per_second: u32,
    max_width: u32,
) -> Result<Vec<Frame>, VideoError> {
    if per_second == 0 || max_width == 0 {
        return Err(VideoError::InvalidArgument("per_second and max_width must be positive"));
    }
    let step = (info.fps / f64::from(per_second)).round().max(1.0);
    fs::create_dir_all(out_dir).map_err(|source| io_error(out_dir, source))?;
    for stale in frame_files(out_dir)? {
        fs::remove_file(&stale).map_err(|source| io_error(&stale, source))?;
        let thumb = thumb_path(&stale);
        if thumb.is_file() {
            fs::remove_file(&thumb).map_err(|source| io_error(&thumb, source))?;
        }
    }
    let (thumb_w, thumb_h) = THUMB_SIZE;
    let filter = format!(
        "[0:v]select='not(mod(n\\,{step}))',split[a][b];[a]scale='min({max_width},iw)':-2[full];\
         [b]scale={thumb_w}:{thumb_h},format=gray[thumb]"
    );
    let (frames, thumbs) = (out_dir.join("f_%06d.jpg"), out_dir.join("t_%06d.pgm"));
    run_tool(
        "ffmpeg",
        &[
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            path_str(&info.path)?,
            "-filter_complex",
            &filter,
            "-map",
            "[full]",
            "-fps_mode",
            "vfr",
            "-q:v",
            "3",
            path_str(&frames)?,
            "-map",
            "[thumb]",
            "-fps_mode",
            "vfr",
            path_str(&thumbs)?,
        ],
    )?;
    let files = frame_files(out_dir)?;
    if files.is_empty() {
        return Err(VideoError::NoFrames(info.path.clone()));
    }
    Ok(files
        .into_iter()
        .enumerate()
        .map(|(index, path)| Frame { time: index as f64 * step / info.fps, path })
        .collect())
}

fn frame_files(dir: &Path) -> Result<Vec<PathBuf>, VideoError> {
    let entries = fs::read_dir(dir).map_err(|source| io_error(dir, source))?;
    let mut files: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("f_") && name.ends_with(".jpg"))
        })
        .collect();
    files.sort();
    Ok(files)
}

/// Groups frames into (second, shot) units.
///
/// A second that straddles a cut yields two units, one per shot, so a
/// description never mixes two cameras. Frames outside every shot are skipped.
#[must_use]
pub fn group_by_second(frames: &[Frame], shots: &[Shot]) -> Vec<SecondUnit> {
    let mut grouped: BTreeMap<(u32, usize), (Shot, Vec<Frame>)> = BTreeMap::new();
    for frame in frames {
        if let Some(shot) = shots.iter().find(|shot| shot.contains(frame.time)) {
            // Truncation is intended: the unit key is the whole second the frame falls in.
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let second = frame.time.floor() as u32;
            grouped.entry((second, shot.index)).or_insert_with(|| (*shot, Vec::new())).1.push(frame.clone());
        }
    }
    grouped.into_iter().map(|((second, _), (shot, frames))| SecondUnit { second, shot, frames }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_shots;

    fn frames(count: u32, per_second: u32) -> Vec<Frame> {
        (0..count)
            .map(|i| Frame {
                time: f64::from(i) / f64::from(per_second),
                path: PathBuf::from(format!("f_{i}.jpg")),
            })
            .collect()
    }

    fn summary(units: &[SecondUnit]) -> Vec<(u32, usize, usize)> {
        units.iter().map(|u| (u.second, u.shot.index, u.frames.len())).collect()
    }

    #[test]
    fn frames_are_grouped_by_second() {
        let shots = build_shots(2.0, &[]).expect("invariant: positive duration");
        assert_eq!(summary(&group_by_second(&frames(4, 2), &shots)), vec![(0, 0, 2), (1, 0, 2)]);
    }

    #[test]
    fn a_second_straddling_a_cut_is_split_per_shot() {
        let shots = build_shots(2.0, &[1.5]).expect("invariant: positive duration");
        let units = group_by_second(&frames(8, 4), &shots);
        assert_eq!(summary(&units), vec![(0, 0, 4), (1, 0, 2), (1, 1, 2)]);
    }

    #[test]
    fn frames_past_the_end_are_skipped() {
        let shots = build_shots(2.0, &[]).expect("invariant: positive duration");
        assert_eq!(group_by_second(&frames(3, 1), &shots).len(), 2);
    }

    #[test]
    fn zero_rate_is_rejected() {
        let info =
            VideoInfo { path: PathBuf::from("v.mp4"), duration: 1.0, fps: 30.0, width: 640, height: 360 };
        assert!(extract_frames(&info, Path::new("/tmp/unused"), 0, 640).is_err());
    }
}
