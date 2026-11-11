use std::path::Path;

use vit_core::Shot;

use crate::{VideoError, path_str, run_tool};

/// Cuts closer than this to a neighbouring boundary are ignored.
pub const MIN_SHOT_SECONDS: f64 = 0.5;

/// Finds timestamps of hard cuts using ffmpeg's scene-change score.
///
/// A threshold around 0.45 separates real cuts from the jumps of a stepping
/// pan-tilt camera, which score between 0.3 and 0.4 on the test footage.
///
/// # Errors
/// Returns [`VideoError::InvalidArgument`] for a threshold outside (0, 1),
/// or a tool error if ffmpeg fails.
pub fn detect_cuts(path: &Path, threshold: f64) -> Result<Vec<f64>, VideoError> {
    if threshold.is_nan() || threshold <= 0.0 || threshold >= 1.0 {
        return Err(VideoError::InvalidArgument("cut threshold must be between 0 and 1"));
    }
    let filter = format!("select='gt(scene,{threshold})',showinfo");
    let output = run_tool(
        "ffmpeg",
        &["-hide_banner", "-nostdin", "-i", path_str(path)?, "-filter:v", &filter, "-an", "-f", "null", "-"],
    )?;
    let mut cuts = parse_pts_times(&String::from_utf8_lossy(&output.stderr));
    cuts.sort_by(f64::total_cmp);
    Ok(cuts)
}

fn parse_pts_times(log: &str) -> Vec<f64> {
    log.split("pts_time:")
        .skip(1)
        .filter_map(|rest| {
            let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(rest.len());
            rest[..end].parse().ok()
        })
        .collect()
}

/// Turns cut timestamps into consecutive shots covering the whole video.
///
/// # Errors
/// Returns [`VideoError::InvalidArgument`] if `duration` is not positive.
pub fn build_shots(duration: f64, cuts: &[f64]) -> Result<Vec<Shot>, VideoError> {
    if duration.is_nan() || duration <= 0.0 {
        return Err(VideoError::InvalidArgument("duration must be positive"));
    }
    let mut sorted = cuts.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut boundaries = Vec::with_capacity(sorted.len() + 2);
    boundaries.push(0.0);
    for cut in sorted {
        let last = boundaries[boundaries.len() - 1];
        if cut - last >= MIN_SHOT_SECONDS && duration - cut >= MIN_SHOT_SECONDS {
            boundaries.push(cut);
        }
    }
    boundaries.push(duration);
    Ok(boundaries
        .windows(2)
        .enumerate()
        .map(|(index, pair)| Shot { index, start: pair[0], end: pair[1] })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(shots: &[Shot]) -> Vec<(f64, f64)> {
        shots.iter().map(|s| (s.start, s.end)).collect()
    }

    #[test]
    fn shots_cover_the_whole_video_in_order() {
        let shots = build_shots(10.0, &[7.0, 4.0]).expect("invariant: positive duration");
        assert_eq!(spans(&shots), vec![(0.0, 4.0), (4.0, 7.0), (7.0, 10.0)]);
        assert_eq!(shots[2].index, 2);
    }

    #[test]
    fn sliver_shots_are_dropped_and_no_cuts_means_one_shot() {
        let shots = build_shots(10.0, &[0.2, 4.0, 4.1, 9.9]).expect("invariant: positive duration");
        assert_eq!(spans(&shots), vec![(0.0, 4.0), (4.0, 10.0)]);
        let single = build_shots(5.0, &[]).expect("invariant: positive duration");
        assert_eq!(spans(&single), vec![(0.0, 5.0)]);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(build_shots(0.0, &[]).is_err());
        assert!(build_shots(f64::NAN, &[]).is_err());
        assert!(detect_cuts(Path::new("v.mp4"), 1.5).is_err());
    }

    #[test]
    fn pts_times_are_read_from_showinfo_lines() {
        let log = "[Parsed_showinfo_1 @ 0x1] n:0 pts:298 pts_time:9.933333 duration:1\n\
                   [Parsed_showinfo_1 @ 0x1] n:1 pts:794 pts_time:26.4667 fmt:yuv420p\n";
        assert_eq!(parse_pts_times(log), vec![9.933333, 26.4667]);
    }
}
