use std::collections::BTreeSet;
use std::fmt::Write as _;

use vit_store::{StoredEvent, TimelineRow, Video};

/// Timelines up to this many rows are given to the model whole.
pub const MAX_ROWS: usize = 400;
const NEIGHBOURS: usize = 2;

/// Chooses which timeline rows to show the model.
///
/// A short timeline is used whole. For a long one, the search hits and the
/// rows around them are kept, plus rows from described events until the
/// budget is used, all in time order.
#[must_use]
pub fn select_rows(rows: &[TimelineRow], hits: &[TimelineRow], max_rows: usize) -> Vec<TimelineRow> {
    if rows.len() <= max_rows {
        return rows.to_vec();
    }
    let position = |hit: &TimelineRow| {
        rows.iter()
            .position(|row| row.record.t_start == hit.record.t_start && row.record.shot == hit.record.shot)
    };
    let mut keep: BTreeSet<usize> = BTreeSet::new();
    for index in hits.iter().filter_map(position) {
        let from = index.saturating_sub(NEIGHBOURS);
        let to = (index + NEIGHBOURS + 1).min(rows.len());
        keep.extend(from..to);
    }
    for (index, row) in rows.iter().enumerate() {
        if keep.len() >= max_rows {
            break;
        }
        if row.active {
            keep.insert(index);
        }
    }
    keep.into_iter().take(max_rows).map(|index| rows[index].clone()).collect()
}

fn clock(row: &TimelineRow) -> &str {
    row.record.description.overlay_timestamp.as_deref().unwrap_or("-")
}

fn row_line(out: &mut String, row: &TimelineRow, until: f64) {
    let d = &row.record.description;
    let _ = write!(out, "[{:.1}-{:.1}s] clock {} | {}", row.record.t_start, until, clock(row), d.caption);
    for (label, items) in [("actors", &d.actors), ("actions", &d.actions), ("objects", &d.objects)] {
        if !items.is_empty() {
            let _ = write!(out, " | {label}: {}", items.join(", "));
        }
    }
    if !d.environment_change.is_empty() {
        let _ = write!(out, " | setting change: {}", d.environment_change);
    }
    out.push('\n');
}

/// Renders the video, its events and the chosen rows as text for the model.
///
/// Consecutive idle rows with the same caption are folded into one line,
/// and each shot's setting is stated once.
#[must_use]
pub fn build_context(video: &Video, events: &[StoredEvent], rows: &[TimelineRow]) -> String {
    let mut out =
        format!("Video: {} ({:.1} seconds)\n\nEvents:\n", video.name, video.duration.unwrap_or(0.0));
    for event in events {
        let _ = write!(out, "[{:.1}-{:.1}s] {}", event.t_start, event.t_end, event.summary);
        if !event.left_behind.is_empty() {
            let _ = write!(out, " Left behind: {}.", event.left_behind.join("; "));
        }
        if !event.removed.is_empty() {
            let _ = write!(out, " Removed: {}.", event.removed.join("; "));
        }
        out.push('\n');
    }
    out.push_str("\nTimeline:\n");
    let mut shot: Option<usize> = None;
    let mut index = 0;
    while let Some(row) = rows.get(index) {
        if shot != Some(row.record.shot) {
            shot = Some(row.record.shot);
            let d = &row.record.description;
            let camera = d.camera_name.as_deref().unwrap_or("unknown camera");
            let _ = writeln!(
                out,
                "-- Recording {} ({camera}, {}): {}",
                row.record.shot,
                d.lighting.as_str(),
                d.environment
            );
        }
        let mut last = index;
        while !row.active
            && rows.get(last + 1).is_some_and(|next| {
                !next.active
                    && next.record.shot == row.record.shot
                    && next.record.description.caption == row.record.description.caption
            })
        {
            last += 1;
        }
        row_line(&mut out, row, rows[last].record.t_end);
        index = last + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use vit_core::{Lighting, SecondDescription, SecondRecord};
    use vit_store::Status;

    use super::*;

    fn row(second: u32, shot: usize, caption: &str, active: bool) -> TimelineRow {
        TimelineRow {
            record: SecondRecord {
                second,
                shot,
                t_start: f64::from(second),
                t_end: f64::from(second + 1),
                frames: Vec::new(),
                model: "m".to_owned(),
                description: SecondDescription {
                    caption: caption.to_owned(),
                    environment: "A paved yard.".to_owned(),
                    lighting: Lighting::Day,
                    camera_name: Some("cam 1".to_owned()),
                    overlay_timestamp: Some(format!("01/01/2026 10:00:{second:02} THU")),
                    ..SecondDescription::default()
                },
            },
            active,
        }
    }

    fn video() -> Video {
        Video {
            id: "v".to_owned(),
            name: "clip.mp4".to_owned(),
            path: "/clip.mp4".to_owned(),
            status: Status::Done,
            stage: String::new(),
            error: None,
            duration: Some(6.0),
            created_at: 0,
        }
    }

    #[test]
    fn short_timelines_are_used_whole_and_long_ones_keep_hits_with_neighbours() {
        let rows: Vec<_> = (0..20).map(|s| row(s, 0, "No activity.", false)).collect();
        assert_eq!(select_rows(&rows, &[], 50).len(), 20);
        let picked = select_rows(&rows, &[rows[10].clone()], 6);
        assert_eq!(picked.iter().map(|r| r.record.second).collect::<Vec<_>>(), vec![8, 9, 10, 11, 12]);
    }

    #[test]
    fn long_timelines_fill_the_budget_with_active_rows() {
        let rows: Vec<_> = (0..20).map(|s| row(s, 0, "x", s % 2 == 0)).collect();
        let picked = select_rows(&rows, &[], 4);
        assert_eq!(picked.iter().map(|r| r.record.second).collect::<Vec<_>>(), vec![0, 2, 4, 6]);
    }

    #[test]
    fn context_folds_idle_runs_and_states_each_setting_once() {
        let rows = vec![
            row(0, 0, "No activity.", false),
            row(1, 0, "No activity.", false),
            row(2, 0, "A person walks.", true),
            row(3, 1, "No activity.", false),
        ];
        let event = StoredEvent {
            index: 0,
            shot: 0,
            t_start: 2.0,
            t_end: 3.0,
            summary: "A person walks through.".to_owned(),
            environment: String::new(),
            lighting: Lighting::Day,
            camera_name: None,
            left_behind: vec!["a bag".to_owned()],
            removed: Vec::new(),
        };
        let text = build_context(&video(), &[event], &rows);
        assert!(text.contains("[0.0-2.0s] clock 01/01/2026 10:00:00 THU | No activity."));
        assert!(text.contains("[2.0-3.0s]"));
        assert!(text.contains("Left behind: a bag."));
        assert_eq!(text.matches("-- Recording").count(), 2);
        assert_eq!(text.matches("No activity.").count(), 2);
    }
}
