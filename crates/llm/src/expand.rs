use std::collections::HashMap;

use chrono::{Duration, NaiveDateTime};
use vit_core::{SecondDescription, SecondRecord, SecondUnit};
use vit_events::Event;

use crate::{EventDescription, EventSecond, LlmError, SceneChange};

/// Marks the first second after a cut, which the cut detector knows and a
/// model describing a single event cannot.
pub const CUT_NOTE: &str = "Cut to a different recording or camera view.";
/// Added to a second in which the camera itself moved, which is measured, not guessed.
pub const CAMERA_NOTE: &str = "The camera moves (pans or re-frames).";
const STAMP_FORMAT: &str = "%d/%m/%Y %H:%M:%S";
/// Must start with `STAMP_FORMAT` so a shifted stamp can be shifted again.
const STAMP_OUTPUT_FORMAT: &str = "%d/%m/%Y %H:%M:%S %a";
const STAMP_LENGTH: usize = 19;

/// An event together with the model's description of it.
#[derive(Debug, Clone, PartialEq)]
pub struct DescribedEvent {
    pub event: Event,
    pub description: EventDescription,
}

/// Moves a burned-in `DD/MM/YYYY HH:MM:SS` timestamp by whole seconds.
///
/// Used to give idle seconds a clock value from the nearest described
/// second. Returns `None` when the text holds no timestamp in that format.
#[must_use]
pub fn shift_timestamp(stamp: Option<&str>, seconds: i64) -> Option<String> {
    let text = stamp?;
    let moment = (0..text.len().saturating_sub(STAMP_LENGTH - 1))
        .filter(|start| {
            text.as_bytes()[*start].is_ascii_digit() && text.is_char_boundary(start + STAMP_LENGTH)
        })
        .find_map(|start| {
            NaiveDateTime::parse_from_str(&text[start..start + STAMP_LENGTH], STAMP_FORMAT).ok()
        })?;
    let shifted = moment.checked_add_signed(Duration::seconds(seconds))?;
    Some(shifted.format(STAMP_OUTPUT_FORMAT).to_string().to_uppercase())
}

fn nearest_entry(description: &EventDescription, second: u32) -> Option<&EventSecond> {
    description.seconds.iter().min_by_key(|entry| entry.second.abs_diff(second))
}

fn offset(from: u32, to: u32) -> i64 {
    i64::from(to) - i64::from(from)
}

/// Notes for objects left or removed in `second`, so the moment a change shows is searchable.
fn scene_change_notes(description: &EventDescription, second: u32) -> String {
    let named = |changes: &[SceneChange], label: &str| {
        let items: Vec<&str> = changes
            .iter()
            .filter(|change| change.second == second)
            .map(|change| change.item.as_str())
            .collect();
        (!items.is_empty()).then(|| format!("{label}: {}.", items.join("; ")))
    };
    [
        named(&description.left_behind, "Left in the scene"),
        named(&description.removed, "Removed from the scene"),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join(" ")
}

fn active_description(unit: &SecondUnit, description: &EventDescription) -> SecondDescription {
    let Some(entry) = nearest_entry(description, unit.second) else {
        return idle_description(unit, description, unit.second, false);
    };
    let overlay_timestamp = if entry.second == unit.second {
        entry.overlay_timestamp.clone()
    } else {
        shift_timestamp(entry.overlay_timestamp.as_deref(), offset(entry.second, unit.second))
    };
    SecondDescription {
        caption: entry.caption.clone(),
        actors: entry.actors.clone(),
        actions: entry.actions.clone(),
        objects: entry.objects.clone(),
        change: entry.change.clone(),
        environment: description.environment.clone(),
        environment_change: [
            entry.environment_change.as_str(),
            &scene_change_notes(description, unit.second),
        ]
        .join(" ")
        .trim()
        .to_owned(),
        lighting: description.lighting,
        overlay_timestamp,
        camera_name: description.camera_name.clone(),
    }
}

fn idle_description(
    unit: &SecondUnit,
    description: &EventDescription,
    anchor_second: u32,
    after_event: bool,
) -> SecondDescription {
    let left = if after_event { description.left_items() } else { Vec::new() };
    let overlay_timestamp = nearest_entry(description, anchor_second).and_then(|anchor| {
        shift_timestamp(anchor.overlay_timestamp.as_deref(), offset(anchor.second, unit.second))
    });
    let caption = if left.is_empty() {
        "No activity.".to_owned()
    } else {
        format!("No activity. Left in the scene: {}.", left.join("; "))
    };
    // The scene stays as the event left it: keep the objects last seen as well as those left behind.
    let mut objects = left;
    if after_event && let Some(last) = description.seconds.iter().max_by_key(|entry| entry.second) {
        for object in &last.objects {
            if !objects.contains(object) {
                objects.push(object.clone());
            }
        }
    }
    SecondDescription {
        caption,
        objects,
        environment: description.environment.clone(),
        lighting: description.lighting,
        overlay_timestamp,
        camera_name: description.camera_name.clone(),
        ..SecondDescription::default()
    }
}

fn idle_source<'a>(
    unit: &SecondUnit,
    units: &[SecondUnit],
    candidates: &[&'a DescribedEvent],
) -> Option<(&'a EventDescription, u32, bool)> {
    let second_of = |index: Option<&usize>| index.and_then(|i| units.get(*i)).map(|u| u.second);
    let earlier = candidates
        .iter()
        .filter_map(|c| second_of(c.event.units.last()).map(|last| (*c, last)))
        .rfind(|(_, last)| *last <= unit.second);
    if let Some((source, last)) = earlier {
        return Some((&source.description, last, true));
    }
    let first = candidates.first()?;
    Some((&first.description, second_of(first.event.units.first())?, false))
}

/// Produces one record per unit from event descriptions.
///
/// Units inside an event take that event's entry for their second. Idle
/// units borrow the setting from the nearest event of the same shot; idle
/// units after an event also carry what that event left behind, and their
/// timestamp is extrapolated from the event's clock. The first unit of every
/// shot after the first is marked as following a cut, and seconds flagged in
/// `camera_moved` (parallel to `units`) are marked as camera movement.
///
/// # Errors
/// Returns [`LlmError::MissingEvent`] if a shot has units but no described event.
pub fn expand_records(
    units: &[SecondUnit],
    described: &[DescribedEvent],
    camera_moved: &[bool],
    model: &str,
) -> Result<Vec<SecondRecord>, LlmError> {
    let mut in_event: HashMap<usize, &DescribedEvent> = HashMap::new();
    let mut by_shot: HashMap<usize, Vec<&DescribedEvent>> = HashMap::new();
    for item in described {
        in_event.extend(item.event.units.iter().map(|unit| (*unit, item)));
        by_shot.entry(item.event.shot).or_default().push(item);
    }
    let mut records = Vec::with_capacity(units.len());
    let mut previous_shot: Option<usize> = None;
    for (index, unit) in units.iter().enumerate() {
        let starts_new_shot = previous_shot.is_some_and(|shot| shot != unit.shot.index);
        previous_shot = Some(unit.shot.index);
        let mut description = if let Some(item) = in_event.get(&index) {
            active_description(unit, &item.description)
        } else {
            let candidates = by_shot.get(&unit.shot.index).map_or(&[][..], Vec::as_slice);
            let (source, anchor, after_event) =
                idle_source(unit, units, candidates).ok_or(LlmError::MissingEvent(unit.shot.index))?;
            idle_description(unit, source, anchor, after_event)
        };
        let measured = [
            starts_new_shot.then_some(CUT_NOTE),
            camera_moved.get(index).copied().unwrap_or(false).then_some(CAMERA_NOTE),
        ];
        for note in measured.into_iter().flatten() {
            description.environment_change =
                format!("{note} {}", description.environment_change).trim().to_owned();
        }
        records.push(SecondRecord {
            second: unit.second,
            shot: unit.shot.index,
            t_start: unit.t_start(),
            t_end: unit.t_end(),
            frames: unit.frames.iter().map(|frame| frame.path.display().to_string()).collect(),
            model: model.to_owned(),
            description,
        });
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use vit_core::{Frame, Lighting, Shot};

    use super::*;

    fn units(seconds: std::ops::Range<u32>, shot: Shot) -> Vec<SecondUnit> {
        seconds
            .map(|second| SecondUnit {
                second,
                shot,
                frames: vec![Frame { time: f64::from(second), path: PathBuf::from(format!("{second}.jpg")) }],
            })
            .collect()
    }

    fn described(
        index: usize,
        shot: usize,
        unit_indices: Vec<usize>,
        seconds: &[u32],
        left: &[&str],
    ) -> DescribedEvent {
        DescribedEvent {
            event: Event { index, shot, units: unit_indices, frames: Vec::new() },
            description: EventDescription {
                summary: "A person walks through.".to_owned(),
                environment: "A paved yard.".to_owned(),
                lighting: Lighting::Day,
                camera_name: Some("cam 1".to_owned()),
                left_behind: left
                    .iter()
                    .map(|s| SceneChange { item: (*s).to_owned(), second: seconds[0] })
                    .collect(),
                removed: Vec::new(),
                entities: Vec::new(),
                seconds: seconds
                    .iter()
                    .map(|second| EventSecond {
                        second: *second,
                        caption: format!("Person walks at {second}."),
                        actors: vec!["person in red".to_owned()],
                        actions: vec!["walking".to_owned()],
                        objects: vec!["wheelie bin".to_owned()],
                        change: String::new(),
                        environment_change: String::new(),
                        overlay_timestamp: Some(format!("01/01/2026 10:00:{second:02} THU")),
                    })
                    .collect(),
            },
        }
    }

    #[test]
    fn timestamps_shift_across_minute_and_year_and_reject_other_formats() {
        assert_eq!(
            shift_timestamp(Some("28/05/2026 16:03:59 THU"), 2).as_deref(),
            Some("28/05/2026 16:04:01 THU")
        );
        assert_eq!(
            shift_timestamp(Some("31/12/2026 23:59:59 THU"), 1).as_deref(),
            Some("01/01/2027 00:00:00 FRI")
        );
        assert_eq!(
            shift_timestamp(Some("at 28/05/2026 16:03:16 to 17"), -1).as_deref(),
            Some("28/05/2026 16:03:15 THU")
        );
        assert_eq!(shift_timestamp(Some("2026-05-28 16:03"), 1), None);
        assert_eq!(shift_timestamp(Some("é"), 1), None);
        assert_eq!(shift_timestamp(None, 1), None);
    }

    #[test]
    fn idle_seconds_get_setting_clock_and_left_objects() {
        let all = units(0..6, Shot { index: 0, start: 0.0, end: 6.0 });
        let events = [described(0, 0, vec![2], &[2], &["black bag by the wall"])];
        let records = expand_records(&all, &events, &[], "m").expect("invariant: shot has an event");
        let (before, active, after) =
            (&records[0].description, &records[2].description, &records[5].description);
        assert_eq!(active.caption, "Person walks at 2.");
        assert_eq!(before.caption, "No activity.");
        assert!(before.objects.is_empty());
        assert_eq!(before.overlay_timestamp.as_deref(), Some("01/01/2026 10:00:00 THU"));
        assert!(after.caption.contains("black bag by the wall"));
        assert_eq!(after.objects, vec!["black bag by the wall".to_owned(), "wheelie bin".to_owned()]);
        assert_eq!(after.overlay_timestamp.as_deref(), Some("01/01/2026 10:00:05 THU"));
        assert_eq!(after.environment, "A paved yard.");
        assert_eq!(after.camera_name.as_deref(), Some("cam 1"));
        assert_eq!(active.environment_change, "Left in the scene: black bag by the wall.");
    }

    #[test]
    fn a_second_the_model_skipped_borrows_the_nearest_entry_with_a_shifted_clock() {
        let all = units(0..3, Shot { index: 0, start: 0.0, end: 3.0 });
        let events = [described(0, 0, vec![0, 1, 2], &[0, 2], &[])];
        let records = expand_records(&all, &events, &[], "m").expect("invariant: shot has an event");
        assert_eq!(records[1].description.caption, "Person walks at 0.");
        assert_eq!(records[1].description.overlay_timestamp.as_deref(), Some("01/01/2026 10:00:01 THU"));
    }

    #[test]
    fn first_unit_after_a_cut_is_marked_and_missing_events_are_an_error() {
        let mut all = units(0..2, Shot { index: 0, start: 0.0, end: 2.0 });
        all.extend(units(2..4, Shot { index: 1, start: 2.0, end: 4.0 }));
        let events = [described(0, 0, vec![0], &[0], &[]), described(1, 1, vec![2], &[2], &[])];
        let records = expand_records(&all, &events, &[], "m").expect("invariant: both shots have events");
        let changes: Vec<&str> = records.iter().map(|r| r.description.environment_change.as_str()).collect();
        assert_eq!(changes, vec!["", "", CUT_NOTE, ""]);
        assert!(matches!(expand_records(&all, &events[..1], &[], "m"), Err(LlmError::MissingEvent(1))));
        let moved =
            expand_records(&all, &events, &[false, true, true, false], "m").expect("invariant: events exist");
        assert_eq!(moved[1].description.environment_change, CAMERA_NOTE);
        assert!(moved[2].description.environment_change.contains(CUT_NOTE));
        assert!(moved[2].description.environment_change.contains(CAMERA_NOTE));
    }
}
