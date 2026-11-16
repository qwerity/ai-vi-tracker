//! Turns per-frame detections into events: runs of seconds in which
//! something happens, described together by one model call.

mod closeup;

use std::collections::BTreeMap;

use vit_core::{Frame, SecondUnit};
use vit_detect::{DetectError, Detection, FrameDetector, overlap};

pub use closeup::{CloseUp, select_close_ups};

const PERSON: &str = "person";
const VEHICLES: [&str; 5] = ["car", "truck", "bus", "motorcycle", "bicycle"];
/// Vehicles smaller than this share of the frame are background, not part of the scene.
const MIN_VEHICLE_AREA: f32 = 0.01;
/// A box overlapping a resting vehicle's box this much is that same vehicle.
const SAME_PLACE_OVERLAP: f32 = 0.5;
/// A weak person box overlapping an earlier sighting less than this has moved.
const MOVED_OVERLAP: f32 = 0.5;
/// A box overlapping the previous frame's box this much has not moved.
const STILL_OVERLAP: f32 = 0.8;
/// A detection at or above this score counts without further evidence. Vehicles below it are
/// ignored: weak vehicle boxes are mostly a parked car seen twice.
const SURE: f32 = 0.3;
/// A weak person detection counts if a similar box was seen nearby within this many seconds
/// and has since moved; a static or one-off weak box is a false alarm.
const WEAK_MEMORY_SECONDS: f64 = 1.5;
/// Two weak boxes are "nearby" if their centres are within this many box widths.
const NEARBY_WIDTHS: f32 = 2.0;
/// A vehicle that arrives and then stays still this long is treated as parked.
const PARK_SECONDS: f64 = 20.0;

/// The people and vehicles the detector found in one frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Sighting {
    pub frame: Frame,
    pub detections: Vec<Detection>,
}

/// Gate verdict for one second-unit and the frame that shows it best.
#[derive(Debug, Clone, PartialEq)]
pub struct UnitActivity {
    /// Index of the unit in the list given to [`gate_units`].
    pub unit: usize,
    pub active: bool,
    pub frame: Frame,
    /// What the detector found in each frame of the unit, in time order; empty when no
    /// detector ran.
    pub sightings: Vec<Sighting>,
}

/// Consecutive second-units of one shot that are described together.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub index: usize,
    pub shot: usize,
    /// Indices into the unit list, in time order.
    pub units: Vec<usize>,
    /// One frame per unit, parallel to `units`.
    pub frames: Vec<Frame>,
}

/// Padding and grouping settings for [`build_events`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventOptions {
    /// Idle units to include before the first active one.
    pub pad_before: usize,
    /// Idle units to include after the last active one.
    pub pad_after: usize,
    /// Idle runs up to this long between active units are bridged.
    pub max_gap: usize,
    /// Longer events are split so one request stays small.
    pub max_units: usize,
}

impl Default for EventOptions {
    fn default() -> Self {
        Self { pad_before: 1, pad_after: 2, max_gap: 2, max_units: 20 }
    }
}

fn is_vehicle(detection: &Detection) -> bool {
    VEHICLES.contains(&detection.label)
}

/// True for the things the timeline is about: people and vehicles.
fn is_subject(detection: &Detection) -> bool {
    detection.label == PERSON || is_vehicle(detection)
}

/// The longer of a box's width and height.
fn longer_side(bbox: &[f32; 4]) -> f32 {
    (bbox[2] - bbox[0]).max(bbox[3] - bbox[1])
}

/// Decides, frame by frame within one shot, whether something is happening.
///
/// - A confidently detected person always counts. A weakly detected one
///   counts only once it has been seen nearby a moment earlier and has
///   moved since, so a static or one-off false alarm (a post, a bin) does
///   not hold the gate open, while a dim figure walking at night does.
/// - Vehicles that are in view when the shot starts are taken as parked.
///   Any other vehicle of meaningful size counts as activity, whether it is
///   driving through or has stopped to do something, until it has stood
///   still for [`PARK_SECONDS`]; then it is treated as parked too.
#[derive(Debug, Clone, Default)]
pub struct ActivityGate {
    started: bool,
    resting: Vec<[f32; 4]>,
    /// Visiting vehicles seen in the previous frame, with the time each came to rest.
    visitors: Vec<([f32; 4], f64)>,
    /// Weakly detected people seen recently, with the time of each sighting.
    weak_people: Vec<([f32; 4], f64)>,
}

fn centre_distance(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let (dx, dy) = ((a[0] + a[2] - b[0] - b[2]) / 2.0, (a[1] + a[3] - b[1] - b[3]) / 2.0);
    dx.hypot(dy)
}

impl ActivityGate {
    /// Creates a gate for the start of a shot.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds the detections of the next frame, taken at `time` seconds, and
    /// returns whether that frame shows activity.
    pub fn observe(&mut self, time: f64, detections: &[Detection]) -> bool {
        let mut person_active = false;
        self.weak_people.retain(|(_, seen)| time - seen <= WEAK_MEMORY_SECONDS);
        let mut sightings = Vec::new();
        for person in detections.iter().filter(|d| d.label == PERSON) {
            if person.confidence >= SURE {
                person_active = true;
                continue;
            }
            let reach = NEARBY_WIDTHS * longer_side(&person.bbox);
            person_active |= self.weak_people.iter().any(|(before, _)| {
                centre_distance(&person.bbox, before) <= reach
                    && overlap(&person.bbox, before) < MOVED_OVERLAP
            });
            sightings.push((person.bbox, time));
        }
        self.weak_people.extend(sightings);

        let vehicles: Vec<[f32; 4]> = detections
            .iter()
            .filter(|d| is_vehicle(d) && d.confidence >= SURE && d.area() >= MIN_VEHICLE_AREA)
            .map(|d| d.bbox)
            .collect();
        if !self.started {
            self.started = true;
            self.resting = vehicles;
            return person_active;
        }
        let mut visitors = Vec::new();
        for bbox in vehicles {
            if self.resting.iter().any(|parked| overlap(&bbox, parked) >= SAME_PLACE_OVERLAP) {
                continue;
            }
            let still_since = self
                .visitors
                .iter()
                .find(|(before, _)| overlap(&bbox, before) >= STILL_OVERLAP)
                .map_or(time, |(_, since)| *since);
            if time - still_since >= PARK_SECONDS {
                self.resting.push(bbox);
            } else {
                visitors.push((bbox, still_since));
            }
        }
        self.visitors = visitors;
        person_active || !self.visitors.is_empty()
    }
}

fn person_score(detections: &[Detection]) -> f32 {
    detections.iter().filter(|d| d.label == PERSON).map(|d| d.confidence).fold(0.0, f32::max)
}

/// Runs the detector over every frame and marks which units show activity.
///
/// The chosen frame of a unit is the one with the clearest person, or the
/// middle frame when nobody is visible. Units without frames are skipped.
///
/// # Errors
/// Returns the first [`DetectError`] raised by the detector.
pub fn gate_units<D: FrameDetector>(
    units: &[SecondUnit],
    detector: &mut D,
) -> Result<Vec<UnitActivity>, DetectError> {
    let mut verdicts = Vec::with_capacity(units.len());
    let mut gate = ActivityGate::new();
    let mut previous_shot = None;
    for (index, unit) in units.iter().enumerate() {
        if previous_shot != Some(unit.shot.index) {
            gate = ActivityGate::new();
            previous_shot = Some(unit.shot.index);
        }
        let Some(middle) = unit.frames.get(unit.frames.len() / 2) else { continue };
        let (mut active, mut best, mut best_score) = (false, middle, 0.0);
        let mut sightings = Vec::with_capacity(unit.frames.len());
        for frame in &unit.frames {
            let mut detections = detector.detect(frame)?;
            active |= gate.observe(frame.time, &detections);
            let score = person_score(&detections);
            if score > best_score {
                (best, best_score) = (frame, score);
            }
            detections.retain(is_subject);
            sightings.push(Sighting { frame: frame.clone(), detections });
        }
        verdicts.push(UnitActivity { unit: index, active, frame: best.clone(), sightings });
    }
    Ok(verdicts)
}

fn keep_mask(active: &[bool], options: EventOptions) -> Vec<bool> {
    let mut keep = active.to_vec();
    let mut last_active: Option<usize> = None;
    for (i, _) in active.iter().enumerate().filter(|(_, flag)| **flag) {
        if let Some(last) = last_active
            && i - last - 1 <= options.max_gap
        {
            keep[last..i].fill(true);
        }
        last_active = Some(i);
        let from = i.saturating_sub(options.pad_before);
        let to = (i + options.pad_after + 1).min(keep.len());
        keep[from..to].fill(true);
    }
    keep
}

/// Groups active units into events, shot by shot.
///
/// Short idle gaps inside an activity are bridged, and each event is padded
/// so the model sees the scene just before and just after. A shot with no
/// activity still yields a one-unit event, so its setting gets described.
/// An event never spans two shots.
#[must_use]
pub fn build_events(units: &[SecondUnit], verdicts: &[UnitActivity], options: EventOptions) -> Vec<Event> {
    let max_units = options.max_units.max(1);
    let mut shots: BTreeMap<usize, Vec<&UnitActivity>> = BTreeMap::new();
    for verdict in verdicts {
        if let Some(unit) = units.get(verdict.unit) {
            shots.entry(unit.shot.index).or_default().push(verdict);
        }
    }
    let mut events = Vec::new();
    for (shot, members) in shots {
        let active: Vec<bool> = members.iter().map(|m| m.active).collect();
        let mut keep = keep_mask(&active, options);
        if !keep.contains(&true)
            && let Some(first) = keep.first_mut()
        {
            *first = true;
        }
        let flagged: Vec<(&UnitActivity, bool)> = members.into_iter().zip(keep).collect();
        for run in flagged.chunk_by(|a, b| a.1 == b.1).filter(|run| run[0].1) {
            for part in run.chunks(max_units) {
                events.push(Event {
                    index: events.len(),
                    shot,
                    units: part.iter().map(|(member, _)| member.unit).collect(),
                    frames: part.iter().map(|(member, _)| member.frame.clone()).collect(),
                });
            }
        }
    }
    events
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use vit_core::Shot;

    use super::*;

    fn detection(label: &'static str, confidence: f32, bbox: [f32; 4]) -> Detection {
        Detection { label, confidence, bbox }
    }

    fn person() -> Detection {
        detection("person", 0.8, [0.4, 0.4, 0.5, 0.6])
    }

    fn parked() -> Detection {
        detection("truck", 0.9, [0.1, 0.1, 0.5, 0.5])
    }

    fn units(seconds: std::ops::Range<u32>, shot: Shot) -> Vec<SecondUnit> {
        seconds
            .map(|second| SecondUnit {
                second,
                shot,
                frames: vec![Frame { time: f64::from(second), path: PathBuf::from(format!("{second}.jpg")) }],
            })
            .collect()
    }

    struct Scripted(HashMap<u32, Vec<Detection>>);

    impl FrameDetector for Scripted {
        fn detect(&mut self, frame: &Frame) -> Result<Vec<Detection>, DetectError> {
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let second = frame.time as u32;
            Ok(self.0.get(&second).cloned().unwrap_or_default())
        }
    }

    fn seconds_of(events: &[Event], units: &[SecondUnit]) -> Vec<Vec<u32>> {
        events.iter().map(|e| e.units.iter().map(|i| units[*i].second).collect()).collect()
    }

    fn observe_all(frames: &[Vec<Detection>]) -> Vec<bool> {
        let mut gate = ActivityGate::new();
        frames.iter().enumerate().map(|(i, detections)| gate.observe(i as f64 * 0.2, detections)).collect()
    }

    #[test]
    fn a_sure_person_counts_and_a_parked_or_distant_vehicle_does_not() {
        let far = detection("car", 0.9, [0.9, 0.0, 0.95, 0.05]);
        let frames = [vec![parked(), person()], vec![parked()], vec![parked(), far], vec![parked()]];
        assert_eq!(observe_all(&frames), [true, false, false, false]);
    }

    #[test]
    fn a_vehicle_that_was_not_there_at_the_start_is_activity_until_it_parks() {
        let arrived = detection("truck", 0.9, [0.5, 0.5, 0.9, 0.9]);
        let mut gate = ActivityGate::new();
        assert!(!gate.observe(0.0, &[parked()]));
        assert!(gate.observe(0.2, &[parked(), arrived.clone()]));
        assert!(gate.observe(10.0, &[parked(), arrived.clone()]), "still working after ten seconds");
        assert!(!gate.observe(20.3, &[parked(), arrived.clone()]), "treated as parked after standing still");
        assert!(!gate.observe(21.0, &[parked(), arrived]));
    }

    #[test]
    fn a_parked_vehicle_that_drives_off_is_activity() {
        let moved = detection("truck", 0.9, [0.5, 0.5, 0.9, 0.9]);
        assert_eq!(observe_all(&[vec![parked()], vec![parked()], vec![moved]]), [false, false, true]);
    }

    #[test]
    fn a_weak_person_detection_counts_only_while_it_moves() {
        let weak = |x: f32| detection("person", 0.12, [x, 0.4, x + 0.05, 0.6]);
        let frames =
            [vec![weak(0.2)], vec![weak(0.2)], vec![], vec![weak(0.2)], vec![weak(0.23)], vec![weak(0.26)]];
        assert_eq!(observe_all(&frames), [false, false, false, false, true, true]);
    }

    #[test]
    fn a_weak_box_far_from_any_earlier_one_and_a_weak_vehicle_are_ignored() {
        let weak_person = |x: f32| detection("person", 0.12, [x, 0.4, x + 0.05, 0.6]);
        let phantom = detection("car", 0.15, [0.1, 0.2, 0.5, 0.9]);
        let frames = [vec![weak_person(0.2)], vec![weak_person(0.7)], vec![phantom]];
        assert_eq!(observe_all(&frames), [false, false, false]);
    }

    #[test]
    fn events_bridge_gaps_pad_and_stay_inside_a_shot() {
        let shot_a = Shot { index: 0, start: 0.0, end: 10.0 };
        let shot_b = Shot { index: 1, start: 10.0, end: 14.0 };
        let mut all = units(0..10, shot_a);
        all.extend(units(10..14, shot_b));
        let mut detector = Scripted(HashMap::from([(3, vec![person()]), (5, vec![person()])]));
        let verdicts = gate_units(&all, &mut detector).expect("invariant: scripted detector");
        let events = build_events(&all, &verdicts, EventOptions::default());
        assert_eq!(seconds_of(&events, &all), vec![vec![2, 3, 4, 5, 6, 7], vec![10]]);
        assert_eq!(events.iter().map(|e| (e.index, e.shot)).collect::<Vec<_>>(), vec![(0, 0), (1, 1)]);
    }

    #[test]
    fn long_events_are_split() {
        let all = units(0..7, Shot { index: 0, start: 0.0, end: 7.0 });
        let mut detector = Scripted((0..7).map(|s| (s, vec![person()])).collect());
        let verdicts = gate_units(&all, &mut detector).expect("invariant: scripted detector");
        let options = EventOptions { max_units: 3, ..EventOptions::default() };
        let sizes: Vec<_> = build_events(&all, &verdicts, options).iter().map(|e| e.units.len()).collect();
        assert_eq!(sizes, vec![3, 3, 1]);
    }

    #[test]
    fn gate_picks_the_frame_with_the_clearest_person() {
        let frames: Vec<Frame> = (0..3_u32)
            .map(|i| Frame { time: 1.0 + f64::from(i) / 3.0, path: PathBuf::from(format!("f{i}.jpg")) })
            .collect();
        struct ByPath;
        impl FrameDetector for ByPath {
            fn detect(&mut self, frame: &Frame) -> Result<Vec<Detection>, DetectError> {
                Ok(match frame.path.to_str() {
                    Some("f0.jpg") => vec![detection("person", 0.2, [0.4, 0.4, 0.5, 0.6])],
                    Some("f2.jpg") => vec![detection("person", 0.9, [0.4, 0.4, 0.5, 0.6])],
                    _ => Vec::new(),
                })
            }
        }
        let unit =
            SecondUnit { second: 1, shot: Shot { index: 0, start: 0.0, end: 5.0 }, frames: frames.clone() };
        let verdicts = gate_units(&[unit], &mut ByPath).expect("invariant: infallible detector");
        assert!(verdicts[0].active);
        assert_eq!(verdicts[0].frame, frames[2]);
        let seen: Vec<usize> = verdicts[0].sightings.iter().map(|s| s.detections.len()).collect();
        assert_eq!(seen, vec![1, 0, 1]);
    }

    #[test]
    fn detector_state_resets_between_shots() {
        let mut all = units(0..1, Shot { index: 0, start: 0.0, end: 1.0 });
        all.extend(units(1..2, Shot { index: 1, start: 1.0, end: 2.0 }));
        let moved = detection("truck", 0.9, [0.3, 0.3, 0.7, 0.7]);
        let mut detector = Scripted(HashMap::from([(0, vec![parked()]), (1, vec![moved])]));
        let verdicts = gate_units(&all, &mut detector).expect("invariant: scripted detector");
        assert_eq!(verdicts.iter().map(|v| v.active).collect::<Vec<_>>(), vec![false, false]);
    }
}
