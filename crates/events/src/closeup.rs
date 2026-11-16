//! Chooses which detections of an event are worth showing the model enlarged.

use vit_core::Frame;
use vit_detect::{Detection, overlap};

use crate::{MOVED_OVERLAP, PERSON, STILL_OVERLAP, SURE, Sighting, centre_distance, is_subject, longer_side};

/// A box seen this long after a track's last box can still continue it.
const LINK_SECONDS: f64 = 1.0;
/// A box overlapping a track's last box this much continues it.
const LINK_OVERLAP: f32 = 0.1;
/// A track seen in fewer frames than this is taken as a false alarm.
const MIN_SIGHTINGS: usize = 2;
/// A box this close to the picture edge, as a share of the picture, is probably cut off.
const EDGE: f32 = 0.005;

/// One detection chosen to be shown enlarged, and the frame it is cut from.
#[derive(Debug, Clone, PartialEq)]
pub struct CloseUp {
    pub frame: Frame,
    /// `[x1, y1, x2, y2]` as fractions of the frame size.
    pub bbox: [f32; 4],
    /// The detector's name for it, e.g. `person` or `car`.
    pub label: &'static str,
}

/// The boxes of what is probably one person or vehicle, linked from frame to frame.
struct Track {
    person: bool,
    first: [f32; 4],
    last: [f32; 4],
    last_time: f64,
    sightings: usize,
    sure: bool,
    best_score: f32,
    best: CloseUp,
}

impl Track {
    fn start(detection: &Detection, frame: &Frame) -> Self {
        let mut track = Self {
            person: detection.label == PERSON,
            first: detection.bbox,
            last: detection.bbox,
            last_time: frame.time,
            sightings: 0,
            sure: false,
            best_score: f32::MIN,
            best: CloseUp { frame: frame.clone(), bbox: detection.bbox, label: detection.label },
        };
        track.extend(detection, frame);
        track
    }

    /// How well `detection`, seen at `time`, continues this track; `None` if it cannot.
    fn fit(&self, detection: &Detection, time: f64) -> Option<(f32, f32)> {
        let free = self.last_time < time && time - self.last_time <= LINK_SECONDS;
        if !free || self.person != (detection.label == PERSON) {
            return None;
        }
        let bbox = &detection.bbox;
        let (shared, distance) = (overlap(bbox, &self.last), centre_distance(bbox, &self.last));
        (shared >= LINK_OVERLAP || distance <= longer_side(bbox)).then_some((shared, distance))
    }

    fn extend(&mut self, detection: &Detection, frame: &Frame) {
        (self.last, self.last_time) = (detection.bbox, frame.time);
        self.sightings += 1;
        self.sure |= detection.confidence >= SURE;
        let score = view_score(detection);
        if score > self.best_score {
            self.best_score = score;
            self.best = CloseUp { frame: frame.clone(), bbox: detection.bbox, label: detection.label };
        }
    }

    fn moved(&self) -> bool {
        overlap(&self.first, &self.last) < STILL_OVERLAP
    }

    /// A weakly detected person counts only if the box moved, as in the activity gate: a
    /// faint box that stays put is a post or a bin.
    fn is_real(&self) -> bool {
        self.sightings >= MIN_SIGHTINGS && (self.sure || overlap(&self.first, &self.last) < MOVED_OVERLAP)
    }
}

/// Larger and surer boxes show more; a box cut off by the picture edge shows less.
fn view_score(detection: &Detection) -> f32 {
    let cut_off = detection.bbox.iter().any(|edge| *edge < EDGE || *edge > 1.0 - EDGE);
    detection.area() * detection.confidence * if cut_off { 0.5 } else { 1.0 }
}

fn link(tracks: &mut Vec<Track>, sighting: &Sighting) {
    let mut detections: Vec<&Detection> = sighting
        .detections
        .iter()
        .filter(|d| is_subject(d) && (d.label == PERSON || d.confidence >= SURE))
        .collect();
    detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    for detection in detections {
        let nearest = tracks
            .iter_mut()
            .filter_map(|track| track.fit(detection, sighting.frame.time).map(|fit| (track, fit)))
            .max_by(|(_, a), (_, b)| a.0.total_cmp(&b.0).then(b.1.total_cmp(&a.1)));
        match nearest {
            Some((track, _)) => track.extend(detection, &sighting.frame),
            None => tracks.push(Track::start(detection, &sighting.frame)),
        }
    }
}

/// Picks up to `max` close-ups from the detections of one event, at most one per person or
/// vehicle, each from the frame that shows it largest and clearest.
///
/// `sightings` must be in time order. Boxes are linked from frame to frame into tracks; a
/// track seen only once, or a faint person box that never moves, is dropped as a false
/// alarm. Things that moved are preferred over things that stood still (parked vehicles),
/// then those seen in more frames. The result is in time order.
#[must_use]
pub fn select_close_ups<'a>(sightings: impl IntoIterator<Item = &'a Sighting>, max: usize) -> Vec<CloseUp> {
    let mut tracks = Vec::new();
    for sighting in sightings {
        link(&mut tracks, sighting);
    }
    tracks.retain(Track::is_real);
    tracks.sort_by(|a, b| b.moved().cmp(&a.moved()).then(b.sightings.cmp(&a.sightings)));
    let mut chosen: Vec<CloseUp> = tracks.into_iter().take(max).map(|track| track.best).collect();
    chosen.sort_by(|a, b| a.frame.time.total_cmp(&b.frame.time));
    chosen
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn sighting(index: u32, detections: Vec<Detection>) -> Sighting {
        let frame = Frame { time: f64::from(index) * 0.2, path: PathBuf::from(format!("f{index}.jpg")) };
        Sighting { frame, detections }
    }

    fn walker(x: f32, confidence: f32) -> Detection {
        Detection { label: "person", confidence, bbox: [x, 0.4, x + 0.05, 0.6] }
    }

    fn car(x: f32, width: f32) -> Detection {
        Detection { label: "car", confidence: 0.9, bbox: [x, 0.5, x + width, 0.7] }
    }

    #[test]
    fn one_close_up_per_track_from_its_largest_uncut_view() {
        let frames = [
            sighting(0, vec![car(0.0, 0.3), walker(0.50, 0.8)]),
            sighting(1, vec![car(0.2, 0.2), walker(0.52, 0.9)]),
            sighting(2, vec![car(0.35, 0.1), walker(0.54, 0.7)]),
        ];
        let chosen = select_close_ups(&frames, 6);
        let summary: Vec<_> = chosen.iter().map(|c| (c.label, c.frame.path.to_str())).collect();
        assert_eq!(summary, vec![("car", Some("f1.jpg")), ("person", Some("f1.jpg"))]);
    }

    #[test]
    fn false_alarms_are_dropped_and_movers_come_before_parked_vehicles() {
        let post = || Detection { label: "person", confidence: 0.12, bbox: [0.8, 0.1, 0.82, 0.3] };
        let parked = || car(0.1, 0.3);
        let frames = [
            sighting(0, vec![parked(), post(), walker(0.3, 0.8)]),
            sighting(1, vec![parked(), post(), walker(0.36, 0.8), walker(0.9, 0.5)]),
            sighting(2, vec![parked(), post(), walker(0.42, 0.8)]),
        ];
        let labels = |max| select_close_ups(&frames, max).iter().map(|c| c.label).collect::<Vec<_>>();
        assert_eq!(labels(6), vec!["person", "car"], "the post and the one-frame box are dropped");
        assert_eq!(labels(1), vec!["person"], "the walker moved, the car did not");
        assert!(labels(0).is_empty());
    }

    #[test]
    fn a_faint_person_who_moves_is_kept_and_weak_vehicles_are_ignored() {
        let phantom = || Detection { label: "car", confidence: 0.2, bbox: [0.1, 0.1, 0.5, 0.5] };
        let frames = [
            sighting(0, vec![walker(0.20, 0.12), phantom()]),
            sighting(1, vec![walker(0.23, 0.12), phantom()]),
            sighting(2, vec![walker(0.26, 0.12), phantom()]),
        ];
        let chosen = select_close_ups(&frames, 6);
        assert_eq!(chosen.iter().map(|c| c.label).collect::<Vec<_>>(), vec!["person"]);
    }

    #[test]
    fn a_gap_longer_than_a_second_starts_a_new_track() {
        let frames = [
            sighting(0, vec![walker(0.2, 0.8)]),
            sighting(1, vec![walker(0.2, 0.8)]),
            sighting(10, vec![walker(0.2, 0.8)]),
            sighting(11, vec![walker(0.2, 0.8)]),
        ];
        assert_eq!(select_close_ups(&frames, 6).len(), 2);
    }
}
