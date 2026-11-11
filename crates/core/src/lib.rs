//! Shared data types: frames, shots, per-second units and the records that
//! make up a video's timeline.
//!
//! `SecondRecord` serialises to the same JSON as the Python reference
//! implementation, so timelines from either can be scored the same way.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// A sampled frame and its position in the video, in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub time: f64,
    pub path: PathBuf,
}

/// A continuous camera segment covering `[start, end)` seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shot {
    pub index: usize,
    pub start: f64,
    pub end: f64,
}

impl Shot {
    /// Returns true if `time` (seconds) falls inside this shot.
    #[must_use]
    pub fn contains(&self, time: f64) -> bool {
        self.start <= time && time < self.end
    }
}

/// The frames of one second of video that belong to a single shot.
#[derive(Debug, Clone, PartialEq)]
pub struct SecondUnit {
    pub second: u32,
    pub shot: Shot,
    pub frames: Vec<Frame>,
}

impl SecondUnit {
    /// Start of the unit in video seconds, clipped to its shot.
    #[must_use]
    pub fn t_start(&self) -> f64 {
        f64::from(self.second).max(self.shot.start)
    }

    /// End of the unit in video seconds, clipped to its shot.
    #[must_use]
    pub fn t_end(&self) -> f64 {
        f64::from(self.second + 1).min(self.shot.end)
    }
}

/// Kind of footage, as judged by the describing model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lighting {
    Day,
    NightIr,
    LowLight,
    #[default]
    Unknown,
}

impl Lighting {
    /// Every value, in a stable order.
    pub const ALL: [Self; 4] = [Self::Day, Self::NightIr, Self::LowLight, Self::Unknown];

    /// Stable lower-case name, identical to the JSON form.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Day => "day",
            Self::NightIr => "night_ir",
            Self::LowLight => "low_light",
            Self::Unknown => "unknown",
        }
    }
}

/// What is reported for one second of one shot.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SecondDescription {
    pub caption: String,
    pub actors: Vec<String>,
    pub actions: Vec<String>,
    pub objects: Vec<String>,
    pub change: String,
    pub environment: String,
    pub environment_change: String,
    pub lighting: Lighting,
    pub overlay_timestamp: Option<String>,
    pub camera_name: Option<String>,
}

/// One timeline row: a described second with its position in the video.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecondRecord {
    pub second: u32,
    pub shot: usize,
    pub t_start: f64,
    pub t_end: f64,
    pub frames: Vec<String>,
    pub model: String,
    pub description: SecondDescription,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shot_contains_is_half_open() {
        let shot = Shot { index: 0, start: 1.0, end: 2.0 };
        assert!(shot.contains(1.0));
        assert!(!shot.contains(2.0));
    }

    #[test]
    fn unit_times_are_clipped_to_the_shot() {
        let shot = Shot { index: 1, start: 26.47, end: 41.07 };
        let unit = SecondUnit { second: 26, shot, frames: Vec::new() };
        assert_eq!((unit.t_start(), unit.t_end()), (26.47, 27.0));
    }

    #[test]
    fn lighting_names_match_their_json_form() {
        for lighting in Lighting::ALL {
            let json = serde_json::to_string(&lighting).expect("invariant: plain enum");
            assert_eq!(json, format!("\"{}\"", lighting.as_str()));
        }
    }

    #[test]
    fn record_matches_the_python_json_shape() {
        let text = r#"{"second":3,"shot":0,"t_start":3.0,"t_end":4.0,"frames":["f.jpg"],
            "model":"m","description":{"caption":"c","actors":[],"actions":[],"objects":[],
            "change":"","environment":"e","environment_change":"","lighting":"day",
            "overlay_timestamp":null,"camera_name":"cam"}}"#;
        let record: SecondRecord = serde_json::from_str(text).expect("invariant: valid fixture");
        assert_eq!(record.description.lighting, Lighting::Day);
        assert_eq!(record.description.camera_name.as_deref(), Some("cam"));
    }
}
