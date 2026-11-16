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

impl Frame {
    /// The whole second of the video this frame falls in.
    #[must_use]
    pub fn second(&self) -> u32 {
        // Truncation is intended; frame times are never negative.
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let second = self.time.floor() as u32;
        second
    }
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

/// What kind of thing an [`Entity`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityKind {
    Person,
    Vehicle,
    Animal,
}

impl EntityKind {
    /// Every value, in a stable order.
    pub const ALL: [Self; 3] = [Self::Person, Self::Vehicle, Self::Animal];

    /// Stable lower-case name, identical to the JSON form.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Person => "person",
            Self::Vehicle => "vehicle",
            Self::Animal => "animal",
        }
    }
}

/// One person, vehicle or animal seen during an event, described once for the whole event.
///
/// A field is `None` when the detail does not apply or could not be seen; nothing is guessed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entity {
    /// Short name unique within the event, e.g. `P1` or `V2`.
    pub id: String,
    pub kind: EntityKind,
    /// What it is, e.g. "man", "child", "hatchback", "pickup truck", "dog".
    pub category: String,
    /// Body colour of a vehicle or coat of an animal.
    pub colour: Option<String>,
    pub upper_clothing: Option<String>,
    pub lower_clothing: Option<String>,
    pub headwear: Option<String>,
    /// What a person carries, holds, pushes, pulls or rides.
    pub carrying: Option<String>,
    pub make: Option<String>,
    pub model: Option<String>,
    /// Number plate, only when every character could be read.
    pub plate: Option<String>,
    /// Anything else that tells it apart.
    pub features: Option<String>,
    /// First and last second of the video in which it is visible.
    pub first_second: u32,
    pub last_second: u32,
}

/// Longest text still taken as a number plate.
const MAX_PLATE_LENGTH: usize = 12;

/// True if `text` looks like a number plate. Models sometimes write a remark such as "plate
/// visible but not legible" where no plate could be read; that must not be kept as one.
fn is_plate(text: &str) -> bool {
    text.chars().count() <= MAX_PLATE_LENGTH
        && text.chars().any(|c| c.is_ascii_digit())
        && text.chars().all(|c| c.is_alphanumeric() || c == ' ' || c == '-')
}

impl Entity {
    /// Cleans a model's reply in place: text is trimmed, blank details become `None`, and a
    /// plate that does not look like one is dropped. Call once, when the reply is parsed.
    pub fn normalise(&mut self) {
        let details = [
            &mut self.colour,
            &mut self.upper_clothing,
            &mut self.lower_clothing,
            &mut self.headwear,
            &mut self.carrying,
            &mut self.make,
            &mut self.model,
            &mut self.plate,
            &mut self.features,
        ];
        for detail in details {
            *detail = detail.take().map(|text| text.trim().to_owned()).filter(|text| !text.is_empty());
        }
        self.plate = self.plate.take().filter(|plate| is_plate(plate));
        self.id = self.id.trim().to_owned();
        self.category = self.category.trim().to_owned();
    }

    /// One line naming the entity with every known detail, used as its actor text.
    ///
    /// # Examples
    /// A white Toyota hatchback with id `V1` and plate `AB12 CDE` reads
    /// `white Toyota hatchback (V1), plate AB12 CDE`.
    #[must_use]
    pub fn label(&self) -> String {
        let head: Vec<&str> = match self.kind {
            EntityKind::Person => vec![&self.category],
            EntityKind::Vehicle | EntityKind::Animal => {
                [self.colour.as_deref(), self.make.as_deref(), self.model.as_deref(), Some(&*self.category)]
                    .into_iter()
                    .flatten()
                    .collect()
            }
        };
        let mut label = format!("{} ({})", head.join(" "), self.id);
        let worn: Vec<&str> = [&self.upper_clothing, &self.lower_clothing, &self.headwear]
            .into_iter()
            .filter_map(|worn| worn.as_deref())
            .collect();
        if !worn.is_empty() {
            label.push_str(&format!(": {}", worn.join(", ")));
        }
        if let Some(carried) = &self.carrying {
            label.push_str(&format!("; with {carried}"));
        }
        if let Some(plate) = &self.plate {
            label.push_str(&format!(", plate {plate}"));
        }
        if let Some(features) = &self.features {
            label.push_str(&format!("; {features}"));
        }
        label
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

    fn entity(kind: EntityKind, category: &str) -> Entity {
        Entity {
            id: "X1".to_owned(),
            kind,
            category: category.to_owned(),
            colour: None,
            upper_clothing: None,
            lower_clothing: None,
            headwear: None,
            carrying: None,
            make: None,
            model: None,
            plate: None,
            features: None,
            first_second: 0,
            last_second: 0,
        }
    }

    #[test]
    fn entity_labels_list_only_the_known_details() {
        let text = |value: &str| Some(value.to_owned());
        let mut car = Entity {
            colour: text("white"),
            make: text(" Toyota "),
            plate: text("AB12 CDE"),
            model: text(" "),
            ..entity(EntityKind::Vehicle, "hatchback")
        };
        car.normalise();
        assert_eq!(car.model, None);
        assert_eq!(car.label(), "white Toyota hatchback (X1), plate AB12 CDE");
        let walker = Entity {
            upper_clothing: text("red jacket"),
            headwear: text("white cap"),
            carrying: text("white bag"),
            features: text("grey beard"),
            ..entity(EntityKind::Person, "man")
        };
        assert_eq!(walker.label(), "man (X1): red jacket, white cap; with white bag; grey beard");
        assert_eq!(entity(EntityKind::Animal, "dog").label(), "dog (X1)");
    }

    #[test]
    fn only_text_that_looks_like_a_plate_is_kept_as_one() {
        for plate in ["AB12 CDE", "H44-KLM", " 7XYZ123 "] {
            let mut car = Entity { plate: Some(plate.to_owned()), ..entity(EntityKind::Vehicle, "car") };
            car.normalise();
            assert_eq!(car.plate.as_deref(), Some(plate.trim()));
        }
        for remark in
            ["", "Plate visible but characters not legible", "not legible", "RC096 partially", "ABC"]
        {
            let mut car = Entity { plate: Some(remark.to_owned()), ..entity(EntityKind::Vehicle, "car") };
            car.normalise();
            assert_eq!(car.plate, None, "{remark}");
        }
    }

    #[test]
    fn a_frame_knows_its_second() {
        assert_eq!(Frame { time: 26.99, path: PathBuf::from("f.jpg") }.second(), 26);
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
