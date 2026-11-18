//! Describes an event with every person, vehicle and animal listed once with typed details,
//! optionally helped by enlarged close-ups cut from the frames by the detector.

use std::path::PathBuf;

use serde::Deserialize;
use serde_json::{Value, json};
use vit_core::{Entity, EntityKind, Lighting, SecondUnit};
use vit_events::Event;

use crate::event::{frame_parts, image_part, optional_string, scene_change_schemas, second_schema};
use crate::{ChatClient, EventDescription, EventSecond, LlmError, SceneChange};

/// Instructions for an event described with a list of entities. Separate from
/// [`crate::EVENT_PROMPT`] so that changing one does not change the other's measured results.
pub const DETAIL_PROMPT: &str = "You describe CCTV footage for a searchable timeline. You receive one \
frame per second of a short event, in time order; each frame is labelled with its second of the video. \
After the frames there may be close-ups: enlarged cut-outs of single people or vehicles taken from those \
frames, each labelled with its second. Use them to read details. Two close-ups may show the same person \
or vehicle, and a close-up may show something that is neither. \
First list in entities every person, every vehicle and every animal visible in the event, once each, \
including clearly visible parked vehicles. Give each a short id (P1, P2 for people, V1 for vehicles, A1 \
for animals) and fill in every detail you can actually see. For a person: the category (man, woman, \
child, or person when unclear), upper clothing, lower clothing and headwear, each with its colour, and \
in carrying everything they carry, hold, push, pull or ride. For a vehicle: the category (hatchback, \
sedan, SUV, pickup, van, truck, bus, motorcycle, bicycle), body colour, make, model and number plate. \
For an animal: the category and coat colour. In features put anything else that tells it apart (hair, \
build, lettering, roof rack, damage, lights on). Never guess: give a make or model only when the badge \
or the shape is unmistakable, give a plate only when every character is legible, and use null for \
anything that is not visible, too small or too blurred. Describe people by clothing and appearance; \
never guess identity. \
Then write one entry for every labelled second. In present list the ids of the entities visible in that \
second. Every entry must stand on its own: the caption says what each of them is doing, naming them in \
plain words (the man in the red jacket, the white hatchback) and not by id, even when nothing changed \
since the previous second; actions lists what they do, with the direction of movement; objects lists \
everything carried, held, pushed, pulled or put down. Name objects specifically (for example mattress, \
wheelie bin, shopping trolley, bag, branches) rather than as generic items. Report only what is visible. \
A label may say the camera moved in that second; then mention the camera movement in that entry's \
environment_change. Describe the environment once: where we are, the background and the fixed objects. \
Compare the first and the last frame carefully: list in left_behind every object that is in the scene at \
the end but was not there at the start (bags, waste, furniture, anything put down or uncovered), and in \
removed everything that was there at the start and is gone at the end, each with the second in which \
that change first shows. In each entry's environment_change say what in the setting changed in that \
second (an object left or uncovered, the camera moving, lighting) or leave it empty. Read each frame's \
burned-in timestamp exactly and in full as shown (date, time and weekday), and the camera label. Reply \
with a single JSON object matching the schema.";

/// Added to [`DETAIL_PROMPT`] only when a close-up carries a hint, so that describing without
/// hints stays exactly as measured.
pub const HINT_PROMPT: &str = " A close-up's label may end with a suggestion from an automatic \
classifier: a likely vehicle make, or whether a person looks like a man or a woman. The classifier is \
usually right but can be wrong. Give a suggested make when the vehicle's badge or shape agrees with it \
or does not contradict it, and use a suggested man or woman unless what you see contradicts it; ignore \
a suggestion that does not fit what you see. Never mention the classifier or a suggestion anywhere in \
your reply: a make you do not accept is null.";

/// An enlarged cut-out of one detected person or vehicle, saved as a JPEG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloseUpImage {
    pub path: PathBuf,
    /// What the detector took it for, e.g. `person` or `car`.
    pub label: String,
    /// Second of the video the cut-out is from.
    pub second: u32,
    /// What a classifier suggests about the subject, e.g. `the make is probably Audi`.
    pub hint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct DetailSecond {
    second: u32,
    caption: String,
    present: Vec<String>,
    actions: Vec<String>,
    objects: Vec<String>,
    change: String,
    environment_change: String,
    overlay_timestamp: Option<String>,
}

/// The model's reply in the details format.
#[derive(Debug, Clone, PartialEq, Deserialize)]
struct DetailDescription {
    summary: String,
    environment: String,
    lighting: Lighting,
    camera_name: Option<String>,
    entities: Vec<Entity>,
    seconds: Vec<DetailSecond>,
    left_behind: Vec<SceneChange>,
    removed: Vec<SceneChange>,
}

impl DetailDescription {
    /// Writes each second's actors out in full from the entity list, so every second can be
    /// searched for a detail the model stated once.
    fn into_description(self) -> EventDescription {
        let mut entities = self.entities;
        entities.iter_mut().for_each(Entity::normalise);
        let label = |id: &String| {
            let wanted = id.trim();
            entities
                .iter()
                .find(|entity| entity.id.trim().eq_ignore_ascii_case(wanted))
                .map_or_else(|| wanted.to_owned(), Entity::label)
        };
        let seconds = self
            .seconds
            .into_iter()
            .map(|entry| EventSecond {
                second: entry.second,
                caption: entry.caption,
                actors: entry.present.iter().map(label).collect(),
                actions: entry.actions,
                objects: entry.objects,
                change: entry.change,
                environment_change: entry.environment_change,
                overlay_timestamp: entry.overlay_timestamp,
            })
            .collect();
        EventDescription {
            summary: self.summary,
            environment: self.environment,
            lighting: self.lighting,
            camera_name: self.camera_name,
            seconds,
            left_behind: self.left_behind,
            removed: self.removed,
            entities,
        }
    }
}

fn entity_schema() -> Value {
    let optional = |description: &str| json!({"anyOf": [{"type": "string"}, {"type": "null"}], "description": description});
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["id", "kind", "category", "colour", "upper_clothing", "lower_clothing", "headwear",
                     "carrying", "make", "model", "plate", "features", "first_second", "last_second"],
        "properties": {
            "id": {"type": "string", "description": "P1, P2 for people; V1 for vehicles; A1 for animals."},
            "kind": {"type": "string", "enum": EntityKind::ALL.map(EntityKind::as_str)},
            "category": {"type": "string", "description": "man, woman, child, person; hatchback, sedan, SUV, \
                 pickup, van, truck, bus, motorcycle, bicycle; dog, cat."},
            "colour": optional("Body colour of a vehicle or coat of an animal; null for a person."),
            "upper_clothing": optional("Colour and garment, e.g. dark blue hooded jacket; null if not a person."),
            "lower_clothing": optional("Colour and garment, e.g. light grey jeans; null if not a person."),
            "headwear": optional("Colour and kind, e.g. white cap, hood up; null if none or not visible."),
            "carrying": optional("What a person carries, holds, pushes, pulls or rides; null if nothing."),
            "make": optional("Vehicle make, only if the badge or shape is unmistakable; otherwise null."),
            "model": optional("Vehicle model, only if unmistakable; otherwise null."),
            "plate": optional("Number plate, only if every character is legible; otherwise null."),
            "features": optional("Anything else that tells it apart; null if nothing."),
            "first_second": {"type": "integer"},
            "last_second": {"type": "integer"},
        },
    })
}

/// JSON schema of a reply in the details format.
#[must_use]
pub fn detail_schema() -> Value {
    let present = json!({"type": "array", "items": {"type": "string"},
                         "description": "Ids of the entities visible in this second."});
    let (left_behind, removed) = scene_change_schemas();
    // Field order matters: the model writes fields in this order, so the entities come before
    // the seconds that refer to them, and the per-second walk-through before the lists that
    // depend on having compared the whole event.
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["summary", "environment", "lighting", "camera_name", "entities", "seconds",
                     "left_behind", "removed"],
        "properties": {
            "summary": {"type": "string", "description": "Two or three sentences on what happened in the event."},
            "environment": {"type": "string", "description": "Where we are: setting, background, fixed objects."},
            "lighting": {"type": "string", "enum": Lighting::ALL.map(Lighting::as_str)},
            "camera_name": optional_string(),
            "entities": {"type": "array", "items": entity_schema(),
                         "description": "Every person, vehicle and animal in the event, once each."},
            "seconds": {"type": "array", "items": second_schema("present", present)},
            "left_behind": left_behind,
            "removed": removed,
        },
    })
}

fn close_up_label(close_up: &CloseUpImage) -> String {
    let subject = format!("Close-up of a {} at second {}, enlarged", close_up.label, close_up.second);
    match &close_up.hint {
        Some(hint) => format!("{subject}. A classifier suggests {hint}:"),
        None => format!("{subject}:"),
    }
}

async fn detail_messages(
    units: &[SecondUnit],
    event: &Event,
    camera_moved: &[bool],
    close_ups: &[CloseUpImage],
) -> Result<Value, LlmError> {
    let mut content = frame_parts(units, event, camera_moved).await?;
    for close_up in close_ups {
        content.push(json!({"type": "text", "text": close_up_label(close_up)}));
        content.push(image_part(&close_up.path).await?);
    }
    let prompt = if close_ups.iter().any(|close_up| close_up.hint.is_some()) {
        format!("{DETAIL_PROMPT}{HINT_PROMPT}")
    } else {
        DETAIL_PROMPT.to_owned()
    };
    Ok(json!([
        {"role": "system", "content": prompt},
        {"role": "user", "content": content},
    ]))
}

/// Asks the model to describe one event with a typed list of its people, vehicles and animals.
///
/// `camera_moved` is parallel to `units`. `close_ups` are enlarged cut-outs from the event's
/// frames, shown after them; it may be empty. In the result every second's actors are the
/// full descriptions of the entities present, and the entities themselves are kept too.
///
/// # Errors
/// Returns an [`LlmError`] if a frame or close-up cannot be read or the call fails.
pub async fn describe_event_details(
    client: &ChatClient,
    units: &[SecondUnit],
    event: &Event,
    camera_moved: &[bool],
    close_ups: &[CloseUpImage],
) -> Result<EventDescription, LlmError> {
    let messages = detail_messages(units, event, camera_moved, close_ups).await?;
    let label = format!("event {} (details)", event.index);
    let reply: DetailDescription =
        client.complete_json(messages, "event_details", detail_schema(), &label).await?;
    Ok(reply.into_description())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_requires_every_field_and_lists_entities_before_seconds() {
        let schema = detail_schema();
        for object in
            [&schema, &schema["properties"]["entities"]["items"], &schema["properties"]["seconds"]["items"]]
        {
            assert_eq!(object["additionalProperties"], json!(false));
            let required = object["required"].as_array().expect("invariant: schema lists required fields");
            let properties = object["properties"].as_object().expect("invariant: schema has properties");
            assert_eq!(required.len(), properties.len());
            assert!(required.iter().filter_map(Value::as_str).all(|name| properties.contains_key(name)));
        }
        let order: Vec<&String> =
            schema["properties"].as_object().expect("invariant: schema has properties").keys().collect();
        let position = |name: &str| order.iter().position(|key| *key == name);
        assert!(position("entities") < position("seconds"));
        assert!(position("seconds") < position("left_behind"));
    }

    #[test]
    fn a_reply_becomes_a_description_with_full_actor_text_in_every_second() {
        let reply = r#"{"summary":"s","environment":"street","lighting":"day","camera_name":null,
            "entities":[{"id":"V1","kind":"vehicle","category":"hatchback","colour":"white","upper_clothing":null,
              "lower_clothing":null,"headwear":null,"carrying":null,"make":"Toyota","model":null,"plate":null,
              "features":null,"first_second":4,"last_second":5},
             {"id":"P1","kind":"person","category":"woman","colour":null,"upper_clothing":"red jacket",
              "lower_clothing":"black trousers","headwear":null,"carrying":"white bag","make":null,"model":null,
              "plate":null,"features":null,"first_second":5,"last_second":5}],
            "seconds":[{"second":4,"caption":"c","present":["V1"],"actions":[],"objects":[],"change":"",
              "environment_change":"","overlay_timestamp":null},
             {"second":5,"caption":"c","present":[" p1 ","X9"],"actions":[],"objects":[],"change":"",
              "environment_change":"","overlay_timestamp":null}],
            "left_behind":[],"removed":[]}"#;
        let parsed: DetailDescription = crate::extract_json(reply).expect("invariant: valid fixture");
        let description = parsed.into_description();
        assert_eq!(description.entities.len(), 2);
        assert_eq!(description.seconds[0].actors, vec!["white Toyota hatchback (V1)".to_owned()]);
        assert_eq!(
            description.seconds[1].actors,
            vec!["woman (P1): red jacket, black trousers; with white bag".to_owned(), "X9".to_owned()]
        );
    }

    #[test]
    fn a_hint_is_added_to_the_label_of_its_close_up_only() {
        let mut close_up = CloseUpImage {
            path: PathBuf::from("e_0000_0.jpg"),
            label: "car".to_owned(),
            second: 7,
            hint: None,
        };
        assert_eq!(close_up_label(&close_up), "Close-up of a car at second 7, enlarged:");
        close_up.hint = Some("the make is probably Audi".to_owned());
        assert_eq!(
            close_up_label(&close_up),
            "Close-up of a car at second 7, enlarged. A classifier suggests the make is probably Audi:"
        );
    }

    #[test]
    fn the_detail_prompt_is_its_own_text() {
        assert!(DETAIL_PROMPT.contains("entities") && !crate::EVENT_PROMPT.contains("entities"));
    }
}
