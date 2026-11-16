use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vit_core::{Entity, Lighting, SecondUnit};
use vit_events::Event;

use crate::{ChatClient, LlmError};

/// Instructions given to the model for every event.
pub const EVENT_PROMPT: &str = "You describe CCTV footage for a searchable timeline. You receive one \
frame per second of a short event, in time order; each frame is labelled with its second of the video. \
Write one entry for every labelled second. Every entry must stand on its own: restate who is present, \
what each person is doing, and everything they carry, hold, push, pull or ride (in actors, actions and \
objects), even when nothing changed since the previous second. Name objects specifically (for example \
mattress, wheelie bin, shopping trolley, bag, branches) rather than as generic items. Report only what is \
visible. Describe people by clothing and appearance; never guess identity. A label may say the camera \
moved in that second; then mention the camera movement in that entry's environment_change. Describe the environment once: where we are, the background and the \
fixed objects. Compare the first and the last frame carefully: list in left_behind every object that is \
in the scene at the end but was not there at the start (bags, waste, furniture, anything put down or \
uncovered), and in removed everything that was there at the start and is gone at the end, each with the \
second in which that change first shows. In each \
entry's environment_change say what in the setting changed in that second (an object left or uncovered, \
the camera moving, lighting) or leave it empty. Read each frame's burned-in \
timestamp exactly and in full as shown (date, time and weekday), and the camera label. Reply with a single JSON object matching the schema.";

/// Instructions for an event shown as a video clip instead of frames.
pub const CLIP_PROMPT: &str = "You describe CCTV footage for a searchable timeline. You receive a short \
video clip of an event. The message says which seconds of the full recording the clip covers; clip time \
0:00 is the first of them. Write one entry for every one of those seconds, numbered by second of the full \
recording. Every entry must stand on its own: restate who is present, \
what each person is doing, and everything they carry, hold, push, pull or ride (in actors, actions and \
objects), even when nothing changed since the previous second. Name objects specifically (for example \
mattress, wheelie bin, shopping trolley, bag, branches) rather than as generic items. Report only what is \
visible. Describe people by clothing and appearance; never guess identity. The message may say the camera \
moved in a second; then mention the camera movement in that entry's environment_change. Describe the \
environment once: where we are, the background and the fixed objects. Compare the start and the end of \
the clip carefully: list in left_behind every object that is in the scene at the end but was not there at \
the start (bags, waste, furniture, anything put down or uncovered), and in removed everything that was \
there at the start and is gone at the end, each with the second in which that change first shows. In each \
entry's environment_change say what in the setting changed in that second (an object left or uncovered, \
the camera moving, lighting) or leave it empty. Read the burned-in timestamp of each second exactly and \
in full as shown (date, time and weekday), and the camera label. Reply with a single JSON object \
matching the schema.";

/// What happens in one second of an event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventSecond {
    pub second: u32,
    pub caption: String,
    pub actors: Vec<String>,
    pub actions: Vec<String>,
    pub objects: Vec<String>,
    pub change: String,
    pub environment_change: String,
    pub overlay_timestamp: Option<String>,
}

/// A model's account of one event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventDescription {
    pub summary: String,
    pub environment: String,
    pub lighting: Lighting,
    pub camera_name: Option<String>,
    pub seconds: Vec<EventSecond>,
    pub left_behind: Vec<SceneChange>,
    pub removed: Vec<SceneChange>,
    /// The people, vehicles and animals of the event with their details; filled only by
    /// [`crate::describe_event_details`].
    #[serde(default)]
    pub entities: Vec<Entity>,
}

/// An object that appeared in or disappeared from the scene during an event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneChange {
    /// Short name of the object, e.g. "mattress leaning against the cabinet".
    pub item: String,
    /// Second of the video in which the change is first visible.
    pub second: u32,
}

impl EventDescription {
    /// Names of the objects left in the scene by this event.
    #[must_use]
    pub fn left_items(&self) -> Vec<String> {
        self.left_behind.iter().map(|change| change.item.clone()).collect()
    }

    /// Names of the objects that were in the scene before this event and are gone after it.
    #[must_use]
    pub fn removed_items(&self) -> Vec<String> {
        self.removed.iter().map(|change| change.item.clone()).collect()
    }
}

/// Schema of a string that may be null.
pub(crate) fn optional_string() -> Value {
    json!({"anyOf": [{"type": "string"}, {"type": "null"}]})
}

/// Schema of one second's entry. `who` names the field listing who is in view and
/// `who_schema` is that field's schema; the other fields are the same in every mode.
pub(crate) fn second_schema(who: &str, who_schema: Value) -> Value {
    let strings = json!({"type": "array", "items": {"type": "string"}});
    let fields = [
        ("second", json!({"type": "integer"})),
        (
            "caption",
            json!({"type": "string", "description": "One or two factual sentences on what happens this second."}),
        ),
        (who, who_schema),
        ("actions", strings.clone()),
        ("objects", strings),
        (
            "change",
            json!({"type": "string", "description": "What changed since the previous second; empty if nothing."}),
        ),
        (
            "environment_change",
            json!({"type": "string", "description": "How the setting changed this second; or empty."}),
        ),
        ("overlay_timestamp", optional_string()),
    ];
    let required: Vec<&str> = fields.iter().map(|(name, _)| *name).collect();
    let properties: serde_json::Map<String, Value> =
        fields.iter().map(|(name, schema)| ((*name).to_owned(), schema.clone())).collect();
    json!({"type": "object", "additionalProperties": false, "required": required, "properties": properties})
}

/// Schemas of the `left_behind` and `removed` lists, in that order.
pub(crate) fn scene_change_schemas() -> (Value, Value) {
    let changes = |description: &str| {
        json!({
            "type": "array",
            "description": description,
            "items": {
                "type": "object",
                "additionalProperties": false,
                "required": ["item", "second"],
                "properties": {"item": {"type": "string"}, "second": {"type": "integer"}},
            },
        })
    };
    (
        changes(
            "Objects present in the last frame but not in the first, each with the \
             second in which it first appears or is put down.",
        ),
        changes(
            "Objects present in the first frame but gone in the last, each with the \
             second in which it is last seen.",
        ),
    )
}

/// JSON schema the model's reply must follow.
#[must_use]
pub fn event_schema() -> Value {
    let second = second_schema("actors", json!({"type": "array", "items": {"type": "string"}}));
    let (left_behind, removed) = scene_change_schemas();
    // Field order matters: the model writes fields in this order, so the per-second walk-through
    // comes before the lists that depend on having compared the whole event.
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["summary", "environment", "lighting", "camera_name", "seconds", "left_behind", "removed"],
        "properties": {
            "summary": {"type": "string", "description": "Two or three sentences on what happened in the event."},
            "environment": {"type": "string", "description": "Where we are: setting, background, fixed objects."},
            "lighting": {"type": "string", "enum": Lighting::ALL.map(Lighting::as_str)},
            "camera_name": optional_string(),
            "seconds": {"type": "array", "items": second},
            "left_behind": left_behind,
            "removed": removed,
        },
    })
}

/// A saved JPEG as an image part of a chat message.
pub(crate) async fn image_part(path: &std::path::Path) -> Result<Value, LlmError> {
    let bytes = tokio::fs::read(path)
        .await
        .map_err(|source| LlmError::Frame { path: path.display().to_string(), source })?;
    let mut url = String::with_capacity(23 + bytes.len().div_ceil(3) * 4);
    url.push_str("data:image/jpeg;base64,");
    STANDARD.encode_string(&bytes, &mut url);
    Ok(json!({"type": "image_url", "image_url": {"url": url}}))
}

/// The frames of an event as message parts: each frame preceded by a label naming its
/// second, and saying so if the camera moved in it.
pub(crate) async fn frame_parts(
    units: &[SecondUnit],
    event: &Event,
    camera_moved: &[bool],
) -> Result<Vec<Value>, LlmError> {
    let mut content = Vec::with_capacity(event.frames.len() * 2);
    for (unit_index, frame) in event.units.iter().zip(&event.frames) {
        let second = units.get(*unit_index).map_or(0, |unit| unit.second);
        let moved = camera_moved.get(*unit_index).copied().unwrap_or(false);
        let label =
            if moved { format!("Second {second} (the camera moved):") } else { format!("Second {second}:") };
        content.push(json!({"type": "text", "text": label}));
        content.push(image_part(&frame.path).await?);
    }
    Ok(content)
}

async fn event_messages(
    units: &[SecondUnit],
    event: &Event,
    camera_moved: &[bool],
) -> Result<Value, LlmError> {
    let content = frame_parts(units, event, camera_moved).await?;
    Ok(json!([
        {"role": "system", "content": EVENT_PROMPT},
        {"role": "user", "content": content},
    ]))
}

/// Says which seconds of the recording a clip covers and in which of them the camera moved.
fn clip_note(units: &[SecondUnit], event: &Event, camera_moved: &[bool]) -> String {
    let second = |index: Option<&usize>| index.and_then(|i| units.get(*i)).map_or(0, |unit| unit.second);
    let moved: Vec<String> = event
        .units
        .iter()
        .filter(|index| camera_moved.get(**index).copied().unwrap_or(false))
        .filter_map(|index| units.get(*index))
        .map(|unit| unit.second.to_string())
        .collect();
    let mut note = format!(
        "This clip covers seconds {} to {} of the recording.",
        second(event.units.first()),
        second(event.units.last())
    );
    if !moved.is_empty() {
        note.push_str(&format!(" The camera moved in seconds {}.", moved.join(", ")));
    }
    note
}

/// Asks a model that accepts video to describe one event from a clip of it.
///
/// `clip` is an MP4 covering exactly the event's seconds, for example from `vit_video::cut_clip`.
///
/// # Errors
/// Returns an [`LlmError`] if the clip cannot be read or the call fails.
pub async fn describe_event_clip(
    client: &ChatClient,
    units: &[SecondUnit],
    event: &Event,
    camera_moved: &[bool],
    clip: &std::path::Path,
) -> Result<EventDescription, LlmError> {
    let bytes = tokio::fs::read(clip)
        .await
        .map_err(|source| LlmError::Frame { path: clip.display().to_string(), source })?;
    let mut url = String::with_capacity(22 + bytes.len().div_ceil(3) * 4);
    url.push_str("data:video/mp4;base64,");
    STANDARD.encode_string(&bytes, &mut url);
    let messages = json!([
        {"role": "system", "content": CLIP_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": clip_note(units, event, camera_moved)},
            {"type": "video_url", "video_url": {"url": url}},
        ]},
    ]);
    let label = format!("event {} (clip)", event.index);
    client.complete_json(messages, "event_description", event_schema(), &label).await
}

/// Asks the model to describe one event.
///
/// `camera_moved` is parallel to `units`; seconds marked there are labelled
/// as such so the model can report the movement.
///
/// # Errors
/// Returns an [`LlmError`] if a frame cannot be read or the call fails.
pub async fn describe_event(
    client: &ChatClient,
    units: &[SecondUnit],
    event: &Event,
    camera_moved: &[bool],
) -> Result<EventDescription, LlmError> {
    let messages = event_messages(units, event, camera_moved).await?;
    let label = format!("event {}", event.index);
    client.complete_json(messages, "event_description", event_schema(), &label).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_note_names_the_covered_seconds_and_camera_movement() {
        let shot = vit_core::Shot { index: 0, start: 0.0, end: 9.0 };
        let units: Vec<SecondUnit> =
            (0..9).map(|second| SecondUnit { second, shot, frames: Vec::new() }).collect();
        let event = Event { index: 0, shot: 0, units: vec![3, 4, 5], frames: Vec::new() };
        let mut moved = vec![false; 9];
        assert_eq!(clip_note(&units, &event, &moved), "This clip covers seconds 3 to 5 of the recording.");
        moved[4] = true;
        assert!(clip_note(&units, &event, &moved).ends_with("The camera moved in seconds 4."));
        assert!(CLIP_PROMPT.contains("video clip") && !EVENT_PROMPT.contains("video clip"));
    }

    #[test]
    fn schema_requires_every_field_and_forbids_extras() {
        let schema = event_schema();
        assert_eq!(schema["additionalProperties"], json!(false));
        let required: Vec<&str> =
            schema["required"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        let properties = schema["properties"].as_object().expect("invariant: schema has properties");
        assert_eq!(required.len(), properties.len());
        assert_eq!(schema["properties"]["seconds"]["items"]["additionalProperties"], json!(false));
        let order: Vec<&String> = properties.keys().collect();
        let position = |name: &str| order.iter().position(|key| *key == name);
        assert!(position("summary") < position("seconds"));
        assert!(position("seconds") < position("left_behind"));
    }

    #[test]
    fn description_parses_from_a_model_reply() {
        let reply = r#"{"summary":"s","environment":"yard","lighting":"night_ir","camera_name":null,
            "left_behind":[{"item":"bag","second":4}],"removed":[],"seconds":[{"second":4,"caption":"c","actors":[],
            "actions":[],"objects":[],"change":"","environment_change":"","overlay_timestamp":null}]}"#;
        let parsed: EventDescription = crate::extract_json(reply).expect("invariant: valid fixture");
        assert_eq!(parsed.lighting, Lighting::NightIr);
        assert_eq!(parsed.seconds[0].second, 4);
    }
}
