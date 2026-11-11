"""Data models for the per-second knowledge base records."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SecondDescription(BaseModel):
    """What a vision model reports for one second of one shot."""

    model_config = ConfigDict(extra="forbid")

    caption: str = Field(description="One or two factual sentences on what happens this second.")
    actors: list[str] = Field(description="People, animals and vehicles, by appearance only.")
    actions: list[str] = Field(description="Short verb phrases for what the actors do.")
    objects: list[str] = Field(description="Other relevant objects, e.g. bins, bags, fences.")
    change: str = Field(description="What changed since the previous second; empty if nothing.")
    environment: str = Field(
        description="Where we are: the setting and background, e.g. buildings, fences, "
        "ground, vegetation, fixed objects, weather and camera viewpoint."
    )
    environment_change: str = Field(
        description="How the setting itself differs from the previous second: objects that "
        "appeared, disappeared or moved, camera movement, a cut, lighting or weather. "
        "Empty if the environment is unchanged."
    )
    lighting: Literal["day", "night_ir", "low_light", "unknown"]
    overlay_timestamp: str | None = Field(description="Burned-in date/time text, verbatim.")
    camera_name: str | None = Field(description="Burned-in camera label, verbatim.")


class SecondRecord(BaseModel):
    """One knowledge base row: a described second with its position."""

    second: int
    shot: int
    t_start: float
    t_end: float
    frames: list[str]
    model: str
    description: SecondDescription


class TagRecord(BaseModel):
    """One knowledge base row: decision-model tags for a second of one shot."""

    second: int
    shot: int
    frame: str
    model: str
    input_tokens: int
    tags: dict[str, bool | None]
    probabilities: dict[str, float]
