"""Frame tagging with Levanto Sage2, a decision model.

Sage answers "does this tag apply?" for an image with a calibrated
probability. It is used as a cheap per-second tagger and as a gate that
decides which seconds are worth sending to a describer.
"""

import base64
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from pydantic import BaseModel

from vi_tracker.frames import Frame

SAGE_URL = "https://sage.levanto.ai"
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_TAGS = 120
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}

DEFAULT_TAGS: dict[str, str] = {
    "person_present": "Person present: at least one human is visible in the scene.",
    "vehicle_present": "Vehicle present: a car, van, truck or motorbike is visible.",
    "carrying_object": "Carrying: a person is holding or carrying a bag, box or other item.",
    "dumping_rubbish": "Dumping: a person is putting down or leaving rubbish, bags or "
    "items on the ground. Using a bin correctly does not count.",
    "rubbish_on_ground": "Rubbish on ground: loose bags, boxes or waste lie outside a bin.",
    "night_infrared": "Night infrared: the image is black-and-white night-vision footage.",
}


class SageError(RuntimeError):
    """Raised when a Sage call fails or returns an unusable answer."""


class FatalSageError(SageError):
    """Non-retryable failure: bad key, exhausted quota or invalid request."""


class TagVerdict(BaseModel):
    """Sage's verdict for one tag; `applies` is None when Sage is unsure."""

    id: str
    probability: float
    applies: bool | None


@dataclass(frozen=True)
class TagResult:
    """Verdicts for one frame, with the input tokens billed for the call."""

    verdicts: tuple[TagVerdict, ...]
    input_tokens: int


class Tagger(Protocol):
    """Anything that can decide which tags apply to one second of video."""

    model: str

    def tag(self, frames: Sequence[Frame], tags: dict[str, str] = ...) -> TagResult:
        """Return a verdict per tag for the frames of one second."""
        ...


def build_request(frame: Frame, tags: dict[str, str]) -> dict[str, Any]:
    """Build the `/decide` body asking which tags apply to a frame.

    Args:
        frame: JPEG frame on disk.
        tags: Tag id mapped to its name plus a one-line definition.

    Returns:
        JSON-serialisable request body.

    Raises:
        ValueError: If tags are empty or too many, or the image is too large.
    """
    if not 1 <= len(tags) <= MAX_TAGS:
        raise ValueError(f"need between 1 and {MAX_TAGS} tags")
    data = frame.path.read_bytes()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"{frame.path} exceeds Sage's 4 MiB image limit")
    media = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
    return {
        "content": {"kind": "image", "media": media},
        "question": {
            "id": "frame_tags",
            "kind": "tags",
            "instructions": "Which of these apply to this CCTV frame?",
            "tags": [{"id": tag_id, "name": name} for tag_id, name in tags.items()],
        },
    }


def parse_response(body: Any) -> TagResult:
    """Extract tag verdicts and token usage from a `/decide` response.

    Raises:
        SageError: If the response does not have the documented shape.
    """
    try:
        verdicts = tuple(TagVerdict.model_validate(item) for item in body["result"]["tags"])
        usage = body.get("meta", {}).get("usage", {})
        return TagResult(verdicts, int(usage.get("input_tokens", 0)))
    except (KeyError, TypeError, ValueError) as exc:
        raise SageError(f"unexpected Sage response: {str(body)[:300]}") from exc


class SageTagger:
    """Client for Sage image tag decisions."""

    model = "levanto-sage-2"

    def __init__(
        self,
        api_key: str,
        base_url: str = SAGE_URL,
        client: httpx.Client | None = None,
        max_attempts: int = 3,
    ) -> None:
        """Create a tagger.

        Args:
            api_key: Levanto API key.
            base_url: Sage API root.
            client: Optional httpx client (used by tests).
            max_attempts: Tries per frame for transient failures.
        """
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._url = f"{base_url.rstrip('/')}/decide"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client or httpx.Client(timeout=60)
        self._max_attempts = max_attempts

    def tag(self, frames: Sequence[Frame], tags: dict[str, str] = DEFAULT_TAGS) -> TagResult:
        """Decide which tags apply to one second, judged on its middle frame.

        Args:
            frames: Frames of the second, in time order; Sage takes one image.
            tags: Tag id mapped to its definition; defaults to the CCTV set.

        Returns:
            One verdict per tag, plus billed input tokens.

        Raises:
            FatalSageError: On 400/401/402, which retrying cannot fix.
            SageError: If every attempt fails.
        """
        if not frames:
            raise ValueError("need at least one frame")
        frame = frames[len(frames) // 2]
        payload = build_request(frame, tags)
        error: Exception | None = None
        for attempt in range(self._max_attempts):
            if attempt:
                time.sleep(2**attempt)
            try:
                return parse_response(self._request(payload))
            except FatalSageError:
                raise
            except (SageError, httpx.TransportError) as exc:
                error = exc
        raise SageError(f"frame at {frame.time:.2f}s: {error}") from error

    def _request(self, payload: dict[str, Any]) -> Any:
        response = self._client.post(self._url, headers=self._headers, json=payload)
        if response.status_code in _RETRY_STATUS:
            raise SageError(f"HTTP {response.status_code} from Sage")
        if response.status_code >= 400:
            raise FatalSageError(f"HTTP {response.status_code}: {response.text[:300]}")
        try:
            return response.json()
        except ValueError as exc:
            raise SageError("Sage returned a non-JSON body") from exc
