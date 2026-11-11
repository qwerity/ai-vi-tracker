"""Per-second descriptions from a vision-language model.

Uses the OpenAI-compatible chat completions API, so one client covers
OpenRouter (Claude, Gemini, Qwen, ...) and local servers such as Ollama.
"""

import base64
import json
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx
from pydantic import ValidationError

from vi_tracker.frames import SecondUnit
from vi_tracker.models import SecondDescription

OPENROUTER_URL = "https://openrouter.ai/api/v1"
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}

SYSTEM_PROMPT = (
    "You describe CCTV footage for a searchable timeline. You receive the frames of one "
    "second of video in time order, plus the description of the previous second from the "
    "video when there is one. Report only what is visible. Describe people by "
    "clothing and appearance; never guess identity. Always describe the environment: "
    "where we are, the background and the fixed objects in view. In environment_change, "
    "state what in the setting differs from the previous second (something left behind, "
    "removed or moved, the camera panning, a cut to another view, lighting) or leave it "
    "empty when the setting is the same. Read any burned-in timestamp and camera label "
    "verbatim. Reply with a single JSON object matching the schema."
)


class DescribeError(RuntimeError):
    """Raised when the model call fails or returns an unusable answer."""


class FatalDescribeError(DescribeError):
    """Non-retryable failure: bad key, unknown model or invalid request."""


class Describer(Protocol):
    """Anything that can describe one second of video."""

    model: str

    def describe(
        self, unit: SecondUnit, previous: SecondDescription | None, after_cut: bool = False
    ) -> SecondDescription:
        """Describe `unit`, given the previous second and whether a cut separates them."""
        ...


def build_messages(
    unit: SecondUnit, previous: SecondDescription | None, after_cut: bool = False
) -> list[dict[str, Any]]:
    """Build the chat messages for one second of video.

    Args:
        unit: The second to describe, with its frames on disk.
        previous: Description of the preceding second of the video, or None at the start.
        after_cut: True when a cut separates `previous` from this second, so people and
            actions do not carry over but the setting can still be compared.

    Returns:
        OpenAI-style messages with frames attached as base64 JPEG data URLs.
    """
    if previous is None:
        context = "Previous second: none (start of the video)"
    elif after_cut:
        context = (
            "A cut separates this second from the previous one, so treat the people and "
            "actions as new. In environment_change, say that the view cut and how the "
            f"setting differs from before the cut.\nLast second before the cut: "
            f"{previous.model_dump_json()}"
        )
    else:
        context = f"Previous second: {previous.model_dump_json()}"
    text = (
        f"Second {unit.second} of the video ({len(unit.frames)} frames, in time order).\n{context}"
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for frame in unit.frames:
        encoded = base64.b64encode(frame.path.read_bytes()).decode("ascii")
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
        )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


def parse_description(text: str) -> SecondDescription:
    """Parse a model reply into a SecondDescription.

    Tolerates replies that wrap the JSON object in prose or a code fence.

    Raises:
        DescribeError: If no valid object matching the schema is found.
    """
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise DescribeError(f"no JSON object in model reply: {text[:200]!r}")
    try:
        return SecondDescription.model_validate_json(text[start : end + 1])
    except ValidationError as exc:
        raise DescribeError(f"model reply does not match schema: {exc}") from exc


class ChatDescriber:
    """Describer backed by an OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = OPENROUTER_URL,
        client: httpx.Client | None = None,
        max_attempts: int = 3,
        reasoning: bool = True,
    ) -> None:
        """Create a describer.

        Args:
            model: Model id as the endpoint names it, e.g. "google/gemini-2.5-flash-lite".
            api_key: Bearer token for the endpoint.
            base_url: API root; defaults to OpenRouter.
            client: Optional httpx client (used by tests).
            max_attempts: Tries per second for transient failures and bad replies.
            reasoning: False asks the endpoint to skip hidden reasoning, which makes
                reasoning models several times faster and cheaper. Some models
                reject this.
        """
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.model = model
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client or httpx.Client(timeout=120)
        self._max_attempts = max_attempts
        self._reasoning = reasoning
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}

    def describe(
        self, unit: SecondUnit, previous: SecondDescription | None, after_cut: bool = False
    ) -> SecondDescription:
        """Describe one second, retrying transient errors and malformed replies.

        Raises:
            DescribeError: If every attempt fails.
        """
        return self.complete(
            build_messages(unit, previous, after_cut),
            "second_description",
            SecondDescription.model_json_schema(),
            parse_description,
            f"second {unit.second}",
        )

    def complete[T](
        self,
        messages: list[dict[str, Any]],
        schema_name: str,
        schema: dict[str, Any],
        parse: Callable[[str], T],
        label: str,
    ) -> T:
        """Send messages, ask for JSON matching `schema`, and parse the reply.

        Args:
            messages: OpenAI-style chat messages.
            schema_name: Name sent with the JSON schema.
            schema: JSON schema the reply must follow.
            parse: Turns the reply text into a value; raises DescribeError when unusable.
            label: Short description of the request, used in error messages.

        Returns:
            Whatever `parse` returns for the first usable reply.

        Raises:
            FatalDescribeError: On a failure retrying cannot fix.
            DescribeError: If every attempt fails.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        }
        if not self._reasoning:
            payload["reasoning"] = {"enabled": False}
        error: Exception | None = None
        for attempt in range(self._max_attempts):
            if attempt:
                time.sleep(2**attempt)
            try:
                return parse(self._request(payload))
            except FatalDescribeError:
                raise
            except (DescribeError, httpx.TransportError) as exc:
                error = exc
        raise DescribeError(f"{label}: {error}") from error

    def _record_usage(self, body: Any, elapsed: float) -> None:
        usage = body.get("usage") if isinstance(body, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        self.usage["calls"] += 1
        self.usage["input_tokens"] += int(usage.get("prompt_tokens") or 0)
        self.usage["output_tokens"] += int(usage.get("completion_tokens") or 0)
        self.usage["seconds"] += elapsed

    def _request(self, payload: dict[str, Any]) -> str:
        started = time.monotonic()
        response = self._client.post(self._url, headers=self._headers, json=payload)
        if response.status_code in _RETRY_STATUS:
            raise DescribeError(f"HTTP {response.status_code} from model endpoint")
        if response.status_code >= 400:
            raise FatalDescribeError(f"HTTP {response.status_code}: {response.text[:300]}")
        try:
            body = response.json()
            self._record_usage(body, time.monotonic() - started)
            content = body["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise DescribeError(f"unexpected response shape: {response.text[:300]}") from exc
        if not isinstance(content, str):
            raise DescribeError("model returned no text content")
        return content
