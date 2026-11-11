"""Frame tagging with Cloudflare Clef decision models (Workers AI).

Unlike Sage, Clef accepts several images per request, so all frames of a
second are sent together and motion questions can be answered.
"""

import base64
import time
from collections.abc import Sequence
from typing import Any

import httpx

from vi_tracker.frames import Frame
from vi_tracker.sage import DEFAULT_TAGS, FatalSageError, SageError, TagResult, TagVerdict

CLOUDFLARE_URL = "https://api.cloudflare.com/client/v4"
MAX_IMAGES = 4
UNSURE_BAND = (0.4, 0.6)
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def build_request(model: str, frames: Sequence[Frame], tags: dict[str, str]) -> dict[str, Any]:
    """Build a Clef request asking a yes/no question per tag about the frames.

    Args:
        model: Clef model name, e.g. "clef-omni".
        frames: Frames of one second, in time order; at most MAX_IMAGES are sent,
            evenly spread.
        tags: Tag id mapped to its definition.

    Raises:
        ValueError: If there are no frames or no tags.
    """
    if not frames or not tags:
        raise ValueError("need at least one frame and one tag")
    step = max(1, -(-len(frames) // MAX_IMAGES))
    chosen = list(frames)[::step][:MAX_IMAGES]
    images = [
        "data:image/jpeg;base64," + base64.b64encode(frame.path.read_bytes()).decode("ascii")
        for frame in chosen
    ]
    return {
        "model": model,
        "state": f"{len(images)} consecutive frames from one second of CCTV footage.",
        "images": images,
        "questions": {
            tag_id: {"type": "noul", "instructions": f"Does this apply? {name}"}
            for tag_id, name in tags.items()
        },
    }


def parse_response(body: Any) -> TagResult:
    """Turn a Clef response into tag verdicts.

    A probability inside UNSURE_BAND is reported as unsure (`applies=None`).

    Raises:
        SageError: If the response does not have the expected shape.
    """
    try:
        result = body["result"]
        verdicts = []
        for tag_id, answer in result["answers"].items():
            probability = float(answer["noul"])
            unsure = UNSURE_BAND[0] <= probability <= UNSURE_BAND[1]
            verdicts.append(
                TagVerdict(
                    id=tag_id,
                    probability=probability,
                    applies=None if unsure else probability > 0.5,
                )
            )
        return TagResult(tuple(verdicts), int(result.get("usage", {}).get("input_tokens", 0)))
    except (KeyError, TypeError, ValueError) as exc:
        raise SageError(f"unexpected Clef response: {str(body)[:300]}") from exc


class ClefTagger:
    """Client for Clef yes/no decisions on the frames of one second."""

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model: str = "clef-omni",
        client: httpx.Client | None = None,
        max_attempts: int = 3,
    ) -> None:
        """Create a tagger.

        Args:
            account_id: Cloudflare account id.
            api_token: Cloudflare API token with Workers AI access.
            model: Clef model name.
            client: Optional httpx client (used by tests).
            max_attempts: Tries per second for transient failures.
        """
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.model = model
        self._url = f"{CLOUDFLARE_URL}/accounts/{account_id}/ai/run/@cf/cloudflare/{model}"
        self._headers = {"Authorization": f"Bearer {api_token}"}
        self._client = client or httpx.Client(timeout=60)
        self._max_attempts = max_attempts

    def tag(self, frames: Sequence[Frame], tags: dict[str, str] = DEFAULT_TAGS) -> TagResult:
        """Decide which tags apply to the frames of one second.

        Raises:
            FatalSageError: On a 4xx reply that retrying cannot fix.
            SageError: If every attempt fails.
        """
        payload = build_request(self.model, frames, tags)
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
        raise SageError(f"frames at {frames[0].time:.2f}s: {error}") from error

    def _request(self, payload: dict[str, Any]) -> Any:
        response = self._client.post(self._url, headers=self._headers, json=payload)
        if response.status_code in _RETRY_STATUS:
            raise SageError(f"HTTP {response.status_code} from Clef")
        if response.status_code >= 400:
            raise FatalSageError(f"HTTP {response.status_code}: {response.text[:300]}")
        try:
            return response.json()
        except ValueError as exc:
            raise SageError("Clef returned a non-JSON body") from exc
