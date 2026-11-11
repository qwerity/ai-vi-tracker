import json
from pathlib import Path

import httpx
import pytest

from vi_tracker import sage as sage_module
from vi_tracker.frames import Frame, SecondUnit
from vi_tracker.pipeline import tag_units
from vi_tracker.sage import (
    DEFAULT_TAGS,
    FatalSageError,
    SageError,
    SageTagger,
    build_request,
    parse_response,
)
from vi_tracker.shots import Shot

RESPONSE = {
    "id": "frame_tags",
    "kind": "tags",
    "result": {
        "tags": [
            {"id": "person_present", "probability": 0.98, "applies": True},
            {"id": "dumping_rubbish", "probability": 0.5, "applies": None},
        ]
    },
    "meta": {"model": "levanto-sage-2", "usage": {"input_tokens": 420, "image_tokens": 313}},
}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(sage_module.time, "sleep", lambda _: None)


def _frame(tmp_path: Path, size: int = 8) -> Frame:
    path = tmp_path / "f.jpg"
    path.write_bytes(b"x" * size)
    return Frame(1.5, path)


def _tagger(handler) -> SageTagger:
    return SageTagger("key", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_build_request_sends_image_and_tags(tmp_path):
    body = build_request(_frame(tmp_path), {"a": "A: something"})
    assert body["content"]["kind"] == "image"
    assert body["content"]["media"].startswith("data:image/jpeg;base64,")
    assert body["question"]["tags"] == [{"id": "a", "name": "A: something"}]


def test_build_request_rejects_oversized_image_and_empty_tags(tmp_path):
    with pytest.raises(ValueError):
        build_request(_frame(tmp_path, sage_module.MAX_IMAGE_BYTES + 1), DEFAULT_TAGS)
    with pytest.raises(ValueError):
        build_request(_frame(tmp_path), {})


def test_parse_response_keeps_unsure_verdicts_as_none():
    result = parse_response(RESPONSE)
    assert [v.applies for v in result.verdicts] == [True, None]
    assert result.input_tokens == 420


def test_parse_response_rejects_unexpected_shape():
    with pytest.raises(SageError):
        parse_response({"result": {}})


def test_tag_posts_to_decide_and_retries_503(tmp_path):
    seen = []
    replies = iter(
        [httpx.Response(503, json={"detail": "loading"}), httpx.Response(200, json=RESPONSE)]
    )

    def handler(request):
        seen.append(
            (request.url.path, request.headers["authorization"], json.loads(request.content))
        )
        return next(replies)

    result = _tagger(handler).tag([_frame(tmp_path)])
    assert len(seen) == 2
    assert seen[0][0] == "/decide" and seen[0][1] == "Bearer key"
    assert result.verdicts[0].id == "person_present"


@pytest.mark.parametrize("status", [400, 401, 402])
def test_tag_does_not_retry_fatal_statuses(tmp_path, status):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status, json={"detail": "nope"})

    with pytest.raises(FatalSageError):
        _tagger(handler).tag([_frame(tmp_path)])
    assert len(calls) == 1


def test_tag_units_uses_middle_frame(tmp_path):
    frames = tuple(Frame(i / 3, tmp_path / f"f_{i}.jpg") for i in range(3))
    for frame in frames:
        frame.path.write_bytes(b"x")
    tagger = _tagger(lambda request: httpx.Response(200, json=RESPONSE))
    records = list(tag_units([SecondUnit(0, Shot(0, 0.0, 5.0), frames)], tagger))
    assert records[0].frame.endswith("f_1.jpg")
    assert records[0].tags == {"person_present": True, "dumping_rubbish": None}
