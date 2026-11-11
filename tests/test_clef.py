import json
from pathlib import Path

import httpx
import pytest

from vi_tracker.clef import ClefTagger, build_request, parse_response
from vi_tracker.frames import Frame
from vi_tracker.sage import FatalSageError, SageError

RESPONSE = {
    "result": {
        "model": "clef-omni",
        "answers": {
            "person_present": {"type": "noul", "noul": 0.83},
            "dumping_rubbish": {"type": "noul", "noul": 0.5},
            "vehicle_present": {"type": "noul", "noul": 0.02},
        },
        "usage": {"input_tokens": 641, "output_tokens": 0},
    },
    "success": True,
}


def _frames(tmp_path: Path, count: int) -> list[Frame]:
    frames = []
    for i in range(count):
        path = tmp_path / f"f_{i}.jpg"
        path.write_bytes(b"x")
        frames.append(Frame(i / 3, path))
    return frames


def test_build_request_sends_at_most_four_images_and_one_question_per_tag(tmp_path):
    body = build_request("clef-omni", _frames(tmp_path, 9), {"a": "A: something"})
    assert len(body["images"]) == 3
    assert body["questions"]["a"]["type"] == "noul"
    assert len(build_request("clef-omni", _frames(tmp_path, 3), {"a": "A"})["images"]) == 3


def test_build_request_rejects_empty_input(tmp_path):
    with pytest.raises(ValueError):
        build_request("clef-omni", [], {"a": "A"})


def test_parse_response_marks_middling_probabilities_unsure():
    result = parse_response(RESPONSE)
    assert {v.id: v.applies for v in result.verdicts} == {
        "person_present": True,
        "dumping_rubbish": None,
        "vehicle_present": False,
    }
    assert result.input_tokens == 641


def test_parse_response_rejects_unexpected_shape():
    with pytest.raises(SageError):
        parse_response({"success": False, "errors": [{"message": "nope"}]})


def test_tag_calls_account_scoped_url_and_does_not_retry_auth_errors(tmp_path):
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)["model"]))
        return httpx.Response(200 if len(seen) == 1 else 403, json=RESPONSE)

    tagger = ClefTagger("acct", "tok", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert tagger.tag(_frames(tmp_path, 3)).verdicts[0].id == "person_present"
    assert seen[0] == ("/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef-omni", "clef-omni")
    with pytest.raises(FatalSageError):
        tagger.tag(_frames(tmp_path, 3))
    assert len(seen) == 2
