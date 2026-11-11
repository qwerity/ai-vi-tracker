"""Command line entry point."""

import argparse
import json
import os
import sys
from pathlib import Path

from vi_tracker.clef import ClefTagger
from vi_tracker.describe import OPENROUTER_URL, ChatDescriber, DescribeError
from vi_tracker.detect import DetectError, YoloDetector
from vi_tracker.frames import SecondUnit
from vi_tracker.pipeline import (
    describe_by_event,
    describe_units,
    prepare_units,
    tag_units,
    write_timeline,
)
from vi_tracker.sage import SageError, SageTagger, Tagger
from vi_tracker.video import VideoError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vi-tracker", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("prepare", "split into shots and sample frames (no model call)"),
        ("describe", "prepare, then describe every second with a vision model"),
        ("tag", "prepare, then tag every second with a decision model"),
        ("events", "gate with a local detector, then describe each event in one model call"),
    ):
        cmd = sub.add_parser(name, help=text)
        cmd.add_argument("video", type=Path)
        cmd.add_argument("--out", type=Path, default=Path("out"), help="output directory")
        cmd.add_argument("--per-second", type=int, default=3, help="frames sampled per second")
        cmd.add_argument("--cut-threshold", type=float, default=0.3)
        cmd.add_argument("--max-width", type=int, default=768, help="downscale frames to this")
        cmd.add_argument("--limit", type=int, default=None, help="only process the first N units")
        if name == "events":
            cmd.add_argument("--model", default="anthropic/claude-haiku-5.5")
            cmd.add_argument("--detector", default="yolo26s.pt", help="Ultralytics weights")
            cmd.add_argument("--base-url", default=OPENROUTER_URL)
            cmd.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
            cmd.set_defaults(per_second=5, cut_threshold=0.45, max_width=1920)
        if name == "describe":
            cmd.add_argument("--model", required=True, help="model id at the endpoint")
            cmd.add_argument("--base-url", default=OPENROUTER_URL)
            cmd.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
            cmd.add_argument("--no-reasoning", action="store_true", help="skip hidden reasoning")
        if name == "tag":
            cmd.add_argument("--tagger", choices=["sage", "clef-omni", "clef"], default="sage")
    return parser


class MissingKeyError(RuntimeError):
    """Raised when a required API key environment variable is unset."""


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise MissingKeyError(f"environment variable {name} is not set")
    return value


def _tagger(name: str) -> Tagger:
    if name == "sage":
        return SageTagger(_env("SAGE_API_KEY"))
    return ClefTagger(_env("CLOUDFLARE_ACCOUNT_ID"), _env("CLOUDFLARE_AUTH_TOKEN"), name)


def _run_events(args: argparse.Namespace, units: list[SecondUnit], run_dir: Path) -> int:
    describer = ChatDescriber(args.model, _env(args.api_key_env), args.base_url)
    detector = YoloDetector(args.detector, image_size=args.max_width)
    records, described = describe_by_event(units, detector, describer)
    name = args.model.replace("/", "_")
    out_path = run_dir / f"timeline.{name}.jsonl"
    count = write_timeline(iter(records), out_path)
    event_units = sum(len(event.units) for event, _ in described)
    summary = {**describer.usage, "events": len(described), "described_units": event_units}
    out_path.with_suffix(".usage.json").write_text(json.dumps(summary))
    events_path = run_dir / f"events.{name}.json"
    events_path.write_text(
        json.dumps(
            [
                {
                    "event": event.index,
                    "shot": event.shot,
                    "seconds": [unit.second for unit in event.units],
                    **description.model_dump(exclude={"seconds"}),
                }
                for event, description in described
            ],
            indent=1,
        )
    )
    print(f"{len(described)} events cover {event_units} of {len(units)} units; usage: {summary}")
    print(f"wrote {count} records to {out_path} and events to {events_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Arguments without the program name; defaults to sys.argv.

    Returns:
        Process exit code: 0 on success, 1 on a handled failure.
    """
    args = _parser().parse_args(argv)
    run_dir = args.out / args.video.stem
    try:
        units = prepare_units(
            args.video, run_dir / "frames", args.per_second, args.cut_threshold, args.max_width
        )
        units = units[: args.limit] if args.limit else units
        shots = len({unit.shot.index for unit in units})
        print(f"{len(units)} second-units in {shots} shots; frames in {run_dir / 'frames'}")
        if args.command == "prepare":
            return 0
        if args.command == "events":
            return _run_events(args, units, run_dir)
        if args.command == "tag":
            tagger = _tagger(args.tagger)
            out_path = run_dir / f"tags.{args.tagger}.jsonl"
            count = write_timeline(tag_units(units, tagger), out_path)
        else:
            api_key = _env(args.api_key_env)
            describer = ChatDescriber(
                args.model, api_key, args.base_url, reasoning=not args.no_reasoning
            )
            out_path = run_dir / f"timeline.{args.model.replace('/', '_')}.jsonl"
            count = write_timeline(describe_units(units, describer), out_path)
            out_path.with_suffix(".usage.json").write_text(json.dumps(describer.usage))
            print(f"usage: {describer.usage}")
        print(f"wrote {count} records to {out_path}")
    except (VideoError, DescribeError, DetectError, SageError, ValueError, MissingKeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
