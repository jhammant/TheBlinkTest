"""Compare TheBlinkTest on edited clips. See docs/benchmarks.md for the protocol.

This project-specific score uses only the public MPEblink test split. Ground truth
enters after detection, for associating anonymous tracks and measuring errors.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from blinkcounter.core.models import AnalysisResult, EyeSample, Person
from blinkcounter.core.review import ReviewTrack
from run_multi_dataset_validation import minute_summary, rate_summary, score_minutes

TEST_IDS = tuple(range(1, 136))
ADDED_IDS = tuple(range(136, 213))
PREVIOUS_IDS = frozenset(random.Random(20261221).sample(TEST_IDS, 20))
WINDOWS_MS = (500, 200)
Boxes = dict[str, list[list[float] | None]]


def test_ids_for(split: str) -> list[int]:
    """Keep the original splits fixed and separate repeat videos from new ones."""
    if split == "v2-added":
        return list(ADDED_IDS)
    if split in ("all", "v2-overlap"):
        return list(TEST_IDS)
    if split not in ("previous", "unseen"):
        raise ValueError(f"Unknown split {split!r}")
    return [i for i in TEST_IDS if (i in PREVIOUS_IDS) == (split == "previous")]


def _owner(sample: EyeSample, boxes: Boxes) -> str | None:
    """Resolve overlap by distance to the box center, scaled by each dimension."""
    x1, y1, x2, y2 = sample.box
    x, y = (x1 + x2) / 2, (y1 + y2) / 2
    candidates = []
    for name, frames in boxes.items():
        box = frames[sample.frame]
        if not box:
            continue
        left, top, width, height = box
        if width <= 0 or height <= 0:
            continue
        dx, dy = (x - left) / width - 0.5, (y - top) / height - 0.5
        if abs(dx) <= 0.5 and abs(dy) <= 0.5:
            candidates.append((dx * dx + dy * dy, name))
    return min(candidates)[1] if candidates else None


def _event_scores(calls, references, observed, usable, fps, window_ms):
    # Match in source frames. Each detection can consume at most one label
    # from the same person, including labels exactly on the window boundary.
    max_gap = math.floor(window_ms * fps / 1000 + 1e-9)
    unused = set(range(len(references)))
    for frame, owner in sorted(calls):
        distance, idx = min(
            ((abs(frame - references[i][0]), i) for i in unused if references[i][1] == owner),
            default=(math.inf, None),
        )
        if distance <= max_gap:
            unused.remove(idx)
    tp = len(references) - len(unused)

    def missed_without(samples):
        total = 0
        for i in unused:
            _, owner, first, last = references[i]
            if samples[owner].isdisjoint(range(first, last + 1)):
                total += 1
        return total

    return {
        "tp": tp,
        "fp": len(calls) - tp,
        "fn": len(unused),
        "missed_without_sample": missed_without(observed),
        "missed_without_usable_sample": missed_without(usable),
    }


def score_video(video: AnalysisResult, annotation: dict) -> dict:
    """Score all reported events, then select one eligible rate per reference track."""
    length = annotation["length"]
    if video.frames_processed != length or getattr(video, "frame_step", 1) != 1:
        raise ValueError(
            f"Expected {length} frames at full sampling, got {video.frames_processed}."
        )

    boxes: Boxes = {}
    references = []
    invalid = 0
    for name, data in annotation.items():
        if not name.startswith("person"):
            continue
        if len(data["bbox"]) != length:
            raise ValueError(f"Wrong number of boxes for {name}.")
        boxes[name] = data["bbox"]
        for first, last, *_ in data["blink"]:
            if 0 <= first <= last < length:
                references.append(((first + last + 1) // 2, name, first, last))
            else:
                invalid += 1

    observed = defaultdict(set)
    usable = defaultdict(set)
    chosen: dict[str, Person] = {}
    calls = []
    for person in video.persons:
        hits = Counter()
        owners = {}
        for sample in person.samples:
            owner = _owner(sample, boxes)
            if owner:
                owners[sample.frame] = owner
                observed[owner].add(sample.frame)
                if sample.usable:
                    usable[owner].add(sample.frame)
                    hits[owner] += 1
        for blink in person.blink_events:
            frame = round(blink.timestamp * video.fps)
            calls.append((frame, owners.get(frame, "")))
        if hits:
            name, seen = hits.most_common(1)[0]
            if 2 * seen > sum(s.usable for s in person.samples):
                if name not in chosen or person.measured_seconds > chosen[name].measured_seconds:
                    chosen[name] = person

    rates = []
    minutes = []
    for name, frames in boxes.items():
        person = chosen.get(name)
        visible_frames = [i for i, b in enumerate(frames) if b and b[2] > 0 and b[3] > 0]
        visible = len(visible_frames) / video.fps
        centers = [ref[0] for ref in references if ref[1] == name]
        count = len(centers)
        review = ReviewTrack(video, person) if person else None
        rate = review.rate if review else None
        expected = 60 * count / visible if visible else None
        for row in score_minutes(video, review, centers, visible_frames):
            minutes.append({"track": name, "assigned": person.label if person else None, **row})
        rates.append(
            {
                "track": name,
                "assigned": person.label if person else None,
                "visible_seconds": visible,
                "analyzable_seconds": person.measured_seconds if person else 0,
                "gt_count": count,
                "det_count": person.blink_count if person else None,
                "bpm_reference": expected,
                "bpm_detected": rate,
                "bpm_absolute_error": (
                    abs(rate - expected) if rate is not None and expected is not None else None
                ),
            }
        )
    return {
        "frames": length,
        "fps": video.fps,
        "invalid_intervals": invalid,
        "rates": rates,
        "minutes": minutes,
        "events": {
            ms: _event_scores(calls, references, observed, usable, video.fps, ms)
            for ms in WINDOWS_MS
        },
    }


def evaluate(test_dir: Path, split: str, detailed: bool) -> dict:
    """Fail before inference if the requested split is incomplete."""
    from blinkcounter.core.video_analyzer import VideoAnalyzer

    ids = test_ids_for(split)
    labels = "annotation_WFLW.json" if split.startswith("v2-") else "annotation.json"
    for number in ids:
        for name in ("video.mp4", labels):
            path = test_dir / str(number) / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing MPEblink test file {path}")

    clips = {}
    for i, number in enumerate(ids, 1):
        print(f"[{i}/{len(ids)}] Clip {number}", flush=True)
        folder = test_dir / str(number)
        # Older checkouts have no Detailed option.
        analyzer = VideoAnalyzer(detailed=True) if detailed else VideoAnalyzer()
        result = analyzer.analyze(str(folder / "video.mp4"))
        with (folder / labels).open(encoding="utf-8") as handle:
            clips[number] = score_video(result, json.load(handle))
    rates = [r for clip in clips.values() for r in clip["rates"]]
    events = {}
    for ms in WINDOWS_MS:
        counts = Counter()
        for clip in clips.values():
            counts.update(clip["events"][ms])
        total = 2 * counts["tp"] + counts["fp"] + counts["fn"]
        events[ms] = {**counts, "f1": 2 * counts["tp"] / total if total else 0}
    return {
        "split": split,
        "detailed": detailed,
        "invalid_intervals": sum(row["invalid_intervals"] for row in clips.values()),
        "events": events,
        "tracks": len(rates),
        **rate_summary(rates, "tracks"),
        "minute_summary": minute_summary(list(clips.values())),
        "clips": clips,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, required=True, help="Path to the test directory")
    parser.add_argument(
        "--split",
        choices=["previous", "unseen", "all", "v2-overlap", "v2-added"],
        default="unseen",
        help=(
            "For MPEblink 1.0, choose previous (20), unseen (115, default) or all (135). "
            "For MPEblink 2.0, use v2-overlap for the same 135 or v2-added for 77 new clips."
        ),
    )
    parser.add_argument("--detailed", action="store_true", help="Use local MediaPipe measurements")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    try:
        report = evaluate(args.test_dir, args.split, args.detailed)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    for ms, score in report["events"].items():
        print(f"±{ms} ms  TP={score['tp']} FP={score['fp']} FN={score['fn']} F1={score['f1']:.3f}")
    error = report["bpm_mean_absolute_error"]
    value = f"{error:.2f} blinks/min" if error is not None else "unavailable"
    print(f"Rates on {report['rates_available']}/{report['tracks']} tracks, mean error {value}")
    print(f"Invalid intervals excluded {report['invalid_intervals']}")


if __name__ == "__main__":
    main()
