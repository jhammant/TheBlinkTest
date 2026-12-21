"""Validate blink detector against UBFC-rPPG ground truth annotations.

Uses frame-level blink annotations from UBFC dataset (42 subjects, 258 blinks)
to measure precision, recall, and F1 score.

The default onset matching tolerance is ±0.5 seconds.

Usage:
    python run_ground_truth_validation.py
    python run_ground_truth_validation.py --video-dir /path/to/ubfc/videos
    python run_ground_truth_validation.py --tolerance 0.2
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from run_multi_dataset_validation import analyze_subject, load_ubfc_annotations


def main():
    parser = argparse.ArgumentParser(description="Validate against UBFC ground truth")
    parser.add_argument(
        "--annotation-dir",
        default="/tmp/blinkcounter_test/ubfc_ground_truth",
        help="Directory containing UBFC blink annotation files",
    )
    parser.add_argument(
        "--video-dir",
        default="/tmp/blinkcounter_test/ubfc_videos",
        help="Directory containing UBFC video files",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.5,
        help="Tolerance window in seconds for matching blinks (default: 0.5)",
    )
    args = parser.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("Tolerance must be finite and non-negative.")

    # Load annotations
    annotations = load_ubfc_annotations(args.annotation_dir)
    if not annotations:
        parser.error("No UBFC annotations found. Check --annotation-dir.")
    print(
        f"Loaded annotations for {len(annotations)} subjects ({sum(len(v) for v in annotations.values())} total blinks)"
    )

    # Find available videos
    video_dir = Path(args.video_dir)
    if not video_dir.exists():
        print(f"\nVideo directory not found: {video_dir}")
        print("Download UBFC-rPPG videos from:")
        print("  https://drive.google.com/drive/folders/1o0XU4gTIo46YfwaWjIgbtCncc-oF44Xk")
        print(f"\nPlace videos in: {video_dir}")
        print("\nShowing annotation statistics instead:\n")
        _show_annotation_stats(annotations)
        return

    # Find matching video files
    subjects_with_videos = []
    for subject, frames in annotations.items():
        # Try different naming patterns
        patterns = [
            f"{subject}/vid.avi",
            f"{subject}.avi",
            f"{subject}/video.avi",
            f"{subject}.mp4",
        ]
        video_path = None
        for pattern in patterns:
            candidate = video_dir / pattern
            if candidate.exists():
                video_path = str(candidate)
                break

        if video_path:
            subjects_with_videos.append((subject, video_path, frames))

    if not subjects_with_videos:
        # Try to find any video files and match by name
        for vid_file in video_dir.rglob("*.avi"):
            parent = vid_file.parent.name
            if parent in annotations:
                subjects_with_videos.append((parent, str(vid_file), annotations[parent]))
        for vid_file in video_dir.rglob("*.mp4"):
            parent = vid_file.parent.name
            if parent in annotations:
                subjects_with_videos.append((parent, str(vid_file), annotations[parent]))

    print(f"Found {len(subjects_with_videos)} subjects with matching videos")

    if not subjects_with_videos:
        print("No matching videos found. Showing annotation stats instead.\n")
        _show_annotation_stats(annotations)
        return

    # Run validation
    print(f"\n{'=' * 70}")
    print("  UBFC GROUND TRUTH VALIDATION")
    print(f"  {len(subjects_with_videos)} subjects, tolerance ±{args.tolerance}s")
    print(f"{'=' * 70}\n")

    all_metrics = []
    total_tp = total_fp = total_fn = 0

    for subject, video_path, gt_frames in subjects_with_videos:
        print(f"  {subject}: {len(gt_frames)} GT blinks...", end=" ", flush=True)
        metrics = analyze_subject(video_path, gt_frames, tolerance=args.tolerance)
        metrics["name"] = subject
        all_metrics.append(metrics)
        total_tp += metrics["tp"]
        total_fp += metrics["fp"]
        total_fn += metrics["fn"]

        print(
            f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} "
            f"P={metrics['precision']:.2f} R={metrics['recall']:.2f} F1={metrics['f1']:.2f}"
        )

    # Summary
    if all_metrics:
        overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        overall_f1 = (
            2 * overall_precision * overall_recall / (overall_precision + overall_recall)
            if (overall_precision + overall_recall) > 0
            else 0
        )

        print(f"\n{'=' * 70}")
        print(f"  OVERALL RESULTS ({len(all_metrics)} subjects)")
        print(f"{'=' * 70}")
        print(f"  True Positives:  {total_tp}")
        print(f"  False Positives: {total_fp}")
        print(f"  False Negatives: {total_fn}")
        print(f"  Precision:       {overall_precision:.3f}")
        print(f"  Recall:          {overall_recall:.3f}")
        print(f"  F1 Score:        {overall_f1:.3f}")
        print(f"{'=' * 70}")

        # Save results
        results = {
            "subjects_tested": len(all_metrics),
            "total_tp": total_tp,
            "total_fp": total_fp,
            "total_fn": total_fn,
            "precision": round(overall_precision, 4),
            "recall": round(overall_recall, 4),
            "f1": round(overall_f1, 4),
            "tolerance_seconds": args.tolerance,
            "per_subject": all_metrics,
        }
        results_path = Path(__file__).parent / "ground_truth_results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Results saved to: {results_path}")


def _show_annotation_stats(annotations: dict) -> None:
    """Show statistics from annotations without videos."""
    total_blinks = sum(len(v) for v in annotations.values())
    blink_counts = [len(v) for v in annotations.values()]

    print("Annotation Statistics:")
    print(f"  Subjects: {len(annotations)}")
    print(f"  Total blinks: {total_blinks}")
    print(f"  Mean blinks/subject: {np.mean(blink_counts):.1f}")
    print(f"  Min: {min(blink_counts)}, Max: {max(blink_counts)}")
    print(f"  Median: {np.median(blink_counts):.0f}")
    print()

    # Estimate blink rates (assuming ~60s videos at 30fps)
    print("  Estimated blink rates (assuming 60s videos at 30fps):")
    for subject, frames in sorted(annotations.items(), key=lambda x: len(x[1])):
        if frames:
            duration_s = max(frames) / 30.0  # Approximate from last blink frame
            rate = len(frames) / duration_s * 60 if duration_s > 0 else 0
            print(f"    {subject}: {len(frames)} blinks, ~{rate:.1f}/min")


if __name__ == "__main__":
    main()
