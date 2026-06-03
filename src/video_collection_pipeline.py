#!/usr/bin/env python3
"""
Run all video collection steps and write raw CSV files for the project.
"""

from __future__ import annotations

import argparse

from src.video_emotion_tracking import collect_facial_expressions_from_videos
from src.video_eye_tracking import collect_eye_tracking_from_videos


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect eye-tracking and emotion features from OBS videos.")
    parser.add_argument("--sessions", default="configs/video_sessions.csv")
    parser.add_argument("--aoi", default="configs/aoi_annotations.csv")
    parser.add_argument("--skip-eye", action="store_true")
    parser.add_argument("--skip-emotions", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.skip_eye:
        eye_features = collect_eye_tracking_from_videos(
            sessions_path=args.sessions,
            aoi_path=args.aoi,
        )
        print(f"Eye-tracking raw file updated: {len(eye_features)} event rows")

    if not args.skip_emotions:
        emotion_features = collect_facial_expressions_from_videos(
            sessions_path=args.sessions,
            aoi_path=args.aoi,
        )
        print(f"Facial-expression raw file updated: {len(emotion_features)} event rows")


if __name__ == "__main__":
    main()
