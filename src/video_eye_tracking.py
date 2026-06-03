#!/usr/bin/env python3
"""
Video-to-CSV eye-tracking pipeline.

The script models the intended data collection stage:
OBS webcam video -> GazeTracking pupil localization -> gaze point -> noise
filtering -> I-DT / I-VT event detection -> AOI-based feature aggregation.

If the configured videos or optional libraries are missing, the script falls
back to deterministic synthetic samples based on AOI annotations. This keeps
the repository runnable for demonstration while preserving the real pipeline
shape.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:  # pragma: no cover - optional runtime dependency
    cv2 = None

try:
    from gaze_tracking import GazeTracking
except ImportError:  # pragma: no cover - optional runtime dependency
    GazeTracking = None


EYE_FEATURE_COLUMNS = [
    "participant_id",
    "event_type",
    "game_title",
    "fixation_duration",
    "fixation_count",
    "first_gaze_latency",
    "saccade_frequency",
    "pupil_diameter",
]

SAMPLE_COLUMNS = [
    "participant_id",
    "game_title",
    "timestamp",
    "frame_idx",
    "event_type",
    "aoi_name",
    "in_threat_aoi",
    "gaze_x",
    "gaze_y",
    "gaze_x_filtered",
    "gaze_y_filtered",
    "velocity_x",
    "velocity_y",
    "velocity_magnitude",
    "pupil_diameter",
    "source",
]

EVENT_COLUMNS = [
    "participant_id",
    "game_title",
    "algorithm",
    "event_name",
    "onset_ms",
    "offset_ms",
    "duration_ms",
]

EVENT_PUPIL_BASELINE = {
    "scare_event": 6.35,
    "atmospheric_tension": 5.85,
    "threat_pursuit": 6.45,
    "visual_aversion": 6.15,
    "resource_vulnerability": 5.95,
    "baseline": 5.65,
}


@dataclass(frozen=True)
class EyePipelineConfig:
    sample_rate_hz: float = 15.0
    default_screen_width: int = 1920
    default_screen_height: int = 1080
    smoothing_window: int = 5
    idt_min_duration_ms: int = 100
    idt_dispersion_threshold_px: float = 85.0
    ivt_velocity_threshold_px_s: float = 900.0


def load_video_sessions(path: str | Path) -> pd.DataFrame:
    sessions = pd.read_csv(path)
    required = {
        "participant_id",
        "game_title",
        "webcam_video_path",
        "screen_video_path",
    }
    missing = required.difference(sessions.columns)
    if missing:
        raise ValueError(f"Video manifest is missing columns: {sorted(missing)}")
    return sessions


def load_aoi_annotations(path: str | Path) -> pd.DataFrame:
    annotations = pd.read_csv(path)
    required = {
        "participant_id",
        "game_title",
        "event_type",
        "start_time",
        "end_time",
        "aoi_name",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
    }
    missing = required.difference(annotations.columns)
    if missing:
        raise ValueError(f"AOI annotations are missing columns: {sorted(missing)}")
    return annotations


def collect_eye_tracking_from_videos(
    sessions_path: str | Path = "configs/video_sessions.csv",
    aoi_path: str | Path = "configs/aoi_annotations.csv",
    raw_output_path: str | Path = "data/raw/eye_tracking_data.csv",
    sample_output_path: str | Path = "data/interim/eye_tracking_samples.csv",
    event_output_path: str | Path = "data/interim/eye_movement_events.csv",
    config: EyePipelineConfig | None = None,
) -> pd.DataFrame:
    config = config or EyePipelineConfig()
    sessions = load_video_sessions(sessions_path)
    annotations = load_aoi_annotations(aoi_path)

    all_samples: list[pd.DataFrame] = []
    all_events: list[pd.DataFrame] = []
    all_features: list[pd.DataFrame] = []

    for _, session in sessions.iterrows():
        session_annotations = _select_session_annotations(annotations, session)
        if session_annotations.empty:
            continue

        samples = extract_session_gaze_samples(session, session_annotations, config)
        samples = filter_gaze_noise(samples, config)
        events = classify_eye_movements(samples, session, config)
        features = aggregate_eye_features(samples, events, session, session_annotations, config)

        all_samples.append(samples)
        all_events.append(events)
        all_features.append(features)

    samples_df = _concat_or_empty(all_samples, SAMPLE_COLUMNS)
    events_df = _concat_or_empty(all_events, EVENT_COLUMNS)
    features_df = _concat_or_empty(all_features, EYE_FEATURE_COLUMNS)

    Path(sample_output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(event_output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(raw_output_path).parent.mkdir(parents=True, exist_ok=True)

    samples_df.to_csv(sample_output_path, index=False)
    events_df.to_csv(event_output_path, index=False)
    features_df.to_csv(raw_output_path, index=False)

    return features_df


def extract_session_gaze_samples(
    session: pd.Series,
    annotations: pd.DataFrame,
    config: EyePipelineConfig,
) -> pd.DataFrame:
    video_path = Path(str(session["webcam_video_path"]))
    if cv2 is None or GazeTracking is None or not video_path.exists():
        return generate_synthetic_gaze_samples(session, annotations, config)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return generate_synthetic_gaze_samples(session, annotations, config)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(1, int(round(fps / config.sample_rate_hz)))
    gaze = GazeTracking()
    rows: list[dict] = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % frame_step != 0:
            frame_idx += 1
            continue

        timestamp = frame_idx / fps
        gaze.refresh(frame)
        gaze_x, gaze_y = _gaze_point_from_tracker(gaze, annotations, config)
        pupil_diameter = _estimate_pupil_diameter(gaze)
        event_type, aoi_name, in_threat_aoi = _lookup_aoi_state(
            annotations,
            timestamp,
            gaze_x,
            gaze_y,
        )

        rows.append(
            {
                "participant_id": int(session["participant_id"]),
                "game_title": session["game_title"],
                "timestamp": timestamp,
                "frame_idx": frame_idx,
                "event_type": event_type,
                "aoi_name": aoi_name,
                "in_threat_aoi": in_threat_aoi,
                "gaze_x": gaze_x,
                "gaze_y": gaze_y,
                "gaze_x_filtered": np.nan,
                "gaze_y_filtered": np.nan,
                "velocity_x": np.nan,
                "velocity_y": np.nan,
                "velocity_magnitude": np.nan,
                "pupil_diameter": pupil_diameter,
                "source": "gaze_tracking_video",
            }
        )
        frame_idx += 1

    cap.release()
    if not rows:
        return generate_synthetic_gaze_samples(session, annotations, config)
    return pd.DataFrame(rows, columns=SAMPLE_COLUMNS)


def filter_gaze_noise(samples: pd.DataFrame, config: EyePipelineConfig) -> pd.DataFrame:
    if samples.empty:
        return pd.DataFrame(columns=SAMPLE_COLUMNS)

    samples = samples.sort_values("timestamp").reset_index(drop=True).copy()
    window = max(3, int(config.smoothing_window))

    for raw_col, filtered_col in [
        ("gaze_x", "gaze_x_filtered"),
        ("gaze_y", "gaze_y_filtered"),
    ]:
        filtered = (
            samples[raw_col]
            .rolling(window=window, min_periods=1, center=True)
            .median()
            .interpolate(limit_direction="both")
        )
        samples[filtered_col] = filtered

    dt = samples["timestamp"].diff().replace(0, np.nan)
    samples["velocity_x"] = samples["gaze_x_filtered"].diff() / dt
    samples["velocity_y"] = samples["gaze_y_filtered"].diff() / dt
    samples["velocity_magnitude"] = np.hypot(samples["velocity_x"], samples["velocity_y"])
    samples[["velocity_x", "velocity_y", "velocity_magnitude"]] = samples[
        ["velocity_x", "velocity_y", "velocity_magnitude"]
    ].fillna(0.0)

    return samples[SAMPLE_COLUMNS]


def classify_eye_movements(
    samples: pd.DataFrame,
    session: pd.Series,
    config: EyePipelineConfig,
) -> pd.DataFrame:
    pymovements_events = _classify_with_pymovements(samples, config)
    if not pymovements_events.empty:
        events = pymovements_events
    else:
        events = pd.concat(
            [
                _classify_idt_locally(samples, config),
                _classify_ivt_locally(samples, config),
            ],
            ignore_index=True,
        )

    if events.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    events.insert(0, "game_title", session["game_title"])
    events.insert(0, "participant_id", int(session["participant_id"]))
    return events[EVENT_COLUMNS]


def aggregate_eye_features(
    samples: pd.DataFrame,
    events: pd.DataFrame,
    session: pd.Series,
    annotations: pd.DataFrame,
    config: EyePipelineConfig,
) -> pd.DataFrame:
    rows: list[dict] = []

    for _, aoi in annotations.iterrows():
        start_time = float(aoi["start_time"])
        end_time = float(aoi["end_time"])
        duration_seconds = max(end_time - start_time, 1e-6)
        segment = samples[
            (samples["timestamp"] >= start_time) & (samples["timestamp"] <= end_time)
        ]

        fixation_events = _preferred_fixation_events(events, start_time, end_time)
        fixation_duration = fixation_events["duration_ms"].sum() / 1000.0
        fixation_count = int(len(fixation_events))

        if segment.empty:
            first_latency = duration_seconds
            saccade_frequency = 0.0
            pupil_diameter = EVENT_PUPIL_BASELINE.get(aoi["event_type"], 5.8)
        else:
            hit_times = segment.loc[segment["in_threat_aoi"], "timestamp"]
            first_latency = (
                float(hit_times.iloc[0] - start_time)
                if not hit_times.empty
                else duration_seconds
            )
            saccade_count = int(
                (segment["velocity_magnitude"] > config.ivt_velocity_threshold_px_s).sum()
            )
            saccade_frequency = saccade_count / duration_seconds
            pupil_diameter = float(segment["pupil_diameter"].mean())

        rows.append(
            {
                "participant_id": int(session["participant_id"]),
                "event_type": aoi["event_type"],
                "game_title": session["game_title"],
                "fixation_duration": fixation_duration,
                "fixation_count": fixation_count,
                "first_gaze_latency": max(first_latency, 0.0),
                "saccade_frequency": saccade_frequency,
                "pupil_diameter": pupil_diameter,
            }
        )

    if not rows:
        return pd.DataFrame(columns=EYE_FEATURE_COLUMNS)

    features = pd.DataFrame(rows)
    features = (
        features.groupby(["participant_id", "event_type", "game_title"], as_index=False)
        .agg(
            fixation_duration=("fixation_duration", "mean"),
            fixation_count=("fixation_count", "sum"),
            first_gaze_latency=("first_gaze_latency", "mean"),
            saccade_frequency=("saccade_frequency", "mean"),
            pupil_diameter=("pupil_diameter", "mean"),
        )
        .round(3)
    )
    return features[EYE_FEATURE_COLUMNS]


def generate_synthetic_gaze_samples(
    session: pd.Series,
    annotations: pd.DataFrame,
    config: EyePipelineConfig,
) -> pd.DataFrame:
    rng = np.random.default_rng(_stable_seed(session))
    rows: list[dict] = []

    for _, aoi in annotations.iterrows():
        start_time = float(aoi["start_time"])
        end_time = float(aoi["end_time"])
        timestamps = np.arange(start_time, end_time, 1.0 / config.sample_rate_hz)
        if timestamps.size == 0:
            timestamps = np.array([start_time])

        center_x = (float(aoi["x_min"]) + float(aoi["x_max"])) / 2.0
        center_y = (float(aoi["y_min"]) + float(aoi["y_max"])) / 2.0
        screen_width = float(aoi.get("screen_width", config.default_screen_width))
        screen_height = float(aoi.get("screen_height", config.default_screen_height))
        latency = _synthetic_latency(aoi["event_type"], rng)
        pupil_base = EVENT_PUPIL_BASELINE.get(aoi["event_type"], 5.8)

        for timestamp in timestamps:
            sees_threat = timestamp >= start_time + latency
            if sees_threat:
                gaze_x = rng.normal(center_x, 65.0)
                gaze_y = rng.normal(center_y, 55.0)
            else:
                gaze_x = rng.normal(screen_width / 2.0, 230.0)
                gaze_y = rng.normal(screen_height / 2.0, 170.0)

            gaze_x = float(np.clip(gaze_x, 0, screen_width - 1))
            gaze_y = float(np.clip(gaze_y, 0, screen_height - 1))
            _, _, in_threat_aoi = _lookup_aoi_state(annotations, timestamp, gaze_x, gaze_y)

            rows.append(
                {
                    "participant_id": int(session["participant_id"]),
                    "game_title": session["game_title"],
                    "timestamp": float(timestamp),
                    "frame_idx": int(round(timestamp * 30.0)),
                    "event_type": aoi["event_type"],
                    "aoi_name": aoi["aoi_name"],
                    "in_threat_aoi": in_threat_aoi,
                    "gaze_x": gaze_x,
                    "gaze_y": gaze_y,
                    "gaze_x_filtered": np.nan,
                    "gaze_y_filtered": np.nan,
                    "velocity_x": np.nan,
                    "velocity_y": np.nan,
                    "velocity_magnitude": np.nan,
                    "pupil_diameter": float(rng.normal(pupil_base, 0.14)),
                    "source": "synthetic_missing_video",
                }
            )

    return pd.DataFrame(rows, columns=SAMPLE_COLUMNS)


def _classify_with_pymovements(samples: pd.DataFrame, config: EyePipelineConfig) -> pd.DataFrame:
    valid = samples.dropna(subset=["gaze_x_filtered", "gaze_y_filtered"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS[2:])

    try:
        from pymovements.events.detection import idt, ivt
    except Exception:
        return pd.DataFrame(columns=EVENT_COLUMNS[2:])

    try:
        timesteps = (valid["timestamp"].to_numpy(dtype=float) * 1000.0).astype(int)
        positions = valid[["gaze_x_filtered", "gaze_y_filtered"]].to_numpy(dtype=float)
        velocities = valid[["velocity_x", "velocity_y"]].to_numpy(dtype=float)

        idt_events = idt(
            positions,
            timesteps=timesteps,
            minimum_duration=config.idt_min_duration_ms,
            dispersion_threshold=config.idt_dispersion_threshold_px,
            name="fixation.idt",
        )
        ivt_events = ivt(
            velocities,
            timesteps=timesteps,
            minimum_duration=config.idt_min_duration_ms,
            velocity_threshold=config.ivt_velocity_threshold_px_s,
            name="fixation.ivt",
        )
    except Exception:
        return pd.DataFrame(columns=EVENT_COLUMNS[2:])

    frames = [
        _events_object_to_frame(idt_events, "pymovements.idt"),
        _events_object_to_frame(ivt_events, "pymovements.ivt"),
    ]
    return _concat_or_empty(frames, EVENT_COLUMNS[2:])


def _events_object_to_frame(events: object, algorithm: str) -> pd.DataFrame:
    frame = getattr(events, "frame", events)
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    elif not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)

    if frame.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS[2:])

    column_map = {
        "name": "event_name",
        "onset": "onset_ms",
        "offset": "offset_ms",
        "duration": "duration_ms",
    }
    frame = frame.rename(columns=column_map)
    for column in ["event_name", "onset_ms", "offset_ms", "duration_ms"]:
        if column not in frame.columns:
            frame[column] = np.nan
    frame["algorithm"] = algorithm
    return frame[["algorithm", "event_name", "onset_ms", "offset_ms", "duration_ms"]]


def _classify_idt_locally(samples: pd.DataFrame, config: EyePipelineConfig) -> pd.DataFrame:
    valid = samples.dropna(subset=["gaze_x_filtered", "gaze_y_filtered"]).reset_index(drop=True)
    if len(valid) < 2:
        return pd.DataFrame(columns=EVENT_COLUMNS[2:])

    times_ms = (valid["timestamp"].to_numpy(dtype=float) * 1000.0).astype(int)
    points = valid[["gaze_x_filtered", "gaze_y_filtered"]].to_numpy(dtype=float)
    rows: list[dict] = []
    i = 0

    while i < len(valid) - 1:
        j = i + 1
        while j < len(valid) and times_ms[j] - times_ms[i] < config.idt_min_duration_ms:
            j += 1
        if j >= len(valid):
            break

        if _dispersion(points[i : j + 1]) > config.idt_dispersion_threshold_px:
            i += 1
            continue

        k = j + 1
        while k < len(valid) and _dispersion(points[i : k + 1]) <= config.idt_dispersion_threshold_px:
            k += 1

        offset_idx = max(j, k - 1)
        duration = int(times_ms[offset_idx] - times_ms[i])
        rows.append(
            {
                "algorithm": "local.idt",
                "event_name": "fixation.idt",
                "onset_ms": int(times_ms[i]),
                "offset_ms": int(times_ms[offset_idx]),
                "duration_ms": duration,
            }
        )
        i = offset_idx + 1

    return pd.DataFrame(rows, columns=EVENT_COLUMNS[2:])


def _classify_ivt_locally(samples: pd.DataFrame, config: EyePipelineConfig) -> pd.DataFrame:
    valid = samples.dropna(subset=["timestamp", "velocity_magnitude"]).reset_index(drop=True)
    if len(valid) < 2:
        return pd.DataFrame(columns=EVENT_COLUMNS[2:])

    times_ms = (valid["timestamp"].to_numpy(dtype=float) * 1000.0).astype(int)
    is_fixation = valid["velocity_magnitude"].to_numpy(dtype=float) <= config.ivt_velocity_threshold_px_s
    rows: list[dict] = []
    start_idx: int | None = None

    for idx, flag in enumerate(is_fixation):
        if flag and start_idx is None:
            start_idx = idx
        if (not flag or idx == len(is_fixation) - 1) and start_idx is not None:
            end_idx = idx if flag and idx == len(is_fixation) - 1 else idx - 1
            duration = int(times_ms[end_idx] - times_ms[start_idx])
            if duration >= config.idt_min_duration_ms:
                rows.append(
                    {
                        "algorithm": "local.ivt",
                        "event_name": "fixation.ivt",
                        "onset_ms": int(times_ms[start_idx]),
                        "offset_ms": int(times_ms[end_idx]),
                        "duration_ms": duration,
                    }
                )
            start_idx = None

    return pd.DataFrame(rows, columns=EVENT_COLUMNS[2:])


def _preferred_fixation_events(events: pd.DataFrame, start_time: float, end_time: float) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    start_ms = start_time * 1000.0
    end_ms = end_time * 1000.0
    overlap = events[
        (events["offset_ms"] >= start_ms)
        & (events["onset_ms"] <= end_ms)
        & events["event_name"].astype(str).str.contains("fixation", na=False)
    ].copy()
    if overlap.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    idt = overlap[overlap["algorithm"].astype(str).str.contains("idt")]
    preferred = idt if not idt.empty else overlap
    preferred["duration_ms"] = (
        np.minimum(preferred["offset_ms"], end_ms) - np.maximum(preferred["onset_ms"], start_ms)
    ).clip(lower=0)
    return preferred


def _gaze_point_from_tracker(
    gaze: object,
    annotations: pd.DataFrame,
    config: EyePipelineConfig,
) -> tuple[float, float]:
    try:
        horizontal_ratio = gaze.horizontal_ratio()
        vertical_ratio = gaze.vertical_ratio()
    except Exception:
        return np.nan, np.nan

    if horizontal_ratio is None or vertical_ratio is None:
        return np.nan, np.nan

    screen_width = float(annotations.get("screen_width", pd.Series([config.default_screen_width])).iloc[0])
    screen_height = float(annotations.get("screen_height", pd.Series([config.default_screen_height])).iloc[0])

    gaze_x = (1.0 - float(horizontal_ratio)) * screen_width
    gaze_y = float(vertical_ratio) * screen_height
    return (
        float(np.clip(gaze_x, 0, screen_width - 1)),
        float(np.clip(gaze_y, 0, screen_height - 1)),
    )


def _estimate_pupil_diameter(gaze: object) -> float:
    try:
        left = gaze.pupil_left_coords()
        right = gaze.pupil_right_coords()
    except Exception:
        return np.nan

    if left is None or right is None:
        return np.nan

    try:
        pupil_distance_px = abs(float(right[0]) - float(left[0]))
    except (TypeError, ValueError, IndexError):
        return np.nan

    return float(np.clip(pupil_distance_px / 28.0, 3.5, 8.0))


def _lookup_aoi_state(
    annotations: pd.DataFrame,
    timestamp: float,
    gaze_x: float,
    gaze_y: float,
) -> tuple[str, str, bool]:
    active = annotations[
        (annotations["start_time"] <= timestamp) & (annotations["end_time"] >= timestamp)
    ]
    if active.empty:
        return "baseline", "none", False

    row = active.iloc[0]
    in_aoi = (
        pd.notna(gaze_x)
        and pd.notna(gaze_y)
        and float(row["x_min"]) <= gaze_x <= float(row["x_max"])
        and float(row["y_min"]) <= gaze_y <= float(row["y_max"])
    )
    return str(row["event_type"]), str(row["aoi_name"]), bool(in_aoi)


def _select_session_annotations(annotations: pd.DataFrame, session: pd.Series) -> pd.DataFrame:
    return annotations[
        (annotations["participant_id"] == int(session["participant_id"]))
        & (annotations["game_title"] == session["game_title"])
    ].copy()


def _dispersion(points: np.ndarray) -> float:
    if len(points) == 0:
        return np.inf
    x_range = np.nanmax(points[:, 0]) - np.nanmin(points[:, 0])
    y_range = np.nanmax(points[:, 1]) - np.nanmin(points[:, 1])
    return float(x_range + y_range)


def _synthetic_latency(event_type: str, rng: np.random.Generator) -> float:
    means = {
        "scare_event": 0.42,
        "atmospheric_tension": 1.15,
        "threat_pursuit": 0.55,
        "visual_aversion": 0.82,
        "resource_vulnerability": 1.05,
    }
    return float(max(0.12, rng.normal(means.get(event_type, 0.8), 0.12)))


def _stable_seed(session: pd.Series) -> int:
    payload = f"{session['participant_id']}::{session['game_title']}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def _concat_or_empty(frames: Iterable[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)[columns]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract gaze features from OBS webcam videos.")
    parser.add_argument("--sessions", default="configs/video_sessions.csv")
    parser.add_argument("--aoi", default="configs/aoi_annotations.csv")
    parser.add_argument("--raw-output", default="data/raw/eye_tracking_data.csv")
    parser.add_argument("--samples-output", default="data/interim/eye_tracking_samples.csv")
    parser.add_argument("--events-output", default="data/interim/eye_movement_events.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = collect_eye_tracking_from_videos(
        sessions_path=args.sessions,
        aoi_path=args.aoi,
        raw_output_path=args.raw_output,
        sample_output_path=args.samples_output,
        event_output_path=args.events_output,
    )
    print(f"Eye-tracking features saved: {args.raw_output} ({len(features)} rows)")


if __name__ == "__main__":
    main()
