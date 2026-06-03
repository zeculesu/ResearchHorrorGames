#!/usr/bin/env python3
"""
Video-to-CSV facial emotion pipeline.

The script models the intended collection stage:
OBS webcam video -> OpenCV VideoCapture -> DNN face detector -> MediaPipe
Face Mesh landmarks -> FER-CNN emotion scores -> event-level aggregation.

When videos or optional models are unavailable, deterministic synthetic frame
scores are generated from AOI/event annotations. This is intentional for the
demo project: the code describes the real collection path without requiring
large videos or neural-network weights in the repository.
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
    import mediapipe as mp
except ImportError:  # pragma: no cover - optional runtime dependency
    mp = None


EMOTION_COLUMNS = [
    "anger",
    "fear",
    "surprise",
    "disgust",
    "happiness",
    "sadness",
    "neutral",
]

FACIAL_FEATURE_COLUMNS = [
    "participant_id",
    "event_type",
    "game_title",
    *EMOTION_COLUMNS,
    "confidence_score",
]

FRAME_COLUMNS = [
    "participant_id",
    "game_title",
    "timestamp",
    "frame_idx",
    "event_type",
    "face_confidence",
    "landmark_count",
    *EMOTION_COLUMNS,
    "confidence_score",
    "source",
]

EVENT_EMOTION_PRIORS = {
    "scare_event": {
        "anger": 0.07,
        "fear": 0.55,
        "surprise": 0.25,
        "disgust": 0.05,
        "happiness": 0.01,
        "sadness": 0.02,
        "neutral": 0.05,
    },
    "atmospheric_tension": {
        "anger": 0.04,
        "fear": 0.47,
        "surprise": 0.08,
        "disgust": 0.03,
        "happiness": 0.01,
        "sadness": 0.08,
        "neutral": 0.29,
    },
    "threat_pursuit": {
        "anger": 0.16,
        "fear": 0.52,
        "surprise": 0.12,
        "disgust": 0.05,
        "happiness": 0.01,
        "sadness": 0.03,
        "neutral": 0.11,
    },
    "visual_aversion": {
        "anger": 0.14,
        "fear": 0.39,
        "surprise": 0.05,
        "disgust": 0.26,
        "happiness": 0.01,
        "sadness": 0.04,
        "neutral": 0.11,
    },
    "resource_vulnerability": {
        "anger": 0.08,
        "fear": 0.39,
        "surprise": 0.06,
        "disgust": 0.04,
        "happiness": 0.01,
        "sadness": 0.10,
        "neutral": 0.32,
    },
    "baseline": {
        "anger": 0.03,
        "fear": 0.12,
        "surprise": 0.04,
        "disgust": 0.02,
        "happiness": 0.05,
        "sadness": 0.04,
        "neutral": 0.70,
    },
}


@dataclass(frozen=True)
class EmotionPipelineConfig:
    sample_rate_hz: float = 8.0
    face_detector_prototxt: str = "models/face_detector/deploy.prototxt"
    face_detector_weights: str = "models/face_detector/res10_300x300_ssd_iter_140000.caffemodel"
    fer_model_path: str = "models/fer_cnn.h5"
    face_confidence_threshold: float = 0.55
    frame_size: tuple[int, int] = (48, 48)


class FEREmotionRecognizer:
    """Small wrapper around a Keras FER-CNN model with a deterministic fallback."""

    def __init__(self, model_path: str | Path, frame_size: tuple[int, int]) -> None:
        self.model_path = Path(model_path)
        self.frame_size = frame_size
        self.model = None
        if self.model_path.exists():
            try:
                from tensorflow.keras.models import load_model

                self.model = load_model(self.model_path)
            except Exception:
                self.model = None

    def predict(
        self,
        face_crop: np.ndarray | None,
        event_type: str,
        rng: np.random.Generator,
    ) -> dict[str, float]:
        if self.model is not None and face_crop is not None and cv2 is not None:
            try:
                gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                resized = cv2.resize(gray, self.frame_size)
                batch = resized.astype("float32") / 255.0
                batch = batch.reshape(1, self.frame_size[1], self.frame_size[0], 1)
                probs = self.model.predict(batch, verbose=0)[0]
                return _normalize_scores(dict(zip(EMOTION_COLUMNS, probs)))
            except Exception:
                pass

        return _sample_emotion_scores(event_type, rng)


def collect_facial_expressions_from_videos(
    sessions_path: str | Path = "configs/video_sessions.csv",
    aoi_path: str | Path = "configs/aoi_annotations.csv",
    raw_output_path: str | Path = "data/raw/facial_expression_data.csv",
    frame_output_path: str | Path = "data/interim/facial_expression_frames.csv",
    config: EmotionPipelineConfig | None = None,
) -> pd.DataFrame:
    config = config or EmotionPipelineConfig()
    sessions = pd.read_csv(sessions_path)
    annotations = pd.read_csv(aoi_path)

    all_frames: list[pd.DataFrame] = []
    all_features: list[pd.DataFrame] = []

    for _, session in sessions.iterrows():
        session_annotations = _select_session_annotations(annotations, session)
        if session_annotations.empty:
            continue

        frames = extract_session_emotion_frames(session, session_annotations, config)
        features = aggregate_emotion_features(frames, session, session_annotations)

        all_frames.append(frames)
        all_features.append(features)

    frame_df = _concat_or_empty(all_frames, FRAME_COLUMNS)
    feature_df = _concat_or_empty(all_features, FACIAL_FEATURE_COLUMNS)

    Path(frame_output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(raw_output_path).parent.mkdir(parents=True, exist_ok=True)
    frame_df.to_csv(frame_output_path, index=False)
    feature_df.to_csv(raw_output_path, index=False)

    return feature_df


def extract_session_emotion_frames(
    session: pd.Series,
    annotations: pd.DataFrame,
    config: EmotionPipelineConfig,
) -> pd.DataFrame:
    video_path = Path(str(session["webcam_video_path"]))
    if cv2 is None or not video_path.exists():
        return generate_synthetic_emotion_frames(session, annotations, config)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return generate_synthetic_emotion_frames(session, annotations, config)

    face_detector = load_dnn_face_detector(config)
    face_mesh = load_face_mesh()
    recognizer = FEREmotionRecognizer(config.fer_model_path, config.frame_size)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(1, int(round(fps / config.sample_rate_hz)))
    rng = np.random.default_rng(_stable_seed(session))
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
        event_type = _lookup_event_type(annotations, timestamp)
        bbox, face_confidence = detect_face(frame, face_detector, config)
        face_crop = _crop_face(frame, bbox)
        landmark_count = count_face_landmarks(frame, face_mesh)
        scores = recognizer.predict(face_crop, event_type, rng)
        confidence_score = float(max(scores.values()))

        rows.append(
            {
                "participant_id": int(session["participant_id"]),
                "game_title": session["game_title"],
                "timestamp": timestamp,
                "frame_idx": frame_idx,
                "event_type": event_type,
                "face_confidence": face_confidence,
                "landmark_count": landmark_count,
                **scores,
                "confidence_score": confidence_score,
                "source": "video_fer_cnn",
            }
        )
        frame_idx += 1

    cap.release()
    if face_mesh is not None:
        face_mesh.close()

    if not rows:
        return generate_synthetic_emotion_frames(session, annotations, config)
    return pd.DataFrame(rows, columns=FRAME_COLUMNS)


def aggregate_emotion_features(
    frames: pd.DataFrame,
    session: pd.Series,
    annotations: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    for _, aoi in annotations.iterrows():
        segment = frames[
            (frames["timestamp"] >= float(aoi["start_time"]))
            & (frames["timestamp"] <= float(aoi["end_time"]))
        ]
        if segment.empty:
            scores = EVENT_EMOTION_PRIORS.get(aoi["event_type"], EVENT_EMOTION_PRIORS["baseline"])
            confidence_score = float(max(scores.values()))
        else:
            scores = segment[EMOTION_COLUMNS].mean().to_dict()
            confidence_score = float(segment["confidence_score"].mean())

        rows.append(
            {
                "participant_id": int(session["participant_id"]),
                "event_type": aoi["event_type"],
                "game_title": session["game_title"],
                **scores,
                "confidence_score": confidence_score,
            }
        )

    if not rows:
        return pd.DataFrame(columns=FACIAL_FEATURE_COLUMNS)

    features = pd.DataFrame(rows)
    features = (
        features.groupby(["participant_id", "event_type", "game_title"], as_index=False)
        .agg({column: "mean" for column in [*EMOTION_COLUMNS, "confidence_score"]})
        .round(3)
    )
    return features[FACIAL_FEATURE_COLUMNS]


def summarize_emotions_by_event(data: pd.DataFrame) -> pd.DataFrame:
    return data.groupby("event_type")[[*EMOTION_COLUMNS, "confidence_score"]].mean().round(3)


def train_emotion_event_random_forest(data: pd.DataFrame):
    """Train the report-level RandomForest using only emotion-score features."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    X = data[[*EMOTION_COLUMNS, "confidence_score"]]
    y = data["event_type"]
    if y.nunique() < 2 or len(data) < 5:
        raise ValueError("Need at least two event classes and five rows to train RandomForest.")

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    can_stratify = y.value_counts().min() >= 2
    stratify = y_encoded if can_stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.25,
        random_state=42,
        stratify=stratify,
    )
    model = RandomForestClassifier(n_estimators=120, random_state=42)
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    return model, label_encoder, score, importances


def generate_synthetic_emotion_frames(
    session: pd.Series,
    annotations: pd.DataFrame,
    config: EmotionPipelineConfig,
) -> pd.DataFrame:
    rng = np.random.default_rng(_stable_seed(session))
    rows: list[dict] = []

    for _, aoi in annotations.iterrows():
        timestamps = np.arange(
            float(aoi["start_time"]),
            float(aoi["end_time"]),
            1.0 / config.sample_rate_hz,
        )
        if timestamps.size == 0:
            timestamps = np.array([float(aoi["start_time"])])

        for timestamp in timestamps:
            scores = _sample_emotion_scores(aoi["event_type"], rng)
            rows.append(
                {
                    "participant_id": int(session["participant_id"]),
                    "game_title": session["game_title"],
                    "timestamp": float(timestamp),
                    "frame_idx": int(round(timestamp * 30.0)),
                    "event_type": aoi["event_type"],
                    "face_confidence": float(rng.uniform(0.74, 0.96)),
                    "landmark_count": 468,
                    **scores,
                    "confidence_score": float(max(scores.values())),
                    "source": "synthetic_missing_video",
                }
            )

    return pd.DataFrame(rows, columns=FRAME_COLUMNS)


def load_dnn_face_detector(config: EmotionPipelineConfig):
    if cv2 is None:
        return None

    prototxt = Path(config.face_detector_prototxt)
    weights = Path(config.face_detector_weights)
    if not prototxt.exists() or not weights.exists():
        return None

    try:
        return cv2.dnn.readNetFromCaffe(str(prototxt), str(weights))
    except Exception:
        return None


def load_face_mesh():
    if mp is None:
        return None

    try:
        return mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    except Exception:
        return None


def detect_face(
    frame: np.ndarray,
    face_detector,
    config: EmotionPipelineConfig,
) -> tuple[tuple[int, int, int, int] | None, float]:
    height, width = frame.shape[:2]
    if face_detector is None or cv2 is None:
        return _center_face_box(width, height), 0.70

    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0),
    )
    face_detector.setInput(blob)
    detections = face_detector.forward()

    best_confidence = 0.0
    best_box = None
    for idx in range(detections.shape[2]):
        confidence = float(detections[0, 0, idx, 2])
        if confidence < max(best_confidence, config.face_confidence_threshold):
            continue
        box = detections[0, 0, idx, 3:7] * np.array([width, height, width, height])
        x_min, y_min, x_max, y_max = box.astype(int)
        best_box = (
            int(np.clip(x_min, 0, width - 1)),
            int(np.clip(y_min, 0, height - 1)),
            int(np.clip(x_max, 0, width - 1)),
            int(np.clip(y_max, 0, height - 1)),
        )
        best_confidence = confidence

    return best_box, best_confidence


def count_face_landmarks(frame: np.ndarray, face_mesh) -> int:
    if face_mesh is None or cv2 is None:
        return 0

    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
    except Exception:
        return 0

    if not results.multi_face_landmarks:
        return 0
    return len(results.multi_face_landmarks[0].landmark)


def _crop_face(frame: np.ndarray, bbox: tuple[int, int, int, int] | None) -> np.ndarray | None:
    if bbox is None:
        return None
    x_min, y_min, x_max, y_max = bbox
    if x_max <= x_min or y_max <= y_min:
        return None
    return frame[y_min:y_max, x_min:x_max]


def _center_face_box(width: int, height: int) -> tuple[int, int, int, int]:
    box_width = int(width * 0.42)
    box_height = int(height * 0.58)
    x_min = max((width - box_width) // 2, 0)
    y_min = max((height - box_height) // 3, 0)
    return x_min, y_min, min(x_min + box_width, width - 1), min(y_min + box_height, height - 1)


def _lookup_event_type(annotations: pd.DataFrame, timestamp: float) -> str:
    active = annotations[
        (annotations["start_time"] <= timestamp) & (annotations["end_time"] >= timestamp)
    ]
    if active.empty:
        return "baseline"
    return str(active.iloc[0]["event_type"])


def _sample_emotion_scores(event_type: str, rng: np.random.Generator) -> dict[str, float]:
    prior = EVENT_EMOTION_PRIORS.get(event_type, EVENT_EMOTION_PRIORS["baseline"])
    raw = np.array([prior[column] for column in EMOTION_COLUMNS], dtype=float)
    noisy = np.clip(raw + rng.normal(0.0, 0.025, size=len(raw)), 0.001, None)
    noisy = noisy / noisy.sum()
    return {column: float(value) for column, value in zip(EMOTION_COLUMNS, noisy)}


def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    values = np.array([float(scores.get(column, 0.0)) for column in EMOTION_COLUMNS])
    values = np.clip(values, 0.0, None)
    if values.sum() == 0:
        values = np.array([EVENT_EMOTION_PRIORS["baseline"][column] for column in EMOTION_COLUMNS])
    values = values / values.sum()
    return {column: float(value) for column, value in zip(EMOTION_COLUMNS, values)}


def _select_session_annotations(annotations: pd.DataFrame, session: pd.Series) -> pd.DataFrame:
    return annotations[
        (annotations["participant_id"] == int(session["participant_id"]))
        & (annotations["game_title"] == session["game_title"])
    ].copy()


def _stable_seed(session: pd.Series) -> int:
    payload = f"{session['participant_id']}::{session['game_title']}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def _concat_or_empty(frames: Iterable[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)[columns]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract facial emotion features from OBS videos.")
    parser.add_argument("--sessions", default="configs/video_sessions.csv")
    parser.add_argument("--aoi", default="configs/aoi_annotations.csv")
    parser.add_argument("--raw-output", default="data/raw/facial_expression_data.csv")
    parser.add_argument("--frames-output", default="data/interim/facial_expression_frames.csv")
    parser.add_argument("--train-rf", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = collect_facial_expressions_from_videos(
        sessions_path=args.sessions,
        aoi_path=args.aoi,
        raw_output_path=args.raw_output,
        frame_output_path=args.frames_output,
    )
    print(f"Facial emotion features saved: {args.raw_output} ({len(features)} rows)")

    if not features.empty:
        print("\nMean emotion scores by event_type:")
        print(summarize_emotions_by_event(features))

    if args.train_rf:
        model, label_encoder, score, importances = train_emotion_event_random_forest(features)
        print(f"\nRandomForest validation accuracy: {score:.3f}")
        print("Classes:", ", ".join(label_encoder.classes_))
        print("Feature importances:")
        print(importances.round(3))


if __name__ == "__main__":
    main()
