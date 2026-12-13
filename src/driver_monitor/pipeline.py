"""MediaPipe Tasks FaceLandmarker pipeline with stale-frame-dropping producer thread."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import atexit
import threading
import time
from typing import Any, Callable, Protocol, Sequence
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options
import numpy as np

from .config import MonitorConfig
from .geometry import (
    FacialFeatures,
    LEFT_EYE_INDICES,
    RIGHT_EYE_INDICES,
    compute_iris_gaze,
    extract_facial_features,
    extract_head_pose_from_matrix,
)
from .preprocessing import LowLightAdapter, assess_eye_visibility


@dataclass(slots=True)
class FramePacket:
    """Raw captured frame paired with monotonic capture timestamps."""

    frame_bgr: np.ndarray
    capture_ns: int
    timestamp_ms: int
    frame_id: int


@dataclass(slots=True)
class InferencePacket:
    """Processed frame with landmarks, extracted features, and pipeline timing."""

    frame_bgr: np.ndarray
    features: FacialFeatures
    landmarks: Sequence[object] | None
    latency_ms: float
    fps: float
    dropped_frames: int


class FrameSource(Protocol):
    """Protocol for camera, video, or synthetic frame producers."""

    def read(self) -> tuple[bool, np.ndarray | None]:
        ...

    def release(self) -> None:
        ...


class OpenCVCameraSource:
    """Low-latency OpenCV VideoCapture source."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480, target_fps: int = 30) -> None:
        # CAP_DSHOW avoids multi-second startup delays and internal buffering on Windows.
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera index {camera_index}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self._cap.read()

    def release(self) -> None:
        self._cap.release()


class VideoFileSource:
    """Looping or single-pass video file frame source."""

    def __init__(self, path: str, loop: bool = True, pace_fps: float = 30.0) -> None:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {path}")
        self._cap = cap
        self._loop = loop
        self._frame_interval = 1.0 / max(pace_fps, 1.0)
        self._last_read = 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        now = time.perf_counter()
        elapsed = now - self._last_read
        if self._last_read > 0 and elapsed < self._frame_interval:
            time.sleep(self._frame_interval - elapsed)
        self._last_read = time.perf_counter()

        ok, frame = self._cap.read()
        if not ok and self._loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        return ok, frame

    def release(self) -> None:
        self._cap.release()


class SyntheticFrameSource:
    """Headless synthetic frame generator for benchmarks and tests without a webcam."""

    def __init__(self, width: int = 640, height: int = 480, fps: float = 35.0) -> None:
        self._width = width
        self._height = height
        self._interval = 1.0 / max(fps, 1.0)
        self._last_ts = 0.0
        self._tick = 0

    def read(self) -> tuple[bool, np.ndarray | None]:
        now = time.perf_counter()
        if self._last_ts > 0:
            rem = self._interval - (now - self._last_ts)
            if rem > 0:
                time.sleep(rem)
        self._last_ts = time.perf_counter()
        self._tick += 1

        frame = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        frame[:] = (18, 22, 30)
        # Draw simple oval silhouette so frames are visually distinct per tick.
        cx, cy = self._width // 2, self._height // 2
        cv2.ellipse(frame, (cx, cy), (80, 110), 0, 0, 360, (60, 75, 95), 2)
        cv2.putText(
            frame,
            f"SYNTHETIC STREAM #{self._tick}",
            (20, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (130, 180, 220),
            1,
        )
        return True, frame

    def release(self) -> None:
        return None


class LatestFrameBuffer:
    """Single-slot thread-safe buffer that overwrites stale unconsumed frames."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: FramePacket | None = None
        self._closed = False
        self.dropped_frames = 0
        self.pushed_frames = 0

    def push(self, packet: FramePacket) -> None:
        with self._cond:
            if self._latest is not None:
                self.dropped_frames += 1
            self._latest = packet
            self.pushed_frames += 1
            self._cond.notify()

    def pop(self, timeout: float = 0.1) -> FramePacket | None:
        with self._cond:
            if self._latest is None and not self._closed:
                self._cond.wait(timeout=timeout)
            packet = self._latest
            self._latest = None
            return packet

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


_FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
_HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def ensure_model_downloaded(model_path: str, url: str) -> str:
    """Download MediaPipe .task model bundle on first run if not already present on disk."""
    target = Path(model_path)
    if target.exists() and target.stat().st_size > 0:
        return str(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, str(target))
    return str(target)


_MP_CACHE_LOCK = threading.Lock()
_FACE_LANDMARKER_CACHE: dict[tuple[str, str, int], tuple[vision.FaceLandmarker, list[Any], list[int]]] = {}
_HAND_LANDMARKER_CACHE: dict[str, tuple[vision.HandLandmarker, list[int]]] = {}


def _cleanup_cached_landmarkers() -> None:
    with _MP_CACHE_LOCK:
        for lm, _, _ in _FACE_LANDMARKER_CACHE.values():
            try:
                lm.close()
            except Exception:
                pass
        _FACE_LANDMARKER_CACHE.clear()
        for lm, _ in _HAND_LANDMARKER_CACHE.values():
            try:
                lm.close()
            except Exception:
                pass
        _HAND_LANDMARKER_CACHE.clear()


atexit.register(_cleanup_cached_landmarkers)


class FaceLandmarkerEngine:
    """Wrapper around MediaPipe Tasks FaceLandmarker supporting VIDEO and LIVE_STREAM."""

    def __init__(self, config: MonitorConfig) -> None:
        self._config = config
        mode_str = config.running_mode.upper()
        if mode_str == "LIVE_STREAM":
            running_mode = vision.RunningMode.LIVE_STREAM
        elif mode_str == "VIDEO":
            running_mode = vision.RunningMode.VIDEO
        else:
            raise ValueError(f"Unsupported running_mode: {config.running_mode!r}")

        self._running_mode = running_mode
        self._live_lock = threading.Lock()
        self._live_event = threading.Event()
        self._latest_live_result: tuple[vision.FaceLandmarkerResult, int] | None = None

        ensure_model_downloaded(config.model_path, _FACE_MODEL_URL)
        cache_key = (mode_str, str(Path(config.model_path).resolve()), int(config.num_faces))
        with _MP_CACHE_LOCK:
            cached = _FACE_LANDMARKER_CACHE.get(cache_key)
            if cached is None:
                listener_box: list[Any] = [self]
                ts_box: list[int] = [-1]

                def _dispatch_live(
                    result: vision.FaceLandmarkerResult,
                    output_image: mp.Image,
                    timestamp_ms: int,
                ) -> None:
                    target = listener_box[0]
                    if target is not None:
                        target._on_live_result(result, output_image, timestamp_ms)

                options = vision.FaceLandmarkerOptions(
                    base_options=base_options.BaseOptions(model_asset_path=config.model_path),
                    running_mode=running_mode,
                    num_faces=config.num_faces,
                    min_face_detection_confidence=config.min_face_detection_confidence,
                    min_face_presence_confidence=config.min_face_presence_confidence,
                    min_tracking_confidence=config.min_tracking_confidence,
                    output_face_blendshapes=True,
                    output_facial_transformation_matrixes=True,
                    result_callback=_dispatch_live if running_mode == vision.RunningMode.LIVE_STREAM else None,
                )
                lm = vision.FaceLandmarker.create_from_options(options)
                cached = (lm, listener_box, ts_box)
                _FACE_LANDMARKER_CACHE[cache_key] = cached
            else:
                cached[1][0] = self

        self._landmarker, self._listener_box, self._ts_box = cached
        self._call_lock = threading.Lock()

    def _on_live_result(
        self,
        result: vision.FaceLandmarkerResult,
        output_image: mp.Image,
        timestamp_ms: int,
    ) -> None:
        del output_image
        with self._live_lock:
            self._latest_live_result = (result, timestamp_ms)
            self._live_event.set()

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: int) -> vision.FaceLandmarkerResult | None:
        """Run FaceLandmarker on a BGR frame with strictly monotonic timestamp_ms."""
        with self._call_lock:
            if timestamp_ms <= self._ts_box[0]:
                timestamp_ms = self._ts_box[0] + 1
            self._ts_box[0] = timestamp_ms

            rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            if self._running_mode == vision.RunningMode.VIDEO:
                return self._landmarker.detect_for_video(mp_image, timestamp_ms)

            self._live_event.clear()
            self._landmarker.detect_async(mp_image, timestamp_ms)
            if self._live_event.wait(timeout=0.05):
                with self._live_lock:
                    if self._latest_live_result is not None:
                        return self._latest_live_result[0]
            return None

    def close(self) -> None:
        if self._listener_box[0] is self:
            self._listener_box[0] = None


class HandLandmarkerEngine:
    """Lightweight gated MediaPipe Tasks HandLandmarker for phone/hand-near-face checks."""

    def __init__(self, config: MonitorConfig) -> None:
        ensure_model_downloaded(config.hand_model_path, _HAND_MODEL_URL)
        cache_key = str(Path(config.hand_model_path).resolve())
        with _MP_CACHE_LOCK:
            cached = _HAND_LANDMARKER_CACHE.get(cache_key)
            if cached is None:
                options = vision.HandLandmarkerOptions(
                    base_options=base_options.BaseOptions(model_asset_path=config.hand_model_path),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
                lm = vision.HandLandmarker.create_from_options(options)
                cached = (lm, [-1])
                _HAND_LANDMARKER_CACHE[cache_key] = cached
        self._landmarker, self._ts_box = cached
        self._call_lock = threading.Lock()

    def detect_rgb(self, rgb_frame: np.ndarray, timestamp_ms: int) -> list[list[object]]:
        with self._call_lock:
            if timestamp_ms <= self._ts_box[0]:
                timestamp_ms = self._ts_box[0] + 1
            self._ts_box[0] = timestamp_ms
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            res = self._landmarker.detect_for_video(mp_image, timestamp_ms)
            return list(res.hand_landmarks) if res and res.hand_landmarks else []

    def close(self) -> None:
        # Cached per process to prevent Windows LiteRT CpuAccelerator handle double-free.
        return None


class LandmarkPipeline:
    """Producer-consumer pipeline keeping end-to-end latency minimal by dropping stale frames."""

    def __init__(
        self,
        config: MonitorConfig,
        source_factory: Callable[[], FrameSource] | None = None,
        engine_factory: Callable[[MonitorConfig], FaceLandmarkerEngine] | None = None,
        ear_baseline_provider: Callable[[], float] | None = None,
    ) -> None:
        self._config = config
        self._source_factory = source_factory or (
            lambda: OpenCVCameraSource(
                camera_index=config.camera_index,
                width=config.frame_width,
                height=config.frame_height,
                target_fps=config.target_fps,
            )
        )
        self._engine_factory = engine_factory or FaceLandmarkerEngine
        self._ear_baseline_provider = ear_baseline_provider or (lambda: config.default_ear_baseline)

        self._buffer = LatestFrameBuffer()
        self._low_light = LowLightAdapter(
            enabled=config.enable_low_light_adaptation,
            luminance_threshold=config.low_light_luminance_threshold,
            clahe_clip_limit=config.low_light_clahe_clip_limit,
            gamma=config.low_light_gamma,
        )
        self._stop_event = threading.Event()
        self._producer_thread: threading.Thread | None = None
        self._source: FrameSource | None = None
        self._engine: FaceLandmarkerEngine | None = None
        self._hand_engine: HandLandmarkerEngine | None = None
        self._cached_hands: list[list[object]] = []
        self._cached_hands_ts_ms: int = -10_000
        self._step_count: int = 0
        self._fps_timestamps: deque[float] = deque(maxlen=60)
        self._frame_seq = 0
        self._start_ns = 0

    def start(self) -> None:
        """Initialize FaceLandmarker and start the dedicated frame producer thread."""
        if self._producer_thread is not None:
            return
        self._stop_event.clear()
        self._start_ns = time.perf_counter_ns()
        self._source = self._source_factory()
        self._engine = self._engine_factory(self._config)
        if self._config.enable_hand_detection and Path(self._config.hand_model_path).exists():
            self._hand_engine = HandLandmarkerEngine(self._config)
        self._producer_thread = threading.Thread(
            target=self._capture_loop,
            name="camera-producer",
            daemon=True,
        )
        self._producer_thread.start()

    def _capture_loop(self) -> None:
        assert self._source is not None
        while not self._stop_event.is_set():
            ok, frame = self._source.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            now_ns = time.perf_counter_ns()
            ts_ms = max(0, (now_ns - self._start_ns) // 1_000_000)
            self._frame_seq += 1
            self._buffer.push(
                FramePacket(
                    frame_bgr=frame,
                    capture_ns=now_ns,
                    timestamp_ms=ts_ms,
                    frame_id=self._frame_seq,
                )
            )

    def step(self, timeout: float = 0.1) -> InferencePacket | None:
        """Consume the latest available frame and extract facial landmarks, blendshapes, and pose."""
        if self._engine is None:
            raise RuntimeError("Pipeline not started; call start() first.")
        packet = self._buffer.pop(timeout=timeout)
        if packet is None:
            return None

        processed_bgr, light_status = self._low_light.adapt(packet.frame_bgr)
        result = self._engine.process_frame(processed_bgr, packet.timestamp_ms)
        h, w = processed_bgr.shape[:2]
        self._step_count += 1

        landmarks = None
        blendshapes = None
        matrix = None
        eye_visibility = 1.0
        eye_occluded = False
        force_hand_check = False
        if result is not None and result.face_landmarks:
            landmarks = result.face_landmarks[0]
            if result.face_blendshapes:
                blendshapes = result.face_blendshapes[0]
            if result.facial_transformation_matrixes:
                matrix = result.facial_transformation_matrixes[0]
                pitch_est, _, _ = extract_head_pose_from_matrix(matrix)
                if pitch_est < self._config.hand_check_pitch_threshold_deg:
                    force_hand_check = True
            _, _, gaze_zone_est = compute_iris_gaze(landmarks)
            if gaze_zone_est == "DOWN_LAP_PHONE":
                force_hand_check = True
            eye_visibility, eye_occluded = assess_eye_visibility(
                processed_bgr,
                landmarks,
                min_visibility_score=self._config.eye_visibility_min_score,
                luminance_ratio_threshold=self._config.sunglasses_luminance_ratio_threshold,
                contrast_std_threshold=self._config.sunglasses_contrast_std_threshold,
            )

        features = extract_facial_features(
            timestamp_ms=packet.timestamp_ms,
            landmarks=landmarks,
            blendshapes=blendshapes,
            transformation_matrix=matrix,
            frame_width=w,
            frame_height=h,
            ear_baseline=self._ear_baseline_provider(),
            eye_visibility=eye_visibility,
            eye_occluded=eye_occluded,
            luminance_y=light_status.luminance_y,
            low_light_active=light_status.low_light_active,
            hand_landmarks_list=self._maybe_detect_hands(
                processed_bgr,
                packet.timestamp_ms,
                landmarks=landmarks,
                force_check=force_hand_check,
            ),
            hand_face_proximity_margin=self._config.hand_face_proximity_margin,
        )

        now = time.perf_counter()
        self._fps_timestamps.append(now)
        fps = 0.0
        if len(self._fps_timestamps) >= 2:
            span = self._fps_timestamps[-1] - self._fps_timestamps[0]
            if span > 1e-6:
                fps = (len(self._fps_timestamps) - 1) / span

        latency_ms = (time.perf_counter_ns() - packet.capture_ns) / 1_000_000.0
        return InferencePacket(
            frame_bgr=processed_bgr,
            features=features,
            landmarks=landmarks,
            latency_ms=latency_ms,
            fps=fps,
            dropped_frames=self._buffer.dropped_frames,
        )

    def stop(self) -> None:
        """Stop producer thread and release camera + FaceLandmarker resources."""
        self._stop_event.set()
        self._buffer.close()
        if self._producer_thread is not None:
            self._producer_thread.join(timeout=2.0)
            self._producer_thread = None
        if self._source is not None:
            self._source.release()
            self._source = None
        if self._engine is not None:
            self._engine.close()
            self._engine = None
        if self._hand_engine is not None:
            self._hand_engine.close()
            self._hand_engine = None

    def _maybe_detect_hands(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int,
        *,
        landmarks: Sequence[object] | None,
        force_check: bool = False,
    ) -> list[list[object]]:
        if self._hand_engine is None or not landmarks:
            return []
        # Gate HandLandmarker: run immediately when pitch/gaze drops or periodically.
        should_check = force_check or (
            self._step_count % max(1, self._config.hand_periodic_check_interval)
        ) == 0
        if not should_check and (timestamp_ms - self._cached_hands_ts_ms) <= 500:
            return self._cached_hands
        if not should_check:
            return []
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        self._cached_hands = self._hand_engine.detect_rgb(rgb, timestamp_ms)
        self._cached_hands_ts_ms = timestamp_ms
        return self._cached_hands


def draw_landmark_overlay(
    frame_bgr: np.ndarray,
    landmarks: Sequence[object] | None,
    features: FacialFeatures,
    *,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    alert_label: str = "NORMAL",
    alert_tier: int = 0,
    alertness_score: float = 100.0,
    perclos: float = 0.0,
    fps: float = 0.0,
    latency_ms: float = 0.0,
) -> np.ndarray:
    """Render facial landmarks, iris markers, and telemetry HUD onto a copy of the frame."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if landmarks:
        # Eye polygons
        for eye_indices in (LEFT_EYE_INDICES, RIGHT_EYE_INDICES):
            pts = np.array(
                [[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in eye_indices],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 235, 190), thickness=1)

        # Iris centers (468..477 when 478 landmarks are present)
        if len(landmarks) >= 478:
            for iris_idx in (468, 473):
                cx = int(landmarks[iris_idx].x * w)
                cy = int(landmarks[iris_idx].y * h)
                cv2.circle(canvas, (cx, cy), 3, (255, 200, 40), -1)

        # Inner mouth contour points
        mouth_pts = [78, 81, 13, 311, 308, 402, 14, 178]
        m_arr = np.array(
            [[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in mouth_pts],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [m_arr], isClosed=True, color=(180, 140, 255), thickness=1)

    disp_pitch = features.raw_pitch if pitch is None else pitch
    disp_yaw = features.raw_yaw if yaw is None else yaw
    disp_roll = features.raw_roll if roll is None else roll

    tier_colors = {
        0: (40, 210, 120),
        1: (0, 190, 255),
        2: (0, 120, 255),
        3: (40, 40, 255),
    }
    banner_color = tier_colors.get(alert_tier, (220, 220, 220))

    cv2.rectangle(canvas, (8, 8), (w - 8, 92), (16, 20, 28), -1)
    cv2.rectangle(canvas, (8, 8), (w - 8, 92), banner_color, 2)

    cv2.putText(
        canvas,
        f"STATE: {alert_label} (T{alert_tier}) | ALERTNESS: {alertness_score:5.1f} | PERCLOS: {perclos * 100:4.1f}%",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        banner_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"EAR: {features.ear:.3f} | MAR: {features.mar:.3f} | Closure: {features.eye_closure:.2f} | Jaw: {features.jaw_open:.2f}",
        (16, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (230, 236, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Pitch: {disp_pitch:+5.1f}  Yaw: {disp_yaw:+5.1f}  Roll: {disp_roll:+5.1f} | {fps:4.1f} FPS ({latency_ms:4.1f} ms)",
        (16, 79),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (170, 205, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas
