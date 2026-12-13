"""Thread-safe runtime orchestrating extraction, calibration, anomaly scoring, persistence, and streaming."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

import cv2

from .alerts import AlertCoordinator, LocalAudioPlayer
from .anomaly_engine import AnomalyEngine, AnomalySnapshot
from .config import MonitorConfig
from .geometry import FacialFeatures
from .pipeline import (
    FaceLandmarkerEngine,
    FrameSource,
    InferencePacket,
    LandmarkPipeline,
    draw_landmark_overlay,
)
from .storage import SessionStore, build_rest_stop_suggestion


def build_telemetry_payload(
    snapshot: AnomalySnapshot,
    features: FacialFeatures,
    *,
    fps: float,
    latency_ms: float,
    dropped_frames: int,
    alert_cue: dict[str, object],
    session_id: str = "",
    recent_events: list[dict[str, Any]] | None = None,
    wall_timestamp: float | None = None,
) -> dict[str, Any]:
    """Serialize live biometric state into the lightweight WebSocket JSON telemetry packet."""
    ts = round(time.time() if wall_timestamp is None else wall_timestamp, 3)
    return {
        "session_id": session_id,
        "timestamp": ts,
        "alertness_score": round(snapshot.alertness_score, 1),
        "perclos": round(snapshot.perclos, 4),
        "blink_rate": round(snapshot.blink_rate, 1),
        "head_yaw": round(snapshot.head_yaw, 2),
        "head_pitch": round(snapshot.head_pitch, 2),
        "head_roll": round(snapshot.head_roll, 2),
        "active_alert": snapshot.active_alert,
        "alert_tier": snapshot.alert_tier,
        "state": snapshot.state,
        "voice_prompt": snapshot.voice_prompt,
        "alert_cue": alert_cue,
        "calibrating": snapshot.calibrating,
        "calibration_progress": round(snapshot.calibration_progress, 3),
        "ear": round(snapshot.ear, 4),
        "ear_baseline": round(snapshot.ear_baseline, 4),
        "mar": round(snapshot.mar, 4),
        "eye_closure": round(snapshot.eye_closure, 3),
        "eye_blink_left": round(features.eye_blink_left, 3),
        "eye_blink_right": round(features.eye_blink_right, 3),
        "jaw_open": round(features.jaw_open, 3),
        "yawn_score": round(snapshot.yawn_score, 3),
        "yawn_count_3m": snapshot.yawn_count_3m,
        "distraction_streak_sec": round(snapshot.distraction_streak_sec, 2),
        "closed_streak_sec": round(snapshot.closed_streak_sec, 2),
        "head_nod_detected": snapshot.head_nod_detected,
        "limited_eye_visibility": snapshot.limited_eye_visibility,
        "eye_visibility": round(snapshot.eye_visibility, 3),
        "low_light_active": snapshot.low_light_active,
        "luminance_y": round(snapshot.luminance_y, 1),
        "gaze_x": round(snapshot.gaze_x, 3),
        "gaze_y": round(snapshot.gaze_y, 3),
        "gaze_zone": snapshot.gaze_zone,
        "tunnel_vision_detected": snapshot.tunnel_vision_detected,
        "gaze_dispersion": snapshot.gaze_dispersion,
        "hand_near_face": snapshot.hand_near_face,
        "phone_distraction_detected": snapshot.phone_distraction_detected,
        "pitch_velocity": snapshot.pitch_velocity,
        "smile_score": snapshot.smile_score,
        "raw_classic_ear_closure": snapshot.raw_classic_ear_closure,
        "raw_classic_perclos": snapshot.raw_classic_perclos,
        "raw_classic_alertness_score": snapshot.raw_classic_alertness_score,
        "rest_stop_recommended": snapshot.rest_stop_recommended,
        "rest_stop_suggestion": build_rest_stop_suggestion(
            snapshot.rest_stop_recommended,
            snapshot.alertness_score,
        ),
        "events": recent_events or [],
        "face_detected": features.face_detected,
        "fps": round(fps, 1),
        "latency_ms": round(latency_ms, 2),
        "dropped_frames": dropped_frames,
    }


class DriverMonitorRuntime:
    """Background processing runtime supplying WebSocket telemetry and MJPEG preview frames."""

    def __init__(
        self,
        config: MonitorConfig | None = None,
        *,
        source_factory: Callable[[], FrameSource] | None = None,
        engine_factory: Callable[[MonitorConfig], FaceLandmarkerEngine] | None = None,
    ) -> None:
        self.config = config or MonitorConfig()
        self.anomaly_engine = AnomalyEngine(self.config)
        self.store = SessionStore(self.config.db_path)
        self._session_id: str = self.store.start_session()
        self._alerts = AlertCoordinator(LocalAudioPlayer(enabled=self.config.enable_local_audio))
        self._pipeline = LandmarkPipeline(
            self.config,
            source_factory=source_factory,
            engine_factory=engine_factory,
            ear_baseline_provider=lambda: self.anomaly_engine.ear_baseline,
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._latest_telemetry: dict[str, Any] = self._initial_telemetry()
        self._latest_jpeg: bytes | None = None
        self._last_jpeg_ts: float = 0.0
        self._running = False
        self._error: str | None = None

    def _initial_telemetry(self) -> dict[str, Any]:
        return {
            "session_id": self._session_id,
            "timestamp": round(time.time(), 3),
            "alertness_score": 100.0,
            "perclos": 0.0,
            "blink_rate": 0.0,
            "head_yaw": 0.0,
            "head_pitch": 0.0,
            "head_roll": 0.0,
            "active_alert": "CALIBRATING",
            "alert_tier": 0,
            "state": "CALIBRATING",
            "voice_prompt": None,
            "alert_cue": {"tier": 0, "should_chime": False, "should_speak": False, "should_alarm": False},
            "calibrating": True,
            "calibration_progress": 0.0,
            "ear": 0.0,
            "ear_baseline": self.config.default_ear_baseline,
            "mar": 0.0,
            "eye_closure": 0.0,
            "eye_blink_left": 0.0,
            "eye_blink_right": 0.0,
            "jaw_open": 0.0,
            "yawn_score": 0.0,
            "yawn_count_3m": 0,
            "distraction_streak_sec": 0.0,
            "closed_streak_sec": 0.0,
            "head_nod_detected": False,
            "limited_eye_visibility": False,
            "eye_visibility": 1.0,
            "low_light_active": False,
            "luminance_y": 128.0,
            "gaze_x": 0.0,
            "gaze_y": 0.0,
            "gaze_zone": "ROAD_CENTER",
            "tunnel_vision_detected": False,
            "gaze_dispersion": 0.0,
            "hand_near_face": False,
            "phone_distraction_detected": False,
            "pitch_velocity": 0.0,
            "smile_score": 0.0,
            "raw_classic_ear_closure": 0.0,
            "raw_classic_perclos": 0.0,
            "raw_classic_alertness_score": 100.0,
            "rest_stop_recommended": False,
            "rest_stop_suggestion": build_rest_stop_suggestion(False, 100.0),
            "events": [],
            "face_detected": False,
            "fps": 0.0,
            "latency_ms": 0.0,
            "dropped_frames": 0,
        }

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def error(self) -> str | None:
        return self._error

    def start(self) -> None:
        if self._worker is not None:
            return
        self._stop_event.clear()
        self._error = None
        self._pipeline.start()
        self._running = True
        self._worker = threading.Thread(target=self._run_loop, name="monitor-runtime", daemon=True)
        self._worker.start()

    def _run_loop(self) -> None:
        mjpeg_interval = 1.0 / max(self.config.mjpeg_max_fps, 1.0)
        try:
            while not self._stop_event.is_set():
                packet: InferencePacket | None = self._pipeline.step(timeout=0.1)
                if packet is None:
                    continue
                now_sec = packet.features.timestamp_ms / 1000.0
                snapshot = self.anomaly_engine.update(now_sec, packet.features)
                cue = self._alerts.process(snapshot)
                wall_ts = time.time()
                with self._lock:
                    sid = self._session_id
                events = self.store.record_snapshot(sid, snapshot, wall_timestamp=wall_ts)
                payload = build_telemetry_payload(
                    snapshot,
                    packet.features,
                    fps=packet.fps,
                    latency_ms=packet.latency_ms,
                    dropped_frames=packet.dropped_frames,
                    alert_cue=cue,
                    session_id=sid,
                    recent_events=events,
                    wall_timestamp=wall_ts,
                )

                jpeg_bytes: bytes | None = None
                now_mono = time.perf_counter()
                if (now_mono - self._last_jpeg_ts) >= mjpeg_interval:
                    annotated = draw_landmark_overlay(
                        packet.frame_bgr,
                        packet.landmarks,
                        packet.features,
                        pitch=snapshot.head_pitch,
                        yaw=snapshot.head_yaw,
                        roll=snapshot.head_roll,
                        alert_label=snapshot.active_alert,
                        alert_tier=snapshot.alert_tier,
                        alertness_score=snapshot.alertness_score,
                        perclos=snapshot.perclos,
                        fps=packet.fps,
                        latency_ms=packet.latency_ms,
                    )
                    ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok:
                        jpeg_bytes = encoded.tobytes()
                        self._last_jpeg_ts = now_mono

                with self._lock:
                    self._latest_telemetry = payload
                    if jpeg_bytes is not None:
                        self._latest_jpeg = jpeg_bytes
        except Exception as exc:
            self._error = str(exc)
        finally:
            self._running = False

    def recalibrate(self) -> None:
        with self._lock:
            self.anomaly_engine.recalibrate()

    def latest_telemetry(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_telemetry)

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def rotate_session(self) -> dict[str, Any]:
        """End the active session, return its post-trip summary, and start a new session."""
        with self._lock:
            old_sid = self._session_id
            summary = self.store.end_session(old_sid)
            self._session_id = self.store.start_session()
            self.anomaly_engine.recalibrate()
            return summary

    def stop(self) -> None:
        self._stop_event.set()
        self._pipeline.stop()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
            self._worker = None
        self.store.end_session(self._session_id)
        self.store.close()
        self._alerts.close()
        self._running = False
