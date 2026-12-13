from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from driver_monitor.anomaly_engine import AnomalyEngine
from driver_monitor.calibration import DriverCalibrator
from driver_monitor.config import MonitorConfig
from driver_monitor.geometry import (
    FacialFeatures,
    LEFT_IRIS_INDICES,
    RIGHT_IRIS_INDICES,
    compute_hand_near_face,
    compute_iris_gaze,
    fuse_eye_closure,
)
from driver_monitor.pipeline import HandLandmarkerEngine


@dataclass
class _Lm:
    x: float
    y: float
    z: float = 0.0


def test_smile_laughter_fusion_eliminates_ear_false_alarm() -> None:
    # Smiling narrows EAR from 0.30 down to 0.14 while eyeBlinkLeft/Right remain 0.05
    closure_smiling = fuse_eye_closure(
        ear=0.14,
        ear_baseline=0.30,
        blink_left=0.05,
        blink_right=0.05,
        smile_score=0.85,
    )
    assert closure_smiling < 0.25


def test_iris_gaze_catches_lap_glance_at_zero_head_yaw_and_pitch() -> None:
    lms = [_Lm(0.5, 0.5) for _ in range(478)]
    # Viewer left eye corners & lids
    lms[33], lms[133] = _Lm(0.30, 0.40), _Lm(0.40, 0.40)
    lms[159], lms[145] = _Lm(0.35, 0.38), _Lm(0.35, 0.42)
    # Viewer right eye corners & lids
    lms[362], lms[263] = _Lm(0.60, 0.40), _Lm(0.70, 0.40)
    lms[386], lms[374] = _Lm(0.65, 0.38), _Lm(0.65, 0.42)

    # Shift all 10 iris landmarks downward toward y=0.415 (looking down at phone in lap)
    for idx in LEFT_IRIS_INDICES:
        lms[idx] = _Lm(0.35, 0.416)
    for idx in RIGHT_IRIS_INDICES:
        lms[idx] = _Lm(0.65, 0.416)

    gx, gy, zone = compute_iris_gaze(lms)
    assert gy < -0.32
    assert zone == "DOWN_LAP_PHONE"

    engine = AnomalyEngine(MonitorConfig())
    t = 0.0
    while t <= 3.1:
        engine.update(
            t,
            FacialFeatures(
                timestamp_ms=int(t * 1000),
                face_detected=True,
                ear_left=0.30,
                ear_right=0.30,
                ear=0.30,
                mar=0.10,
                eye_blink_left=0.04,
                eye_blink_right=0.04,
                jaw_open=0.04,
                eye_closure=0.04,
                yawn_score=0.02,
                raw_pitch=0.0,
                raw_yaw=0.0,
                raw_roll=0.0,
                gaze_x=0.0,
                gaze_y=0.0,
                gaze_zone="ROAD_CENTER",
            ),
        )
        t += 0.1

    # Head stays strictly 0 deg pitch & 0 deg yaw, but iris gaze looks down at phone > 2.5s
    for _ in range(28):
        snap = engine.update(
            t,
            FacialFeatures(
                timestamp_ms=int(t * 1000),
                face_detected=True,
                ear_left=0.30,
                ear_right=0.30,
                ear=0.30,
                mar=0.10,
                eye_blink_left=0.04,
                eye_blink_right=0.04,
                jaw_open=0.04,
                eye_closure=0.04,
                yawn_score=0.02,
                raw_pitch=0.0,
                raw_yaw=0.0,
                raw_roll=0.0,
                gaze_x=gx,
                gaze_y=gy,
                gaze_zone="DOWN_LAP_PHONE",
            ),
        )
        t += 0.1

    assert snap.state == "DISTRACTED"
    assert snap.active_alert == "GAZE_OFF_ROAD_DISTRACTION"


def test_tunnel_vision_frozen_gaze_and_low_blink_rate() -> None:
    cfg = MonitorConfig(tunnel_vision_min_window_sec=12.0, tunnel_vision_blink_rate_max=4.0)
    engine = AnomalyEngine(cfg)

    def _f(t: float) -> FacialFeatures:
        return FacialFeatures(
            timestamp_ms=int(t * 1000),
            face_detected=True,
            ear_left=0.30,
            ear_right=0.30,
            ear=0.30,
            mar=0.10,
            eye_blink_left=0.03,
            eye_blink_right=0.03,
            jaw_open=0.04,
            eye_closure=0.03,
            yawn_score=0.02,
            raw_pitch=0.0,
            raw_yaw=0.0,
            raw_roll=0.0,
            gaze_x=0.01,
            gaze_y=0.01,
            gaze_zone="ROAD_CENTER",
        )

    t = 0.0
    while t <= 3.1:
        engine.update(t, _f(t))
        t += 0.2

    # Stare continuously with zero blinks and frozen gaze for 13 seconds
    for _ in range(66):
        snap = engine.update(t, _f(t))
        t += 0.2

    assert snap.blink_rate < 4.0
    assert snap.tunnel_vision_detected is True
    assert snap.active_alert == "COGNITIVE_TUNNEL_VISION"


def test_hand_near_face_and_hand_landmarker_model() -> None:
    face_lms = [_Lm(0.5, 0.5) for _ in range(478)]
    face_lms[0] = _Lm(0.40, 0.30)
    face_lms[152] = _Lm(0.60, 0.70)

    hand_near = [_Lm(0.52, 0.55) for _ in range(21)]
    near, dist = compute_hand_near_face(face_lms, [hand_near], margin=0.08)
    assert near is True
    assert dist < 0.2

    hand_far = [_Lm(0.92, 0.95) for _ in range(21)]
    far, _ = compute_hand_near_face(face_lms, [hand_far], margin=0.08)
    assert far is False

    # Verify HandLandmarker Tasks bundle loads and runs on a blank RGB frame
    hand_eng = HandLandmarkerEngine(MonitorConfig())
    try:
        hands = hand_eng.detect_rgb(np.zeros((240, 320, 3), dtype=np.uint8), 10)
        assert hands == []
    finally:
        hand_eng.close()

    # Verify AnomalyEngine flags PHONE_HAND_DISTRACTION separately from fatigue
    engine = AnomalyEngine(MonitorConfig(hand_distraction_duration_sec=1.5))
    t = 0.0
    while t <= 3.1:
        engine.update(
            t,
            FacialFeatures(
                timestamp_ms=int(t * 1000),
                face_detected=True,
                ear_left=0.30,
                ear_right=0.30,
                ear=0.30,
                mar=0.10,
                eye_blink_left=0.03,
                eye_blink_right=0.03,
                jaw_open=0.04,
                eye_closure=0.03,
                yawn_score=0.02,
                raw_pitch=0.0,
                raw_yaw=0.0,
                raw_roll=0.0,
            ),
        )
        t += 0.1

    for _ in range(18):
        snap = engine.update(
            t,
            FacialFeatures(
                timestamp_ms=int(t * 1000),
                face_detected=True,
                ear_left=0.30,
                ear_right=0.30,
                ear=0.30,
                mar=0.10,
                eye_blink_left=0.03,
                eye_blink_right=0.03,
                jaw_open=0.04,
                eye_closure=0.03,
                yawn_score=0.02,
                raw_pitch=0.0,
                raw_yaw=0.0,
                raw_roll=0.0,
                hand_near_face=True,
            ),
        )
        t += 0.1
    assert snap.phone_distraction_detected is True
    assert snap.state == "DISTRACTED"
    assert snap.active_alert == "PHONE_HAND_DISTRACTION"


def test_adaptive_baseline_tracks_slow_posture_drift() -> None:
    cfg = MonitorConfig(calibration_duration_sec=3.0, calibration_min_samples=10, adaptive_pose_tau_sec=20.0)
    cal = DriverCalibrator(cfg)
    for i in range(35):
        t = i * 0.1
        cal.update(
            t,
            FacialFeatures(
                timestamp_ms=int(t * 1000),
                face_detected=True,
                ear_left=0.30,
                ear_right=0.30,
                ear=0.30,
                mar=0.10,
                eye_blink_left=0.04,
                eye_blink_right=0.04,
                jaw_open=0.04,
                eye_closure=0.04,
                yawn_score=0.02,
                raw_pitch=0.0,
                raw_yaw=0.0,
                raw_roll=0.0,
            ),
        )
    assert cal.is_complete
    assert cal.profile.pitch_0 == pytest.approx(0.0, abs=1e-3)

    # Driver gradually slouches 5 deg lower over 40s of steady normal driving
    slouched = FacialFeatures(
        timestamp_ms=5000,
        face_detected=True,
        ear_left=0.32,
        ear_right=0.32,
        ear=0.32,
        mar=0.10,
        eye_blink_left=0.04,
        eye_blink_right=0.04,
        jaw_open=0.04,
        eye_closure=0.04,
        yawn_score=0.02,
        raw_pitch=-5.0,
        raw_yaw=0.0,
        raw_roll=0.0,
    )
    for _ in range(100):
        cal.adapt_baseline(0.4, slouched, is_normal_state=True, limited_eye_visibility=False)

    assert cal.profile.pitch_0 < -3.0
    assert cal.profile.ear_baseline > 0.30


def test_signal_inspector_raw_classic_vs_modern_fused_during_turn_and_talking() -> None:
    engine = AnomalyEngine(MonitorConfig())
    t = 0.0
    while t <= 3.1:
        engine.update(
            t,
            FacialFeatures(
                timestamp_ms=int(t * 1000),
                face_detected=True,
                ear_left=0.30,
                ear_right=0.30,
                ear=0.30,
                mar=0.10,
                eye_blink_left=0.03,
                eye_blink_right=0.03,
                jaw_open=0.03,
                eye_closure=0.03,
                yawn_score=0.02,
                raw_pitch=0.0,
                raw_yaw=0.0,
                raw_roll=0.0,
            ),
        )
        t += 0.1

    # Simulate smiling/talking while glancing slightly: raw geometric EAR drops to 0.10 and MAR rises to 0.50,
    # while ARKit eyeBlinkLeft/Right remain 0.04 and smile_score=0.80.
    for _ in range(15):
        snap = engine.update(
            t,
            FacialFeatures(
                timestamp_ms=int(t * 1000),
                face_detected=True,
                ear_left=0.10,
                ear_right=0.10,
                ear=0.10,
                mar=0.50,
                eye_blink_left=0.04,
                eye_blink_right=0.04,
                jaw_open=0.35,
                eye_closure=0.15,
                yawn_score=0.35,
                raw_pitch=0.0,
                raw_yaw=22.0,
                raw_roll=0.0,
                smile_score=0.80,
            ),
        )
        t += 0.1

    # Classic raw EAR sees >80% closure & drops classic alertness score, while modern fused stays normal!
    assert snap.raw_classic_ear_closure >= 0.80
    assert snap.raw_classic_perclos > 0.05
    assert snap.raw_classic_alertness_score < 75.0
    assert snap.eye_closure < 0.30
    assert snap.perclos == 0.0
    assert snap.alertness_score >= 95.0
    assert snap.state == "NORMAL"
