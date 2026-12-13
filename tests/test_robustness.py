from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from driver_monitor.anomaly_engine import AnomalyEngine
from driver_monitor.config import MonitorConfig
from driver_monitor.geometry import FacialFeatures, LEFT_EYE_INDICES, RIGHT_EYE_INDICES
from driver_monitor.preprocessing import LowLightAdapter, assess_eye_visibility


@dataclass
class _VisLm:
    x: float
    y: float
    z: float = 0.0
    visibility: float | None = None
    presence: float | None = None


def test_low_light_adapter_applies_clahe_and_gamma_in_dark_cabin() -> None:
    adapter = LowLightAdapter(enabled=True, luminance_threshold=75.0, clahe_clip_limit=2.5, gamma=1.45)

    dark_frame = np.full((120, 160, 3), 24, dtype=np.uint8)
    dark_frame[40:80, 50:110] = 35
    enhanced, status_dark = adapter.adapt(dark_frame)
    assert status_dark.low_light_active is True
    assert status_dark.luminance_y < 75.0
    assert status_dark.enhanced_luminance_y > status_dark.luminance_y
    assert enhanced.shape == dark_frame.shape

    bright_frame = np.full((120, 160, 3), 135, dtype=np.uint8)
    untouched, status_bright = adapter.adapt(bright_frame)
    assert status_bright.low_light_active is False
    assert untouched is bright_frame


def test_assess_eye_visibility_detects_low_visibility_and_sunglasses_roi() -> None:
    lms = [_VisLm(0.5, 0.5) for _ in range(478)]
    for idx in LEFT_EYE_INDICES:
        lms[idx] = _VisLm(0.35, 0.40, visibility=0.25)
    for idx in RIGHT_EYE_INDICES:
        lms[idx] = _VisLm(0.65, 0.40, visibility=0.30)

    vis_score, occluded = assess_eye_visibility(None, lms, min_visibility_score=0.50)
    assert occluded is True
    assert vis_score < 0.50

    # Synthetic image test: bright cheeks/forehead (160), dark uniform sunglasses over eye boxes (12)
    lms_img = [_VisLm(0.5, 0.5) for _ in range(478)]
    for i, idx in enumerate(LEFT_EYE_INDICES):
        lms_img[idx] = _VisLm(0.30 + 0.02 * (i % 3), 0.40 + 0.01 * (i // 3))
    for i, idx in enumerate(RIGHT_EYE_INDICES):
        lms_img[idx] = _VisLm(0.65 + 0.02 * (i % 3), 0.40 + 0.01 * (i // 3))
    lms_img[50] = _VisLm(0.30, 0.65)
    lms_img[280] = _VisLm(0.70, 0.65)
    lms_img[10] = _VisLm(0.50, 0.20)

    frame = np.full((240, 320, 3), 160, dtype=np.uint8)
    # Paint dark polarized lens patches over left & right eye bounding areas
    frame[85:110, 85:125] = 12
    frame[85:110, 195:235] = 12
    vis_roi, occ_roi = assess_eye_visibility(frame, lms_img)
    assert occ_roi is True
    assert vis_roi < 0.50


def test_sunglasses_mode_suppresses_false_microsleep_and_prioritizes_head_nods() -> None:
    engine = AnomalyEngine(MonitorConfig())

    def _feat(t: float, *, ear: float = 0.30, blink: float = 0.05, pitch: float = 0.0, vis: float = 1.0, occ: bool = False) -> FacialFeatures:
        return FacialFeatures(
            timestamp_ms=int(round(t * 1000)),
            face_detected=True,
            ear_left=ear,
            ear_right=ear,
            ear=ear,
            mar=0.10,
            eye_blink_left=blink,
            eye_blink_right=blink,
            jaw_open=0.05,
            eye_closure=0.0,
            yawn_score=0.02,
            raw_pitch=pitch,
            raw_yaw=0.0,
            raw_roll=0.0,
            eye_visibility=vis,
            eye_occluded=occ,
        )

    # 3-second calibration
    t = 0.0
    while t <= 3.1:
        snap = engine.update(t, _feat(t))
        t += 0.1
    assert not snap.calibrating

    # Driver puts on sunglasses (low eye visibility) and eye landmarks look closed for 2.2s
    for _ in range(22):
        snap = engine.update(t, _feat(t, ear=0.05, blink=0.95, vis=0.25, occ=True))
        t += 0.1
    assert snap.limited_eye_visibility is True
    assert snap.alert_tier == 0
    assert snap.state == "NORMAL"
    assert snap.active_alert == "LIMITED_EYE_VISIBILITY"

    # Sharp head-nodding oscillation still triggers Tier 2 fatigue warning even with sunglasses on
    for p in (0.0, -5.0, -15.0, -17.0, -4.0, 0.0):
        snap = engine.update(t, _feat(t, ear=0.05, blink=0.95, pitch=p, vis=0.25, occ=True))
        t += 0.1
    assert snap.head_nod_detected is True
    assert snap.alert_tier == 2
    assert snap.active_alert == "HEAD_NOD_DETECTED"
