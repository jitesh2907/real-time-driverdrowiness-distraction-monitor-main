from __future__ import annotations

import pytest

from driver_monitor.calibration import DriverCalibrator
from driver_monitor.config import MonitorConfig
from driver_monitor.geometry import FacialFeatures


def _feats(ts_ms: int, ear: float = 0.32, blink: float = 0.05, pitch: float = 8.0, yaw: float = -4.0, face: bool = True) -> FacialFeatures:
    return FacialFeatures(
        timestamp_ms=ts_ms,
        face_detected=face,
        ear_left=ear,
        ear_right=ear,
        ear=ear,
        mar=0.10,
        eye_blink_left=blink,
        eye_blink_right=blink,
        jaw_open=0.05,
        eye_closure=0.05,
        yawn_score=0.02,
        raw_pitch=pitch,
        raw_yaw=yaw,
        raw_roll=1.5,
    )


def test_calibration_learns_baseline_and_filters_blinks() -> None:
    cfg = MonitorConfig(calibration_duration_sec=3.0, calibration_min_samples=15)
    cal = DriverCalibrator(cfg)

    for i in range(40):
        t = i * 0.08  # 0.00s -> 3.12s
        # Inject 3 blinks during calibration
        if i in (10, 11, 25):
            prof = cal.update(t, _feats(int(t * 1000), ear=0.08, blink=0.90))
        else:
            prof = cal.update(t, _feats(int(t * 1000), ear=0.34, blink=0.04, pitch=10.0, yaw=-6.0))

    assert cal.is_complete
    assert prof is not None
    assert not prof.is_default_fallback
    assert prof.ear_baseline == pytest.approx(0.34, abs=1e-3)
    assert prof.pitch_0 == pytest.approx(10.0, abs=1e-3)
    assert prof.yaw_0 == pytest.approx(-6.0, abs=1e-3)

    p, y, r = cal.apply_pose_offset(10.0, -6.0, 1.5)
    assert (p, y, r) == pytest.approx((0.0, 0.0, 0.0), abs=1e-5)


def test_calibration_fallback_when_no_face() -> None:
    cfg = MonitorConfig(calibration_duration_sec=3.0, calibration_min_samples=15, default_ear_baseline=0.29)
    cal = DriverCalibrator(cfg)

    for i in range(35):
        t = i * 0.1
        cal.update(t, _feats(int(t * 1000), face=False))

    assert cal.is_complete
    assert cal.profile.is_default_fallback
    assert cal.profile.ear_baseline == pytest.approx(0.29)
