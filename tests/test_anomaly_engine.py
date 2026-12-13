from __future__ import annotations

import pytest

from driver_monitor.anomaly_engine import AnomalyEngine
from driver_monitor.config import MonitorConfig
from driver_monitor.geometry import FacialFeatures


def _make_features(
    t_sec: float,
    *,
    ear: float = 0.30,
    blink: float = 0.05,
    mar: float = 0.10,
    jaw_open: float = 0.05,
    pitch: float = 0.0,
    yaw: float = 0.0,
    roll: float = 0.0,
    face: bool = True,
) -> FacialFeatures:
    mar_norm = max(0.0, min(1.0, (mar - 0.12) / 0.48))
    yawn_score = max(0.0, min(1.0, 0.45 * mar_norm + 0.55 * jaw_open))
    return FacialFeatures(
        timestamp_ms=int(round(t_sec * 1000)),
        face_detected=face,
        ear_left=ear,
        ear_right=ear,
        ear=ear,
        mar=mar,
        eye_blink_left=blink,
        eye_blink_right=blink,
        jaw_open=jaw_open,
        eye_closure=0.0,
        yawn_score=yawn_score,
        raw_pitch=pitch,
        raw_yaw=yaw,
        raw_roll=roll,
    )


def _calibrate_engine(engine: AnomalyEngine, dt: float = 0.1, pitch_0: float = 0.0, yaw_0: float = 0.0) -> float:
    t = 0.0
    while t <= 3.1:
        snap = engine.update(t, _make_features(t, ear=0.30, blink=0.04, pitch=pitch_0, yaw=yaw_0))
        t += dt
    assert not snap.calibrating
    return t


def test_microsleep_triggers_after_1_5s_and_persists_until_2s_open() -> None:
    engine = AnomalyEngine(MonitorConfig())
    t = _calibrate_engine(engine)

    # Normal 250ms blink should NOT trigger microsleep or inflate PERCLOS
    for _ in range(3):  # 0.3s total, ep duration ~0.2-0.3s <= 0.40s
        snap = engine.update(t, _make_features(t, ear=0.06, blink=0.92))
        t += 0.1
    assert snap.state == "NORMAL"
    assert snap.perclos == 0.0

    # Reopen for 1.0s
    for _ in range(10):
        snap = engine.update(t, _make_features(t, ear=0.30, blink=0.04))
        t += 0.1
    assert snap.blink_rate > 0.0

    # Continuous >=80% eye closure for > 1.5s
    for step in range(18):  # 1.8s
        snap = engine.update(t, _make_features(t, ear=0.05, blink=0.95))
        t += 0.1
        if step < 15:
            assert snap.alert_tier < 3
    assert snap.state == "MICROSLEEP_CRITICAL"
    assert snap.alert_tier == 3
    assert snap.alertness_score <= 15.0

    # Open eyes for 1.2s (< 2.0s required): Tier 3 MUST remain latched!
    for _ in range(12):
        snap = engine.update(t, _make_features(t, ear=0.30, blink=0.03))
        t += 0.1
    assert snap.alert_tier == 3
    assert snap.state == "MICROSLEEP_CRITICAL"

    # Continue keeping eyes open past 2.0s total recovery -> Tier 3 clears
    for _ in range(10):
        snap = engine.update(t, _make_features(t, ear=0.30, blink=0.03))
        t += 0.1
    assert snap.alert_tier < 3


def test_perclos_progressive_thresholds_15_and_25_percent() -> None:
    engine = AnomalyEngine(MonitorConfig())
    t = _calibrate_engine(engine)

    # Warm up 10s of normal driving
    for _ in range(100):
        snap = engine.update(t, _make_features(t, ear=0.30, blink=0.03))
        t += 0.1

    # Add repeated 1.0s slow eyelid droops (below 1.5s microsleep, above 0.4s blink)
    # 4 episodes * 1.0s = 4.0s out of ~14s -> >25% PERCLOS, crossing 15% along the way
    saw_tier1 = False
    saw_tier2_perclos = False
    for ep in range(4):
        for _ in range(10):
            snap = engine.update(t, _make_features(t, ear=0.06, blink=0.90))
            t += 0.1
            if snap.alert_tier == 1 and snap.active_alert == "MILD_FATIGUE_PERCLOS":
                saw_tier1 = True
            if snap.alert_tier == 2 and snap.active_alert == "HIGH_RISK_PERCLOS":
                saw_tier2_perclos = True
        for _ in range(4):
            snap = engine.update(t, _make_features(t, ear=0.30, blink=0.03))
            t += 0.1

    assert saw_tier1
    assert saw_tier2_perclos
    assert snap.perclos >= 0.25
    assert snap.voice_prompt == "Fatigue detected, consider a break"


def test_yawn_frequency_filters_talking_and_flags_3_yawns_in_3_min() -> None:
    engine = AnomalyEngine(MonitorConfig())
    t = _calibrate_engine(engine)

    # 1.5s mouth movement (talking/singing) must NOT count as a yawn
    for _ in range(15):
        snap = engine.update(t, _make_features(t, mar=0.60, jaw_open=0.75))
        t += 0.1
    for _ in range(5):
        snap = engine.update(t, _make_features(t, mar=0.10, jaw_open=0.05))
        t += 0.1
    assert snap.yawn_count_3m == 0

    # Three genuine yawns (> 2.5s each)
    for y_idx in range(3):
        for _ in range(28):  # 2.8s
            snap = engine.update(t, _make_features(t, mar=0.65, jaw_open=0.80))
            t += 0.1
        for _ in range(10):
            snap = engine.update(t, _make_features(t, mar=0.10, jaw_open=0.05))
            t += 0.1
        if y_idx == 0:
            assert snap.yawn_count_3m == 1
            assert snap.alert_tier == 1

    assert snap.yawn_count_3m == 3
    assert snap.alert_tier == 2
    assert snap.active_alert == "YAWN_FATIGUE_ALERT"


def test_distraction_and_head_nod_detection() -> None:
    # Calibrate with camera mounted +10 deg pitch offset
    engine = AnomalyEngine(MonitorConfig())
    t = _calibrate_engine(engine, pitch_0=10.0, yaw_0=5.0)

    # Looking straight relative to mount (raw pitch=10, yaw=5 -> calibrated 0, 0)
    snap = engine.update(t, _make_features(t, pitch=10.0, yaw=5.0))
    t += 0.1
    assert snap.head_pitch == pytest.approx(0.0, abs=1e-3)
    assert snap.head_yaw == pytest.approx(0.0, abs=1e-3)

    # Brief 1.0s shoulder check (|yaw| = 30 > 25) should NOT trigger distraction
    for _ in range(10):
        snap = engine.update(t, _make_features(t, pitch=10.0, yaw=35.0))
        t += 0.1
    assert snap.state == "NORMAL"

    # Sustained > 2.5s looking down at lap (calibrated pitch = -24 < -20)
    for _ in range(27):
        snap = engine.update(t, _make_features(t, pitch=-14.0, yaw=5.0))
        t += 0.1
    assert snap.state == "DISTRACTED"
    assert snap.alert_tier == 2
    assert snap.voice_prompt == "Eyes on the road"

    # Clear distraction back to neutral
    for _ in range(5):
        snap = engine.update(t, _make_features(t, pitch=10.0, yaw=5.0))
        t += 0.1
    assert snap.state == "NORMAL"

    # Sharp downward head-nod oscillation (0 -> -18 -> -2 deg within 0.8s)
    nod_pitches = [10.0, 8.0, 0.0, -8.0, -9.0, 2.0, 8.0]
    for p_raw in nod_pitches:
        snap = engine.update(t, _make_features(t, pitch=p_raw, yaw=5.0))
        t += 0.1
    assert snap.head_nod_detected is True
    assert snap.alert_tier == 2
