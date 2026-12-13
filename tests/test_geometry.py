from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pytest

from driver_monitor.geometry import (
    LEFT_EYE_INDICES,
    MOUTH_HORIZONTAL_INDICES,
    MOUTH_VERTICAL_PAIRS,
    RIGHT_EYE_INDICES,
    compute_ear,
    compute_mar,
    extract_facial_features,
    extract_head_pose_from_matrix,
    fuse_eye_closure,
    fuse_yawn_score,
)


@dataclass
class _Lm:
    x: float
    y: float
    z: float = 0.0


def _make_blank_landmarks() -> list[_Lm]:
    return [_Lm(0.5, 0.5, 0.0) for _ in range(478)]


def _set_eye(landmarks: list[_Lm], indices: tuple[int, ...], cx: float, cy: float, half_w: float, half_h: float) -> None:
    p1, p2, p3, p4, p5, p6 = indices
    landmarks[p1] = _Lm(cx - half_w, cy)
    landmarks[p4] = _Lm(cx + half_w, cy)
    landmarks[p2] = _Lm(cx - half_w * 0.3, cy - half_h)
    landmarks[p3] = _Lm(cx + half_w * 0.3, cy - half_h)
    landmarks[p6] = _Lm(cx - half_w * 0.3, cy + half_h)
    landmarks[p5] = _Lm(cx + half_w * 0.3, cy + half_h)


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def test_compute_ear_open_vs_closed_with_aspect_ratio() -> None:
    lms = _make_blank_landmarks()
    # Aspect 640x480: half_w=0.05 -> 32px (width=64px), half_h=0.02 -> 9.6px (height=19.2px) => EAR = 19.2/64 = 0.30
    _set_eye(lms, LEFT_EYE_INDICES, cx=0.35, cy=0.40, half_w=0.05, half_h=0.02)
    ear_open = compute_ear(lms, LEFT_EYE_INDICES, frame_width=640, frame_height=480)
    assert ear_open == pytest.approx(0.30, abs=1e-3)

    _set_eye(lms, LEFT_EYE_INDICES, cx=0.35, cy=0.40, half_w=0.05, half_h=0.003)
    ear_closed = compute_ear(lms, LEFT_EYE_INDICES, frame_width=640, frame_height=480)
    assert ear_closed == pytest.approx(0.045, abs=1e-3)


def test_compute_mar_closed_vs_yawn() -> None:
    lms = _make_blank_landmarks()
    l_idx, r_idx = MOUTH_HORIZONTAL_INDICES
    lms[l_idx] = _Lm(0.45, 0.70)
    lms[r_idx] = _Lm(0.55, 0.70)
    for top, bot in MOUTH_VERTICAL_PAIRS:
        lms[top] = _Lm(0.50, 0.695)
        lms[bot] = _Lm(0.50, 0.705)
    mar_closed = compute_mar(lms, frame_width=640, frame_height=480)
    assert mar_closed < 0.15

    for top, bot in MOUTH_VERTICAL_PAIRS:
        lms[top] = _Lm(0.50, 0.65)
        lms[bot] = _Lm(0.50, 0.75)
    mar_yawn = compute_mar(lms, frame_width=640, frame_height=480)
    assert mar_yawn > 0.65
    assert fuse_yawn_score(mar_yawn, jaw_open=0.80) > 0.75


def test_extract_head_pose_from_4x4_matrix() -> None:
    mat_id = np.eye(4, dtype=np.float64)
    p, y, r = extract_head_pose_from_matrix(mat_id)
    assert (p, y, r) == pytest.approx((0.0, 0.0, 0.0), abs=1e-5)

    # Looking down at lap (-25 deg pitch -> R_x(+25 deg) tilts +Z toward -Y)
    mat_down = np.eye(4, dtype=np.float64)
    mat_down[:3, :3] = _rot_x(25.0)
    p, y, r = extract_head_pose_from_matrix(mat_down)
    assert p == pytest.approx(-25.0, abs=1e-3)
    assert y == pytest.approx(0.0, abs=1e-3)

    # Looking sideways +30 deg yaw and +12 deg roll with uniform scaling factor 1.5
    mat_combo = np.eye(4, dtype=np.float64)
    mat_combo[:3, :3] = 1.5 * (_rot_y(30.0) @ _rot_x(10.0) @ _rot_z(12.0))
    mat_combo[:3, 3] = [0.1, -0.2, 5.0]
    p, y, r = extract_head_pose_from_matrix(mat_combo)
    assert p == pytest.approx(-10.0, abs=1e-3)
    assert y == pytest.approx(30.0, abs=1e-3)
    assert r == pytest.approx(12.0, abs=1e-3)


def test_fuse_eye_closure_prevents_head_turn_false_alarm() -> None:
    # When head turns 35 deg, 2D EAR foreshortens to 0.17 (vs 0.30 baseline), but ARKit blendshape stays 0.05.
    closure_turned = fuse_eye_closure(
        ear=0.17,
        ear_baseline=0.30,
        blink_left=0.05,
        blink_right=0.05,
        head_yaw_deg=35.0,
    )
    assert closure_turned < 0.30

    # Genuine closure combines low EAR and high blendshapes to exceed P80 (0.80)
    closure_real = fuse_eye_closure(
        ear=0.07,
        ear_baseline=0.30,
        blink_left=0.90,
        blink_right=0.92,
        head_yaw_deg=0.0,
    )
    assert closure_real >= 0.85


def test_extract_facial_features_end_to_end() -> None:
    lms = _make_blank_landmarks()
    _set_eye(lms, LEFT_EYE_INDICES, 0.35, 0.40, 0.05, 0.02)
    _set_eye(lms, RIGHT_EYE_INDICES, 0.65, 0.40, 0.05, 0.02)
    l_idx, r_idx = MOUTH_HORIZONTAL_INDICES
    lms[l_idx] = _Lm(0.45, 0.70)
    lms[r_idx] = _Lm(0.55, 0.70)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _rot_y(-28.0)

    feats = extract_facial_features(
        timestamp_ms=1000,
        landmarks=lms,
        blendshapes={"eyeBlinkLeft": 0.1, "eyeBlinkRight": 0.1, "jawOpen": 0.05},
        transformation_matrix=mat,
        ear_baseline=0.30,
    )
    assert feats.face_detected is True
    assert feats.ear == pytest.approx(0.30, abs=1e-3)
    assert feats.raw_yaw == pytest.approx(-28.0, abs=1e-3)
    assert feats.eye_closure < 0.20
