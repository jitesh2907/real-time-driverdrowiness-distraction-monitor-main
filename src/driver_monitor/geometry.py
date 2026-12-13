"""Facial geometry, ARKit blendshape fusion, and 3D head-pose extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


# Canonical MediaPipe 478 landmark indices (including 10 iris landmarks 468..477)
LEFT_EYE_INDICES = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_INDICES = (362, 385, 387, 263, 373, 380)
LEFT_IRIS_INDICES = (468, 469, 470, 471, 472)
RIGHT_IRIS_INDICES = (473, 474, 475, 476, 477)
MOUTH_HORIZONTAL_INDICES = (78, 308)
MOUTH_VERTICAL_PAIRS = ((81, 178), (13, 14), (311, 402))


@dataclass(frozen=True, slots=True)
class FacialFeatures:
    """Extracted per-frame geometric + blendshape + 3D head-pose features."""

    timestamp_ms: int
    face_detected: bool
    ear_left: float
    ear_right: float
    ear: float
    mar: float
    eye_blink_left: float
    eye_blink_right: float
    jaw_open: float
    eye_closure: float
    yawn_score: float
    raw_pitch: float
    raw_yaw: float
    raw_roll: float
    eye_visibility: float = 1.0
    eye_occluded: bool = False
    luminance_y: float = 128.0
    low_light_active: bool = False
    smile_score: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    gaze_zone: str = "ROAD_CENTER"
    hand_near_face: bool = False
    hand_face_distance: float = 1.0


def _landmark_xy(landmark: object, width: float, height: float) -> np.ndarray:
    """Convert normalized landmark or tuple to aspect-corrected pixel coordinates."""
    if hasattr(landmark, "x"):
        return np.array([float(landmark.x) * width, float(landmark.y) * height], dtype=np.float64)
    return np.array([float(landmark[0]) * width, float(landmark[1]) * height], dtype=np.float64)


def compute_ear(
    landmarks: Sequence[object],
    indices: Sequence[int],
    frame_width: int = 640,
    frame_height: int = 480,
) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 canonical eye landmarks."""
    p1 = _landmark_xy(landmarks[indices[0]], frame_width, frame_height)
    p2 = _landmark_xy(landmarks[indices[1]], frame_width, frame_height)
    p3 = _landmark_xy(landmarks[indices[2]], frame_width, frame_height)
    p4 = _landmark_xy(landmarks[indices[3]], frame_width, frame_height)
    p5 = _landmark_xy(landmarks[indices[4]], frame_width, frame_height)
    p6 = _landmark_xy(landmarks[indices[5]], frame_width, frame_height)

    horiz = float(np.linalg.norm(p1 - p4))
    if horiz <= 1e-6:
        return 0.0
    vert1 = float(np.linalg.norm(p2 - p6))
    vert2 = float(np.linalg.norm(p3 - p5))
    return (vert1 + vert2) / (2.0 * horiz)


def compute_mar(
    landmarks: Sequence[object],
    horizontal_indices: tuple[int, int] = MOUTH_HORIZONTAL_INDICES,
    vertical_pairs: Sequence[tuple[int, int]] = MOUTH_VERTICAL_PAIRS,
    frame_width: int = 640,
    frame_height: int = 480,
) -> float:
    """Compute Mouth Aspect Ratio (MAR) from inner-lip landmarks."""
    left_corner = _landmark_xy(landmarks[horizontal_indices[0]], frame_width, frame_height)
    right_corner = _landmark_xy(landmarks[horizontal_indices[1]], frame_width, frame_height)
    horiz = float(np.linalg.norm(left_corner - right_corner))
    if horiz <= 1e-6:
        return 0.0

    verts = [
        float(
            np.linalg.norm(
                _landmark_xy(landmarks[top], frame_width, frame_height)
                - _landmark_xy(landmarks[bot], frame_width, frame_height)
            )
        )
        for top, bot in vertical_pairs
    ]
    return float(sum(verts) / (len(verts) * horiz))


def extract_blendshapes_dict(blendshapes: Sequence[object] | None) -> dict[str, float]:
    """Convert MediaPipe Category list into {category_name: score}."""
    if not blendshapes:
        return {}
    out: dict[str, float] = {}
    for cat in blendshapes:
        if hasattr(cat, "category_name"):
            out[str(cat.category_name)] = float(cat.score)
        elif isinstance(cat, Mapping) and "category_name" in cat:
            out[str(cat["category_name"])] = float(cat["score"])
    return out


def extract_head_pose_from_matrix(matrix: np.ndarray) -> tuple[float, float, float]:
    """Extract (pitch, yaw, roll) in degrees directly from a 4x4 facial transformation matrix.

    Coordinate convention (MediaPipe FaceLandmarker canonical face space):
      +X: right in image (subject's left), +Y: up, +Z: toward camera.
      - Pitch < 0 when looking down (e.g. at lap), Pitch > 0 when looking up.
      - Yaw   != 0 when turning head left/right.
      - Roll  != 0 when tilting head toward shoulders.
    """
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transformation matrix, got {mat.shape}")

    rot = mat[:3, :3]
    # Orthonormalize via SVD in case of numerical drift or uniform scale.
    u, _, vt = np.linalg.svd(rot)
    rot_ortho = u @ vt
    if np.linalg.det(rot_ortho) < 0:
        u[:, -1] *= -1.0
        rot_ortho = u @ vt

    # Forward vector z_face = rot_ortho @ [0, 0, 1]
    fx, fy, fz = float(rot_ortho[0, 2]), float(rot_ortho[1, 2]), float(rot_ortho[2, 2])
    horiz = float(np.hypot(fx, fz))
    yaw_rad = float(np.arctan2(fx, fz))
    pitch_rad = float(np.arctan2(fy, horiz))

    # Undo yaw (around +Y) and pitch (around +X by -pitch_rad) to isolate roll around +Z.
    cy, sy = np.cos(-yaw_rad), np.sin(-yaw_rad)
    r_y_inv = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)

    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
    r_x_inv = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)

    r_roll = r_x_inv @ r_y_inv @ rot_ortho
    roll_rad = float(np.arctan2(r_roll[1, 0], r_roll[0, 0]))

    return (
        float(np.degrees(pitch_rad)),
        float(np.degrees(yaw_rad)),
        float(np.degrees(roll_rad)),
    )


def fuse_eye_closure(
    ear: float,
    ear_baseline: float,
    blink_left: float,
    blink_right: float,
    head_yaw_deg: float = 0.0,
    head_pitch_deg: float = 0.0,
    smile_score: float = 0.0,
    ear_closed_floor_ratio: float = 0.25,
    weight_frontal: float = 0.55,
    weight_turned: float = 0.80,
    turn_start_deg: float = 15.0,
    turn_full_deg: float = 35.0,
) -> float:
    """Fuse calibrated geometric EAR with ARKit eyeBlinkLeft/Right blendshapes.

    Returns closure in [0.0, 1.0], where >= 0.80 satisfies the P80 closure standard.
    As head turn or smiling/laughter increases, weight shifts toward ARKit blendshapes
    so 2D EAR foreshortening or cheek-squint narrowing does not trigger false alarms.
    """
    baseline = max(ear_baseline, 1e-4)
    ear_ratio = ear / baseline
    span = max(1.0 - ear_closed_floor_ratio, 1e-4)
    ear_closure = float(np.clip((1.0 - ear_ratio) / span, 0.0, 1.0))

    blend_closure = float(np.clip(0.5 * (blink_left + blink_right), 0.0, 1.0))

    turn_mag = max(abs(head_yaw_deg), abs(head_pitch_deg))
    if turn_mag <= turn_start_deg:
        turn_alpha = weight_frontal
    elif turn_mag >= turn_full_deg:
        turn_alpha = weight_turned
    else:
        frac = (turn_mag - turn_start_deg) / max(turn_full_deg - turn_start_deg, 1e-4)
        turn_alpha = weight_frontal + frac * (weight_turned - weight_frontal)

    # Smiling/laughter squints eyelids geometrically; rely more heavily on ARKit blink probabilities.
    smile_frac = float(np.clip((smile_score - 0.25) / 0.45, 0.0, 1.0))
    smile_alpha = weight_frontal + smile_frac * (max(weight_turned, 0.85) - weight_frontal)
    alpha = max(turn_alpha, smile_alpha)

    fused = (1.0 - alpha) * ear_closure + alpha * blend_closure
    return float(np.clip(fused, 0.0, 1.0))


def _iris_center(landmarks: Sequence[object], iris_indices: Sequence[int]) -> tuple[float, float]:
    xs = [float(landmarks[i].x) for i in iris_indices]
    ys = [float(landmarks[i].y) for i in iris_indices]
    return float(sum(xs) / len(xs)), float(sum(ys) / len(ys))


def compute_iris_gaze(
    landmarks: Sequence[object],
    blendshapes: Mapping[str, float] | None = None,
    *,
    yaw_offroad_thresh: float = 0.42,
    pitch_down_thresh: float = -0.32,
) -> tuple[float, float, str]:
    """Track the 10 dedicated iris landmarks (468..477) to estimate gaze vector & zone.

    Returns (gaze_x, gaze_y, gaze_zone) where:
      - gaze_x in [-1, 1]: negative = looking left in image, positive = looking right
      - gaze_y in [-1, 1]: negative = looking down (lap/phone), positive = looking up
    """
    if len(landmarks) < 478:
        return 0.0, 0.0, "ROAD_CENTER"

    def _eye_gaze(
        iris_indices: Sequence[int],
        outer_idx: int,
        inner_idx: int,
        top_idx: int,
        bot_idx: int,
    ) -> tuple[float, float]:
        ix, iy = _iris_center(landmarks, iris_indices)
        x_a, x_b = float(landmarks[outer_idx].x), float(landmarks[inner_idx].x)
        y_top, y_bot = float(landmarks[top_idx].y), float(landmarks[bot_idx].y)
        cx = 0.5 * (x_a + x_b)
        cy = 0.5 * (y_top + y_bot)
        half_w = max(abs(x_b - x_a) * 0.5, 1e-4)
        half_h = max(abs(y_bot - y_top) * 0.5, half_w * 0.32)
        gx = float(np.clip((ix - cx) / half_w, -1.0, 1.0))
        gy = float(np.clip((cy - iy) / half_h, -1.0, 1.0))
        return gx, gy

    gx_l, gy_l = _eye_gaze(LEFT_IRIS_INDICES, 33, 133, 159, 145)
    gx_r, gy_r = _eye_gaze(RIGHT_IRIS_INDICES, 362, 263, 386, 374)
    gaze_x = 0.5 * (gx_l + gx_r)
    gaze_y = 0.5 * (gy_l + gy_r)

    if blendshapes:
        look_down = 0.5 * (float(blendshapes.get("eyeLookDownLeft", 0.0)) + float(blendshapes.get("eyeLookDownRight", 0.0)))
        look_up = 0.5 * (float(blendshapes.get("eyeLookUpLeft", 0.0)) + float(blendshapes.get("eyeLookUpRight", 0.0)))
        if look_down > 0.0 or look_up > 0.0:
            bs_gy = float(np.clip(look_up - look_down, -1.0, 1.0))
            gaze_y = 0.65 * gaze_y + 0.35 * bs_gy

    if gaze_y < pitch_down_thresh:
        zone = "DOWN_LAP_PHONE"
    elif gaze_y > 0.38:
        zone = "UP_MIRROR"
    elif gaze_x < -yaw_offroad_thresh:
        zone = "LEFT_MIRROR_WINDOW"
    elif gaze_x > yaw_offroad_thresh:
        zone = "RIGHT_PASSENGER"
    else:
        zone = "ROAD_CENTER"

    return float(round(gaze_x, 3)), float(round(gaze_y, 3)), zone


def compute_hand_near_face(
    face_landmarks: Sequence[object] | None,
    hand_landmarks_list: Sequence[Sequence[object]] | None,
    *,
    margin: float = 0.08,
) -> tuple[bool, float]:
    """Check whether any detected hand/wrist/fingertips are within proximity of face/ear/chin."""
    if not face_landmarks or not hand_landmarks_list:
        return False, 1.0

    xs = [float(lm.x) for lm in face_landmarks[:468]]
    ys = [float(lm.y) for lm in face_landmarks[:468]]
    min_x, max_x = min(xs) - margin, max(xs) + margin
    min_y, max_y = min(ys) - margin * 0.5, max(ys) + margin * 1.25
    face_cx = 0.5 * (min(xs) + max(xs))
    face_cy = 0.5 * (min(ys) + max(ys))

    min_dist = 1.0
    near = False
    key_hand_indices = (0, 4, 8, 9, 12, 16)
    for hand in hand_landmarks_list:
        for idx in key_hand_indices:
            if idx >= len(hand):
                continue
            hx, hy = float(hand[idx].x), float(hand[idx].y)
            d = float(np.hypot(hx - face_cx, hy - face_cy))
            if d < min_dist:
                min_dist = d
            if min_x <= hx <= max_x and min_y <= hy <= max_y:
                near = True
    return near, float(round(min_dist, 3))


def fuse_yawn_score(mar: float, jaw_open: float) -> float:
    """Combine geometric MAR with ARKit jawOpen blendshape into [0.0, 1.0] yawn score."""
    mar_norm = float(np.clip((mar - 0.12) / 0.48, 0.0, 1.0))
    jaw_norm = float(np.clip(jaw_open, 0.0, 1.0))
    return float(np.clip(0.45 * mar_norm + 0.55 * jaw_norm, 0.0, 1.0))


def extract_facial_features(
    *,
    timestamp_ms: int,
    landmarks: Sequence[object] | None,
    blendshapes: Sequence[object] | Mapping[str, float] | None,
    transformation_matrix: np.ndarray | None,
    frame_width: int = 640,
    frame_height: int = 480,
    ear_baseline: float = 0.29,
    eye_visibility: float = 1.0,
    eye_occluded: bool = False,
    luminance_y: float = 128.0,
    low_light_active: bool = False,
    hand_landmarks_list: Sequence[Sequence[object]] | None = None,
    hand_face_proximity_margin: float = 0.08,
) -> FacialFeatures:
    """Build a complete FacialFeatures snapshot from a FaceLandmarkerResult entry."""
    if not landmarks or len(landmarks) < 468:
        return FacialFeatures(
            timestamp_ms=timestamp_ms,
            face_detected=False,
            ear_left=0.0,
            ear_right=0.0,
            ear=0.0,
            mar=0.0,
            eye_blink_left=0.0,
            eye_blink_right=0.0,
            jaw_open=0.0,
            eye_closure=0.0,
            yawn_score=0.0,
            raw_pitch=0.0,
            raw_yaw=0.0,
            raw_roll=0.0,
            eye_visibility=0.0,
            eye_occluded=False,
            luminance_y=luminance_y,
            low_light_active=low_light_active,
        )

    ear_left = compute_ear(landmarks, LEFT_EYE_INDICES, frame_width, frame_height)
    ear_right = compute_ear(landmarks, RIGHT_EYE_INDICES, frame_width, frame_height)
    ear = 0.5 * (ear_left + ear_right)
    mar = compute_mar(landmarks, MOUTH_HORIZONTAL_INDICES, MOUTH_VERTICAL_PAIRS, frame_width, frame_height)

    if isinstance(blendshapes, Mapping):
        bs = {str(k): float(v) for k, v in blendshapes.items()}
    else:
        bs = extract_blendshapes_dict(blendshapes)

    blink_left = float(bs.get("eyeBlinkLeft", 0.0))
    blink_right = float(bs.get("eyeBlinkRight", 0.0))
    jaw_open = float(bs.get("jawOpen", 0.0))
    smile_score = float(
        max(
            0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)),
            0.5 * (bs.get("cheekSquintLeft", 0.0) + bs.get("cheekSquintRight", 0.0)),
        )
    )

    if transformation_matrix is not None:
        raw_pitch, raw_yaw, raw_roll = extract_head_pose_from_matrix(transformation_matrix)
    else:
        raw_pitch, raw_yaw, raw_roll = 0.0, 0.0, 0.0

    eye_closure = fuse_eye_closure(
        ear=ear,
        ear_baseline=ear_baseline,
        blink_left=blink_left,
        blink_right=blink_right,
        head_yaw_deg=raw_yaw,
        head_pitch_deg=raw_pitch,
        smile_score=smile_score,
    )
    yawn_score = fuse_yawn_score(mar=mar, jaw_open=jaw_open)
    gaze_x, gaze_y, gaze_zone = compute_iris_gaze(landmarks, bs)
    hand_near_face, hand_dist = compute_hand_near_face(
        landmarks,
        hand_landmarks_list,
        margin=hand_face_proximity_margin,
    )

    return FacialFeatures(
        timestamp_ms=timestamp_ms,
        face_detected=True,
        ear_left=ear_left,
        ear_right=ear_right,
        ear=ear,
        mar=mar,
        eye_blink_left=blink_left,
        eye_blink_right=blink_right,
        jaw_open=jaw_open,
        eye_closure=eye_closure,
        yawn_score=yawn_score,
        raw_pitch=raw_pitch,
        raw_yaw=raw_yaw,
        raw_roll=raw_roll,
        eye_visibility=eye_visibility,
        eye_occluded=eye_occluded,
        luminance_y=luminance_y,
        low_light_active=low_light_active,
        smile_score=smile_score,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
        gaze_zone=gaze_zone,
        hand_near_face=hand_near_face,
        hand_face_distance=hand_dist,
    )
