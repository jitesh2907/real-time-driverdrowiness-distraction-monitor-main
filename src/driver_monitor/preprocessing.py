"""Low-light night-driving image enhancement and sunglasses/eye-occlusion checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .geometry import LEFT_EYE_INDICES, RIGHT_EYE_INDICES


@dataclass(frozen=True, slots=True)
class LowLightStatus:
    """Measured frame luminance and whether night-driving enhancement was applied."""

    luminance_y: float
    enhanced_luminance_y: float
    low_light_active: bool


class LowLightAdapter:
    """Monitors Y-channel luminance in YUV space and applies gamma + CLAHE in low light."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        luminance_threshold: float = 75.0,
        clahe_clip_limit: float = 2.5,
        gamma: float = 1.45,
    ) -> None:
        self._enabled = enabled
        self._threshold = luminance_threshold
        self._gamma = max(gamma, 1.0)
        self._clahe = cv2.createCLAHE(clipLimit=max(clahe_clip_limit, 0.5), tileGridSize=(8, 8))
        inv_gamma = 1.0 / self._gamma
        self._gamma_lut = np.array(
            [min(255, int(round(((i / 255.0) ** inv_gamma) * 255.0))) for i in range(256)],
            dtype=np.uint8,
        )

    def adapt(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, LowLightStatus]:
        """Return possibly enhanced BGR frame along with luminance telemetry."""
        yuv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YUV)
        y_channel = yuv[:, :, 0]
        mean_y = float(y_channel.mean())

        if not self._enabled or mean_y >= self._threshold:
            return frame_bgr, LowLightStatus(
                luminance_y=mean_y,
                enhanced_luminance_y=mean_y,
                low_light_active=False,
            )

        y_boosted = cv2.LUT(y_channel, self._gamma_lut)
        y_clahe = self._clahe.apply(y_boosted)
        yuv[:, :, 0] = y_clahe
        enhanced_bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        enhanced_mean_y = float(y_clahe.mean())

        return enhanced_bgr, LowLightStatus(
            luminance_y=mean_y,
            enhanced_luminance_y=enhanced_mean_y,
            low_light_active=True,
        )


def _sample_eye_patch_stats(
    gray: np.ndarray,
    landmarks: Sequence[object],
    indices: Sequence[int],
) -> tuple[float, float] | None:
    h, w = gray.shape[:2]
    xs = [float(landmarks[i].x) * w for i in indices]
    ys = [float(landmarks[i].y) * h for i in indices]
    pad_x = max(4.0, 0.25 * (max(xs) - min(xs)))
    pad_y = max(4.0, 0.60 * (max(ys) - min(ys)))
    x1 = max(0, int(min(xs) - pad_x))
    x2 = min(w, int(max(xs) + pad_x))
    y1 = max(0, int(min(ys) - pad_y))
    y2 = min(h, int(max(ys) + pad_y))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    patch = gray[y1:y2, x1:x2]
    return float(patch.mean()), float(patch.std())


def assess_eye_visibility(
    frame_bgr: np.ndarray | None,
    landmarks: Sequence[object] | None,
    *,
    min_visibility_score: float = 0.50,
    luminance_ratio_threshold: float = 0.45,
    contrast_std_threshold: float = 14.0,
) -> tuple[float, bool]:
    """Assess eye/iris visibility to detect sunglasses or severe ocular occlusion.

    Combines explicit MediaPipe landmark visibility/presence scores (when provided) with
    an image-patch luminance and contrast check comparing eye regions to cheek skin.
    Returns (eye_visibility_score in [0, 1], is_occluded).
    """
    if not landmarks or len(landmarks) < 468:
        return 0.0, False

    eye_indices = list(LEFT_EYE_INDICES) + list(RIGHT_EYE_INDICES)
    if len(landmarks) >= 478:
        eye_indices.extend([468, 473])

    vis_scores: list[float] = []
    for idx in eye_indices:
        lm = landmarks[idx]
        v = getattr(lm, "visibility", None)
        p = getattr(lm, "presence", None)
        if v is not None:
            vis_scores.append(float(v))
        if p is not None:
            vis_scores.append(float(p))

    if vis_scores:
        mean_vis = float(sum(vis_scores) / len(vis_scores))
        if mean_vis < min_visibility_score:
            return max(0.0, min(1.0, mean_vis)), True

    if frame_bgr is None:
        return 1.0, False

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    left_stats = _sample_eye_patch_stats(gray, landmarks, LEFT_EYE_INDICES)
    right_stats = _sample_eye_patch_stats(gray, landmarks, RIGHT_EYE_INDICES)
    if left_stats is None or right_stats is None:
        return 1.0, False

    eye_mean = 0.5 * (left_stats[0] + right_stats[0])
    eye_std = 0.5 * (left_stats[1] + right_stats[1])

    # Cheek reference landmarks (50 = left cheek, 280 = right cheek, 10 = forehead)
    h, w = gray.shape[:2]
    ref_vals: list[float] = []
    for ref_idx in (50, 280, 10):
        rx = int(np.clip(float(landmarks[ref_idx].x) * w, 4, w - 5))
        ry = int(np.clip(float(landmarks[ref_idx].y) * h, 4, h - 5))
        ref_vals.append(float(gray[ry - 4 : ry + 4, rx - 4 : rx + 4].mean()))
    skin_mean = max(1.0, float(sum(ref_vals) / len(ref_vals)))

    lum_ratio = eye_mean / skin_mean
    if skin_mean >= 35.0 and lum_ratio < luminance_ratio_threshold and eye_std < contrast_std_threshold:
        score = float(np.clip(lum_ratio / luminance_ratio_threshold, 0.0, 0.49))
        return score, True

    return 1.0, False
