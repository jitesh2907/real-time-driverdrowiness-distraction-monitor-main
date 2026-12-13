"""Personalized 3-second driver baseline calibration routine."""

from __future__ import annotations

from dataclasses import dataclass, field
import statistics

from .config import MonitorConfig
from .geometry import FacialFeatures


@dataclass(slots=True)
class CalibrationProfile:
    """Personalized baseline thresholds learned during neutral forward gaze."""

    ear_baseline: float
    pitch_0: float
    yaw_0: float
    roll_0: float
    sample_count: int
    is_default_fallback: bool = False


class DriverCalibrator:
    """Captures a 3-second neutral forward gaze baseline to personalize thresholds."""

    def __init__(self, config: MonitorConfig) -> None:
        self._config = config
        self._start_time_sec: float | None = None
        self._ear_samples: list[float] = []
        self._non_blink_ear_samples: list[float] = []
        self._pitch_samples: list[float] = []
        self._yaw_samples: list[float] = []
        self._roll_samples: list[float] = []
        self._profile: CalibrationProfile | None = None
        self._initial_ear_baseline: float = config.default_ear_baseline
        self._progress: float = 0.0

    @property
    def is_complete(self) -> bool:
        return self._profile is not None

    @property
    def progress(self) -> float:
        return 1.0 if self._profile is not None else self._progress

    @property
    def profile(self) -> CalibrationProfile:
        if self._profile is not None:
            return self._profile
        return CalibrationProfile(
            ear_baseline=self._config.default_ear_baseline,
            pitch_0=0.0,
            yaw_0=0.0,
            roll_0=0.0,
            sample_count=len(self._ear_samples),
            is_default_fallback=True,
        )

    def reset(self) -> None:
        """Restart the 3-second calibration window."""
        self._start_time_sec = None
        self._ear_samples.clear()
        self._non_blink_ear_samples.clear()
        self._pitch_samples.clear()
        self._yaw_samples.clear()
        self._roll_samples.clear()
        self._profile = None
        self._initial_ear_baseline = self._config.default_ear_baseline
        self._progress = 0.0

    def update(self, timestamp_sec: float, features: FacialFeatures) -> CalibrationProfile | None:
        """Feed one frame into the calibration routine; returns CalibrationProfile once complete."""
        if self._profile is not None:
            return self._profile

        if self._start_time_sec is None:
            self._start_time_sec = timestamp_sec

        elapsed = max(0.0, timestamp_sec - self._start_time_sec)
        duration = max(self._config.calibration_duration_sec, 0.1)
        self._progress = min(1.0, elapsed / duration)

        if features.face_detected and features.ear > 0.05:
            self._ear_samples.append(features.ear)
            if features.eye_blink_left < 0.40 and features.eye_blink_right < 0.40:
                self._non_blink_ear_samples.append(features.ear)
            self._pitch_samples.append(features.raw_pitch)
            self._yaw_samples.append(features.raw_yaw)
            self._roll_samples.append(features.raw_roll)

        if elapsed >= duration:
            self._finalize()
            return self._profile
        return None

    def _finalize(self) -> None:
        min_samples = self._config.calibration_min_samples
        if len(self._ear_samples) < min_samples:
            self._initial_ear_baseline = self._config.default_ear_baseline
            self._profile = CalibrationProfile(
                ear_baseline=self._config.default_ear_baseline,
                pitch_0=statistics.median(self._pitch_samples) if self._pitch_samples else 0.0,
                yaw_0=statistics.median(self._yaw_samples) if self._yaw_samples else 0.0,
                roll_0=statistics.median(self._roll_samples) if self._roll_samples else 0.0,
                sample_count=len(self._ear_samples),
                is_default_fallback=True,
            )
            self._progress = 1.0
            return

        if len(self._non_blink_ear_samples) >= max(5, min_samples // 2):
            ear_pool = self._non_blink_ear_samples
        else:
            # Keep upper 65% of EAR samples to reject transient blinks during calibration.
            sorted_ears = sorted(self._ear_samples)
            cut = int(len(sorted_ears) * 0.35)
            ear_pool = sorted_ears[cut:] or sorted_ears

        ear_baseline = float(min(0.48, max(0.15, statistics.median(ear_pool))))
        self._initial_ear_baseline = ear_baseline
        self._profile = CalibrationProfile(
            ear_baseline=ear_baseline,
            pitch_0=float(statistics.median(self._pitch_samples)),
            yaw_0=float(statistics.median(self._yaw_samples)),
            roll_0=float(statistics.median(self._roll_samples)),
            sample_count=len(self._ear_samples),
            is_default_fallback=False,
        )
        self._progress = 1.0

    def adapt_baseline(
        self,
        dt: float,
        features: FacialFeatures,
        *,
        is_normal_state: bool,
        limited_eye_visibility: bool,
    ) -> None:
        """Slowly adapt resting eye openness and posture offsets over long drives."""
        if (
            self._profile is None
            or not self._config.enable_adaptive_baseline
            or not features.face_detected
            or not is_normal_state
            or dt <= 0.0
        ):
            return

        rel_pitch = features.raw_pitch - self._profile.pitch_0
        rel_yaw = features.raw_yaw - self._profile.yaw_0
        if abs(rel_pitch) > 10.0 or abs(rel_yaw) > 12.0:
            return

        alpha_pose = min(0.02, dt / max(self._config.adaptive_pose_tau_sec, 10.0))
        self._profile.pitch_0 += alpha_pose * (features.raw_pitch - self._profile.pitch_0)
        self._profile.yaw_0 += alpha_pose * (features.raw_yaw - self._profile.yaw_0)
        self._profile.roll_0 += alpha_pose * (features.raw_roll - self._profile.roll_0)

        if (
            not limited_eye_visibility
            and features.eye_blink_left < 0.25
            and features.eye_blink_right < 0.25
            and features.smile_score < 0.30
            and features.ear > 0.12
        ):
            alpha_ear = min(0.015, dt / max(self._config.adaptive_ear_tau_sec, 10.0))
            updated = self._profile.ear_baseline + alpha_ear * (features.ear - self._profile.ear_baseline)
            lo = max(0.15, 0.75 * self._initial_ear_baseline)
            hi = min(0.48, 1.25 * self._initial_ear_baseline)
            self._profile.ear_baseline = float(min(hi, max(lo, updated)))

    def apply_pose_offset(self, raw_pitch: float, raw_yaw: float, raw_roll: float) -> tuple[float, float, float]:
        """Subtract neutral head-pose baseline offsets."""
        prof = self.profile
        return (
            raw_pitch - prof.pitch_0,
            raw_yaw - prof.yaw_0,
            raw_roll - prof.roll_0,
        )
