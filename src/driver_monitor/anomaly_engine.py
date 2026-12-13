"""Multi-window temporal anomaly & fatigue scoring state machine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

from .calibration import CalibrationProfile, DriverCalibrator
from .config import MonitorConfig
from .geometry import FacialFeatures, fuse_eye_closure


@dataclass(slots=True)
class _ClosureInterval:
    end_sec: float
    dt: float
    is_closed: bool
    episode_id: int


@dataclass(frozen=True, slots=True)
class AnomalySnapshot:
    """Unified biometric telemetry & state machine output."""

    timestamp_sec: float
    calibrating: bool
    calibration_progress: float
    ear_baseline: float
    ear: float
    mar: float
    eye_closure: float
    jaw_open: float
    yawn_score: float
    head_pitch: float
    head_yaw: float
    head_roll: float
    perclos: float
    blink_rate: float
    yawn_count_3m: int
    distraction_streak_sec: float
    closed_streak_sec: float
    head_nod_detected: bool
    alertness_score: float
    state: str  # CALIBRATING | NORMAL | MILD_FATIGUE | DISTRACTED | MICROSLEEP_CRITICAL
    alert_tier: int  # 0 | 1 | 2 | 3
    active_alert: str
    voice_prompt: str | None
    limited_eye_visibility: bool = False
    eye_visibility: float = 1.0
    low_light_active: bool = False
    luminance_y: float = 128.0
    rest_stop_recommended: bool = False
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    gaze_zone: str = "ROAD_CENTER"
    tunnel_vision_detected: bool = False
    gaze_dispersion: float = 0.0
    hand_near_face: bool = False
    phone_distraction_detected: bool = False
    pitch_velocity: float = 0.0
    smile_score: float = 0.0
    raw_classic_ear_closure: float = 0.0
    raw_classic_perclos: float = 0.0
    raw_classic_alertness_score: float = 100.0


class AnomalyEngine:
    """Stateful sliding-window engine for microsleep, PERCLOS, yawns, distraction, and head-nods."""

    def __init__(self, config: MonitorConfig) -> None:
        self._config = config
        self._calibrator = DriverCalibrator(config)

        self._first_ts: float | None = None
        self._last_ts: float | None = None

        # Eye closure / microsleep / Tier 3 recovery hysteresis
        self._closed_streak_sec: float = 0.0
        self._open_recovery_streak_sec: float = 0.0
        self._tier3_active: bool = False
        self._current_episode_id: int = 0
        self._episode_start_sec: float | None = None
        self._in_closed_episode: bool = False
        self._confirmed_non_blink_episodes: set[int] = set()
        self._closure_history: deque[_ClosureInterval] = deque()
        self._blink_timestamps: deque[float] = deque()

        # Yawn tracking (3-minute rolling window)
        self._yawn_streak_sec: float = 0.0
        self._yawn_counted_for_episode: bool = False
        self._yawn_timestamps: deque[float] = deque()

        # Distraction & Head-nod tracking
        self._distraction_streak_sec: float = 0.0
        self._pitch_history: deque[tuple[float, float]] = deque()
        self._last_head_nod_ts: float = -1e9
        self._head_nod_active_until: float = -1e9

        # Sunglasses / eye occlusion hysteresis
        self._occluded_streak_frames: int = 0
        self._visible_streak_frames: int = 0
        self._limited_eye_visibility: bool = False

        # Iris gaze, cognitive tunnel vision & hand/phone distraction tracking
        self._gaze_history: deque[tuple[float, float, float]] = deque()
        self._hand_near_streak_sec: float = 0.0
        self._last_pitch_for_vel: float | None = None
        self._pitch_velocity: float = 0.0
        self._classic_closure_history: deque[tuple[float, float, bool]] = deque()

    @property
    def calibrator(self) -> DriverCalibrator:
        return self._calibrator

    @property
    def ear_baseline(self) -> float:
        return self._calibrator.profile.ear_baseline

    def recalibrate(self) -> None:
        """Trigger a fresh 3-second baseline calibration and clear transient alert streaks."""
        self._calibrator.reset()
        self._closed_streak_sec = 0.0
        self._open_recovery_streak_sec = 0.0
        self._tier3_active = False
        self._distraction_streak_sec = 0.0
        self._yawn_streak_sec = 0.0
        self._yawn_counted_for_episode = False
        self._pitch_history.clear()
        self._occluded_streak_frames = 0
        self._visible_streak_frames = 0
        self._limited_eye_visibility = False
        self._gaze_history.clear()
        self._hand_near_streak_sec = 0.0
        self._last_pitch_for_vel = None
        self._pitch_velocity = 0.0
        self._classic_closure_history.clear()

    def update(self, timestamp_sec: float, features: FacialFeatures) -> AnomalySnapshot:
        """Advance the temporal state machine by one frame at timestamp_sec."""
        if self._first_ts is None:
            self._first_ts = timestamp_sec
        if self._last_ts is None:
            dt = 0.0
        else:
            dt = max(0.0, min(0.5, timestamp_sec - self._last_ts))
        self._last_ts = timestamp_sec

        # 1. Calibration phase (first 3.0s)
        was_complete = self._calibrator.is_complete
        self._calibrator.update(timestamp_sec, features)
        profile: CalibrationProfile = self._calibrator.profile

        pitch, yaw, roll = self._calibrator.apply_pose_offset(
            features.raw_pitch,
            features.raw_yaw,
            features.raw_roll,
        )

        # Update sunglasses / limited eye visibility state
        if features.face_detected:
            is_frame_occluded = features.eye_occluded or (
                features.eye_visibility < self._config.eye_visibility_min_score
            )
            if is_frame_occluded:
                self._occluded_streak_frames += 1
                self._visible_streak_frames = 0
                if (
                    features.eye_visibility < self._config.eye_visibility_min_score
                    or self._occluded_streak_frames >= self._config.sunglasses_confirm_frames
                ):
                    self._limited_eye_visibility = True
            else:
                self._visible_streak_frames += 1
                self._occluded_streak_frames = 0
                if self._visible_streak_frames >= self._config.sunglasses_confirm_frames:
                    self._limited_eye_visibility = False

        # Raw classic geometric EAR closure (without blendshapes, head-turn compensation, or smile attenuation)
        if features.face_detected:
            span = max(1.0 - self._config.ear_closed_floor_ratio, 1e-4)
            raw_classic_ear_closure = float(
                min(1.0, max(0.0, (1.0 - features.ear / max(profile.ear_baseline, 1e-4)) / span))
            )
        else:
            raw_classic_ear_closure = 0.0

        # Recompute fused eye closure using personalized EAR_baseline, pose & smile fusion
        if features.face_detected and not self._limited_eye_visibility:
            eye_closure = fuse_eye_closure(
                ear=features.ear,
                ear_baseline=profile.ear_baseline,
                blink_left=features.eye_blink_left,
                blink_right=features.eye_blink_right,
                head_yaw_deg=yaw,
                head_pitch_deg=pitch,
                smile_score=features.smile_score,
                ear_closed_floor_ratio=self._config.ear_closed_floor_ratio,
                weight_frontal=self._config.blendshape_weight_frontal,
                weight_turned=self._config.blendshape_weight_turned,
                turn_start_deg=self._config.head_turn_blend_start_deg,
                turn_full_deg=self._config.head_turn_blend_full_deg,
            )
        else:
            eye_closure = 0.0

        if not self._calibrator.is_complete:
            return AnomalySnapshot(
                timestamp_sec=timestamp_sec,
                calibrating=True,
                calibration_progress=self._calibrator.progress,
                ear_baseline=profile.ear_baseline,
                ear=features.ear,
                mar=features.mar,
                eye_closure=eye_closure,
                jaw_open=features.jaw_open,
                yawn_score=features.yawn_score,
                head_pitch=pitch,
                head_yaw=yaw,
                head_roll=roll,
                perclos=0.0,
                blink_rate=0.0,
                yawn_count_3m=0,
                distraction_streak_sec=0.0,
                closed_streak_sec=0.0,
                head_nod_detected=False,
                alertness_score=100.0,
                state="CALIBRATING",
                alert_tier=0,
                active_alert="CALIBRATING",
                voice_prompt=None,
                limited_eye_visibility=self._limited_eye_visibility,
                eye_visibility=features.eye_visibility,
                low_light_active=features.low_light_active,
                luminance_y=features.luminance_y,
                rest_stop_recommended=False,
            )

        if not was_complete and self._calibrator.is_complete:
            # Reset window start right when calibration completes so calibration blinks don't pollute PERCLOS.
            self._first_ts = timestamp_sec

        # Eye closure, Microsleep (> 1.5s P80), PERCLOS (60s), and Blink Rate
        # When eye visibility is limited (e.g. polarized sunglasses), degrade eye-closure weight
        # to zero and rely on head-nodding pitch kinematics, yawns, and visual distraction.
        is_closed = (
            features.face_detected
            and not self._limited_eye_visibility
            and (eye_closure >= self._config.p80_closure_threshold)
        )

        if is_closed:
            if not self._in_closed_episode:
                self._in_closed_episode = True
                self._current_episode_id += 1
                self._episode_start_sec = timestamp_sec - dt
            self._closed_streak_sec += dt
            self._open_recovery_streak_sec = 0.0

            if self._closed_streak_sec > self._config.normal_blink_max_sec + 1e-6:
                self._confirmed_non_blink_episodes.add(self._current_episode_id)

            if self._closed_streak_sec > self._config.microsleep_duration_sec:
                self._tier3_active = True
        else:
            if self._in_closed_episode:
                ep_duration = self._closed_streak_sec
                if 0.04 <= ep_duration <= self._config.normal_blink_max_sec + 1e-6:
                    self._blink_timestamps.append(timestamp_sec)
                self._in_closed_episode = False
                self._episode_start_sec = None

            self._closed_streak_sec = 0.0
            if self._tier3_active:
                if features.face_detected:
                    self._open_recovery_streak_sec += dt
                    if self._open_recovery_streak_sec >= self._config.tier3_recovery_open_sec:
                        self._tier3_active = False
                        self._open_recovery_streak_sec = 0.0
                else:
                    self._open_recovery_streak_sec = 0.0

        if dt > 0.0:
            ep_id = self._current_episode_id if is_closed else 0
            self._closure_history.append(
                _ClosureInterval(end_sec=timestamp_sec, dt=dt, is_closed=is_closed, episode_id=ep_id)
            )

        perclos_cutoff = timestamp_sec - self._config.perclos_window_sec
        while self._closure_history and self._closure_history[0].end_sec < perclos_cutoff:
            self._closure_history.popleft()
        while self._blink_timestamps and self._blink_timestamps[0] < perclos_cutoff:
            self._blink_timestamps.popleft()

        non_blink_closed_time = sum(
            item.dt
            for item in self._closure_history
            if item.is_closed and item.episode_id in self._confirmed_non_blink_episodes
        )
        observed_span = max(0.0, timestamp_sec - (self._first_ts or timestamp_sec))
        # Use at least a 10s denominator floor during initial ramp-up to prevent false PERCLOS spikes.
        perclos_denom = min(self._config.perclos_window_sec, max(observed_span, 10.0))
        perclos = float(min(1.0, max(0.0, non_blink_closed_time / perclos_denom)))

        blink_window_minutes = min(self._config.perclos_window_sec, max(observed_span, 10.0)) / 60.0
        blink_rate = float(len(self._blink_timestamps) / blink_window_minutes)

        # Raw classic PERCLOS (rolling 60s window of geometric EAR >= P80 without blink exclusion or blendshapes)
        raw_classic_closed = features.face_detected and (
            raw_classic_ear_closure >= self._config.p80_closure_threshold
        )
        if dt > 0.0:
            self._classic_closure_history.append((timestamp_sec, dt, raw_classic_closed))
        while self._classic_closure_history and self._classic_closure_history[0][0] < perclos_cutoff:
            self._classic_closure_history.popleft()
        classic_closed_time = sum(item_dt for _, item_dt, closed in self._classic_closure_history if closed)
        raw_classic_perclos = float(min(1.0, max(0.0, classic_closed_time / perclos_denom)))
        raw_classic_alertness = float(
            round(
                min(
                    100.0,
                    max(
                        0.0,
                        100.0
                        - min(60.0, (raw_classic_perclos / 0.30) * 60.0)
                        - (20.0 if raw_classic_closed else 0.0)
                        - (12.0 if features.face_detected and features.mar >= 0.45 else 0.0),
                    ),
                ),
                1,
            )
        )

        # 3. Yawn frequency tracker (rolling 3-minute window, > 2.5s genuine yawn)
        is_yawning = features.face_detected and (
            features.yawn_score >= self._config.yawn_score_threshold or features.jaw_open >= 0.52
        )
        if is_yawning:
            self._yawn_streak_sec += dt
            if (
                not self._yawn_counted_for_episode
                and self._yawn_streak_sec > self._config.yawn_min_duration_sec
            ):
                self._yawn_timestamps.append(timestamp_sec)
                self._yawn_counted_for_episode = True
        else:
            self._yawn_streak_sec = 0.0
            self._yawn_counted_for_episode = False

        yawn_cutoff = timestamp_sec - self._config.yawn_window_sec
        while self._yawn_timestamps and self._yawn_timestamps[0] < yawn_cutoff:
            self._yawn_timestamps.popleft()
        yawn_count_3m = len(self._yawn_timestamps)

        # 4. Distraction (Head Pose OR Iris Gaze-Zone, 2.5s), Hand/Phone Proximity, Tunnel Vision & Head-Nod
        is_head_away = features.face_detected and (
            abs(yaw) > self._config.distraction_yaw_deg
            or pitch < self._config.distraction_pitch_down_deg
        )
        is_gaze_offroad = (
            features.face_detected
            and not self._limited_eye_visibility
            and (
                features.gaze_zone != "ROAD_CENTER"
                or abs(features.gaze_x) > self._config.gaze_yaw_offroad_threshold
                or features.gaze_y < self._config.gaze_pitch_down_threshold
            )
        )
        is_looking_away = is_head_away or is_gaze_offroad
        if is_looking_away:
            self._distraction_streak_sec += dt
        else:
            self._distraction_streak_sec = 0.0
        is_distracted = self._distraction_streak_sec > self._config.distraction_duration_sec

        # Hand-near-face / active phone distraction
        if features.face_detected and features.hand_near_face:
            self._hand_near_streak_sec += dt
        else:
            self._hand_near_streak_sec = 0.0
        phone_distraction_detected = (
            self._hand_near_streak_sec >= self._config.hand_distraction_duration_sec
        )

        # Cognitive load / highway hypnosis (stare + abnormally low blink rate < 4/min)
        if features.face_detected and not is_closed and not self._limited_eye_visibility:
            self._gaze_history.append((timestamp_sec, features.gaze_x, features.gaze_y))
        gaze_cutoff = timestamp_sec - self._config.tunnel_vision_min_window_sec
        while self._gaze_history and self._gaze_history[0][0] < gaze_cutoff:
            self._gaze_history.popleft()

        gaze_dispersion = self._compute_gaze_dispersion()
        tunnel_vision_detected = (
            observed_span >= self._config.tunnel_vision_min_window_sec
            and not self._limited_eye_visibility
            and len(self._gaze_history) >= 15
            and blink_rate < self._config.tunnel_vision_blink_rate_max
            and gaze_dispersion < self._config.tunnel_vision_gaze_std_max
        )

        # Pitch velocity & head-nodding oscillation detector
        if features.face_detected and dt > 1e-4 and self._last_pitch_for_vel is not None:
            inst_vel = (pitch - self._last_pitch_for_vel) / dt
            self._pitch_velocity = 0.5 * self._pitch_velocity + 0.5 * inst_vel
        elif not features.face_detected:
            self._pitch_velocity = 0.0
        if features.face_detected:
            self._last_pitch_for_vel = pitch

        head_nod_detected = self._update_head_nod(timestamp_sec, pitch, features.face_detected)

        # 5. Unified Alertness Score (0-100) & Discrete Event State + Escalating Tiers
        alertness_score = self._compute_alertness_score(
            perclos=perclos,
            yawn_count_3m=yawn_count_3m,
            is_distracted=is_distracted,
            distraction_streak_sec=self._distraction_streak_sec,
            head_nod_detected=head_nod_detected,
            phone_distraction_detected=phone_distraction_detected,
            tunnel_vision_detected=tunnel_vision_detected,
            tier3_active=self._tier3_active,
        )

        state, alert_tier, active_alert, voice_prompt = self._classify_state_and_alert(
            perclos=perclos,
            yawn_count_3m=yawn_count_3m,
            is_yawning_active=is_yawning and self._yawn_streak_sec > self._config.yawn_min_duration_sec,
            is_distracted=is_distracted,
            is_gaze_only_distracted=is_distracted and not is_head_away and is_gaze_offroad,
            phone_distraction_detected=phone_distraction_detected,
            tunnel_vision_detected=tunnel_vision_detected,
            head_nod_detected=head_nod_detected,
            tier3_active=self._tier3_active,
            limited_eye_visibility=self._limited_eye_visibility,
        )

        # 6. Slow adaptive baseline drift during steady, alert forward driving
        self._calibrator.adapt_baseline(
            dt,
            features,
            is_normal_state=(state == "NORMAL" and not is_looking_away and not is_yawning),
            limited_eye_visibility=self._limited_eye_visibility,
        )

        return AnomalySnapshot(
            timestamp_sec=timestamp_sec,
            calibrating=False,
            calibration_progress=1.0,
            ear_baseline=profile.ear_baseline,
            ear=features.ear,
            mar=features.mar,
            eye_closure=eye_closure,
            jaw_open=features.jaw_open,
            yawn_score=features.yawn_score,
            head_pitch=pitch,
            head_yaw=yaw,
            head_roll=roll,
            perclos=perclos,
            blink_rate=blink_rate,
            yawn_count_3m=yawn_count_3m,
            distraction_streak_sec=self._distraction_streak_sec,
            closed_streak_sec=self._closed_streak_sec,
            head_nod_detected=head_nod_detected,
            alertness_score=alertness_score,
            state=state,
            alert_tier=alert_tier,
            active_alert=active_alert,
            voice_prompt=voice_prompt,
            limited_eye_visibility=self._limited_eye_visibility,
            eye_visibility=features.eye_visibility,
            low_light_active=features.low_light_active,
            luminance_y=features.luminance_y,
            rest_stop_recommended=alertness_score < self._config.rest_stop_alertness_threshold,
            gaze_x=features.gaze_x,
            gaze_y=features.gaze_y,
            gaze_zone=features.gaze_zone,
            tunnel_vision_detected=tunnel_vision_detected,
            gaze_dispersion=round(gaze_dispersion, 4),
            hand_near_face=features.hand_near_face,
            phone_distraction_detected=phone_distraction_detected,
            pitch_velocity=round(self._pitch_velocity, 2),
            smile_score=round(features.smile_score, 3),
            raw_classic_ear_closure=round(raw_classic_ear_closure, 3),
            raw_classic_perclos=round(raw_classic_perclos, 4),
            raw_classic_alertness_score=raw_classic_alertness,
        )

    def _compute_gaze_dispersion(self) -> float:
        if len(self._gaze_history) < 2:
            return 0.0
        gxs = [g[1] for g in self._gaze_history]
        gys = [g[2] for g in self._gaze_history]
        mx = sum(gxs) / len(gxs)
        my = sum(gys) / len(gys)
        vx = sum((x - mx) ** 2 for x in gxs) / len(gxs)
        vy = sum((y - my) ** 2 for y in gys) / len(gys)
        return float(math.sqrt(vx + vy))

    def _update_head_nod(self, timestamp_sec: float, pitch: float, face_detected: bool) -> bool:
        if face_detected:
            self._pitch_history.append((timestamp_sec, pitch))
        nod_cutoff = timestamp_sec - self._config.head_nod_window_sec
        while self._pitch_history and self._pitch_history[0][0] < nod_cutoff:
            self._pitch_history.popleft()

        if len(self._pitch_history) >= 4 and (timestamp_sec - self._last_head_nod_ts) >= self._config.head_nod_cooldown_sec:
            pts = list(self._pitch_history)
            n = len(pts)
            detected = False
            for j in range(1, n - 1):
                tj, pj = pts[j]
                prior = [pts[i] for i in range(j) if (tj - pts[i][0]) <= 0.9]
                if not prior:
                    continue
                peak_before = max(p for _, p in prior)
                drop = peak_before - pj
                dt_drop = max(1e-3, tj - prior[0][0])
                drop_vel = (pj - prior[0][1]) / dt_drop
                if drop < self._config.head_nod_drop_deg and drop_vel > self._config.head_nod_velocity_deg_per_sec:
                    continue
                if drop < 0.65 * self._config.head_nod_drop_deg:
                    continue
                recovery_after = max(pts[k][1] for k in range(j + 1, n))
                if (recovery_after - pj) >= 0.5 * self._config.head_nod_drop_deg:
                    detected = True
                    break
            if detected:
                self._last_head_nod_ts = timestamp_sec
                self._head_nod_active_until = timestamp_sec + self._config.head_nod_cooldown_sec
                self._pitch_history.clear()

        return timestamp_sec <= self._head_nod_active_until

    def _compute_alertness_score(
        self,
        *,
        perclos: float,
        yawn_count_3m: int,
        is_distracted: bool,
        distraction_streak_sec: float,
        head_nod_detected: bool,
        phone_distraction_detected: bool,
        tunnel_vision_detected: bool,
        tier3_active: bool,
    ) -> float:
        score = 100.0
        if not self._limited_eye_visibility:
            score -= min(50.0, (perclos / 0.30) * 50.0)
            score -= min(20.0, yawn_count_3m * 6.5)
        else:
            # Shift scoring priority to yawns and head-nod pitch kinematics when eyes are occluded.
            score -= min(35.0, yawn_count_3m * 11.5)
        if is_distracted:
            score -= 20.0
        elif distraction_streak_sec > 0.5:
            score -= min(10.0, (distraction_streak_sec / self._config.distraction_duration_sec) * 8.0)
        if phone_distraction_detected:
            score -= 22.0
        if tunnel_vision_detected:
            score -= 12.0
        if head_nod_detected:
            score -= 25.0 if self._limited_eye_visibility else 15.0
        if tier3_active:
            score = min(score, 15.0)
        return float(round(min(100.0, max(0.0, score)), 1))

    def _classify_state_and_alert(
        self,
        *,
        perclos: float,
        yawn_count_3m: int,
        is_yawning_active: bool,
        is_distracted: bool,
        is_gaze_only_distracted: bool,
        phone_distraction_detected: bool,
        tunnel_vision_detected: bool,
        head_nod_detected: bool,
        tier3_active: bool,
        limited_eye_visibility: bool = False,
    ) -> tuple[str, int, str, str | None]:
        # Tier 3: Microsleep critical (latched until eyes stay open for 2 full seconds)
        if tier3_active:
            return (
                "MICROSLEEP_CRITICAL",
                3,
                "MICROSLEEP_CRITICAL",
                "Critical alert: Wake up immediately!",
            )

        # Tier 2: Phone/hand distraction, visual/gaze distraction, head-nodding, high PERCLOS, or >= 3 yawns
        if phone_distraction_detected:
            return (
                "DISTRACTED",
                2,
                "PHONE_HAND_DISTRACTION",
                "Put the phone away, eyes on the road",
            )
        if is_distracted:
            return (
                "DISTRACTED",
                2,
                "GAZE_OFF_ROAD_DISTRACTION" if is_gaze_only_distracted else "DISTRACTION_EYES_OFF_ROAD",
                "Eyes on the road",
            )
        if head_nod_detected:
            return (
                "MILD_FATIGUE",
                2,
                "HEAD_NOD_DETECTED",
                "Fatigue detected, consider a break",
            )
        if not limited_eye_visibility and perclos >= self._config.perclos_high_threshold:
            return (
                "MILD_FATIGUE",
                2,
                "HIGH_RISK_PERCLOS",
                "Fatigue detected, consider a break",
            )
        if yawn_count_3m >= self._config.yawn_fatigue_count:
            return (
                "MILD_FATIGUE",
                2,
                "YAWN_FATIGUE_ALERT",
                "Fatigue detected, consider a break",
            )

        # Tier 1: Mild fatigue, cognitive tunnel vision, or early yawning (1-2 yawns)
        if not limited_eye_visibility and perclos >= self._config.perclos_mild_threshold:
            return ("MILD_FATIGUE", 1, "MILD_FATIGUE_PERCLOS", None)
        if tunnel_vision_detected:
            return ("MILD_FATIGUE", 1, "COGNITIVE_TUNNEL_VISION", None)
        if yawn_count_3m >= 1 or is_yawning_active:
            return ("MILD_FATIGUE", 1, "EARLY_YAWNING", None)

        if limited_eye_visibility:
            return ("NORMAL", 0, "LIMITED_EYE_VISIBILITY", None)

        return ("NORMAL", 0, "NONE", None)
