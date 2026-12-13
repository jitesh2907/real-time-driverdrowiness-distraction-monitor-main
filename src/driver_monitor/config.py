"""Configuration constants and runtime settings for the driver monitor."""

from dataclasses import dataclass, field
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "face_landmarker.task"
DEFAULT_HAND_MODEL_PATH = ROOT_DIR / "models" / "hand_landmarker.task"
DEFAULT_DB_PATH = ROOT_DIR / "data" / "driver_monitor.db"


@dataclass(slots=True)
class MonitorConfig:
    """Central configuration for extraction, calibration, anomaly detection, and streaming."""

    # MediaPipe Tasks API & frame pipeline
    model_path: str = str(DEFAULT_MODEL_PATH)
    running_mode: str = "VIDEO"  # "VIDEO" or "LIVE_STREAM"
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30
    num_faces: int = 1
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # Low-light & night-driving adaptation
    enable_low_light_adaptation: bool = True
    low_light_luminance_threshold: float = 75.0
    low_light_clahe_clip_limit: float = 2.5
    low_light_gamma: float = 1.45

    # Sunglasses & eye occlusion handling
    eye_visibility_min_score: float = 0.50
    sunglasses_luminance_ratio_threshold: float = 0.45
    sunglasses_contrast_std_threshold: float = 14.0
    sunglasses_confirm_frames: int = 5

    # Personalized 3-second calibration + adaptive long-drive drift
    calibration_duration_sec: float = 3.0
    calibration_min_samples: int = 15
    default_ear_baseline: float = 0.29
    enable_adaptive_baseline: bool = True
    adaptive_pose_tau_sec: float = 90.0
    adaptive_ear_tau_sec: float = 120.0

    # Iris gaze-zone tracking & cognitive tunnel vision (highway hypnosis)
    gaze_yaw_offroad_threshold: float = 0.42
    gaze_pitch_down_threshold: float = -0.32
    tunnel_vision_min_window_sec: float = 20.0
    tunnel_vision_blink_rate_max: float = 4.0
    tunnel_vision_gaze_std_max: float = 0.045

    # Hand-near-face / phone distraction detection (gated HandLandmarker)
    hand_model_path: str = str(DEFAULT_HAND_MODEL_PATH)
    enable_hand_detection: bool = True
    hand_check_pitch_threshold_deg: float = -10.0
    hand_periodic_check_interval: int = 15
    hand_face_proximity_margin: float = 0.08
    hand_distraction_duration_sec: float = 1.5

    # Eye closure / Microsleep / PERCLOS
    p80_closure_threshold: float = 0.80
    microsleep_duration_sec: float = 1.5
    tier3_recovery_open_sec: float = 2.0
    normal_blink_max_sec: float = 0.40  # <= 400ms blinks excluded from PERCLOS
    perclos_window_sec: float = 60.0
    perclos_mild_threshold: float = 0.15
    perclos_high_threshold: float = 0.25

    # Yawn frequency tracker
    yawn_score_threshold: float = 0.50
    yawn_min_duration_sec: float = 2.5
    yawn_window_sec: float = 180.0
    yawn_fatigue_count: int = 3

    # Distraction & Head-Nod detector
    distraction_yaw_deg: float = 25.0
    distraction_pitch_down_deg: float = -20.0
    distraction_duration_sec: float = 2.5
    head_nod_drop_deg: float = 12.0
    head_nod_velocity_deg_per_sec: float = -35.0
    head_nod_window_sec: float = 1.6
    head_nod_cooldown_sec: float = 3.0

    # Backend streaming, persistence & safety alerts
    telemetry_hz: float = 10.0
    mjpeg_max_fps: float = 15.0
    enable_local_audio: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    db_path: str = str(DEFAULT_DB_PATH)
    rest_stop_alertness_threshold: float = 40.0

    # Geometry fusion weights
    ear_closed_floor_ratio: float = 0.25
    blendshape_weight_frontal: float = 0.55
    blendshape_weight_turned: float = 0.80
    head_turn_blend_start_deg: float = 15.0
    head_turn_blend_full_deg: float = 35.0

    # Landmark index sets (MediaPipe 478 canonical mesh)
    left_eye_indices: tuple[int, ...] = field(default=(33, 160, 158, 133, 153, 144))
    right_eye_indices: tuple[int, ...] = field(default=(362, 385, 387, 263, 373, 380))
    mouth_horizontal_indices: tuple[int, int] = (78, 308)
    mouth_vertical_pairs: tuple[tuple[int, int], ...] = (
        (81, 178),
        (13, 14),
        (311, 402),
    )
