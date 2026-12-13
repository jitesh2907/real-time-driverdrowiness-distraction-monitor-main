from __future__ import annotations

from pathlib import Path

from driver_monitor.anomaly_engine import AnomalySnapshot
from driver_monitor.storage import SessionStore


def _snap(
    t_sec: float,
    *,
    alertness: float = 95.0,
    perclos: float = 0.02,
    state: str = "NORMAL",
    tier: int = 0,
    active_alert: str = "NONE",
    yawn_count: int = 0,
    head_nod: bool = False,
    yaw: float = 0.0,
    pitch: float = 0.0,
) -> AnomalySnapshot:
    return AnomalySnapshot(
        timestamp_sec=t_sec,
        calibrating=False,
        calibration_progress=1.0,
        ear_baseline=0.30,
        ear=0.29,
        mar=0.12,
        eye_closure=0.10,
        jaw_open=0.05,
        yawn_score=0.04,
        head_pitch=pitch,
        head_yaw=yaw,
        head_roll=0.0,
        perclos=perclos,
        blink_rate=12.0,
        yawn_count_3m=yawn_count,
        distraction_streak_sec=0.0,
        closed_streak_sec=0.0,
        head_nod_detected=head_nod,
        alertness_score=alertness,
        state=state,
        alert_tier=tier,
        active_alert=active_alert,
        voice_prompt=None,
        rest_stop_recommended=alertness < 40.0,
    )


def test_sqlite_session_persistence_and_post_trip_summary(tmp_path: Path) -> None:
    db_file = tmp_path / "sessions.db"
    store = SessionStore(db_file)
    try:
        sid = store.start_session(started_at=1000.0)

        # Normal driving (5 seconds)
        for i in range(5):
            store.record_snapshot(
                sid,
                _snap(float(i), alertness=92.0, perclos=0.03),
                wall_timestamp=1000.0 + i,
                sample_interval_sec=1.0,
            )

        # Distraction episode (3 seconds)
        for i in range(5, 8):
            store.record_snapshot(
                sid,
                _snap(
                    float(i),
                    alertness=68.0,
                    perclos=0.05,
                    state="DISTRACTED",
                    tier=2,
                    active_alert="DISTRACTION_EYES_OFF_ROAD",
                    yaw=30.0,
                ),
                wall_timestamp=1000.0 + i,
                sample_interval_sec=1.0,
            )

        # Yawn + critical microsleep dropping alertness < 40 (triggers rest stop suggestion)
        store.record_snapshot(
            sid,
            _snap(
                8.0,
                alertness=12.0,
                perclos=0.32,
                state="MICROSLEEP_CRITICAL",
                tier=3,
                active_alert="MICROSLEEP_CRITICAL",
                yawn_count=1,
            ),
            wall_timestamp=1008.0,
            sample_interval_sec=1.0,
        )

        summary = store.end_session(sid, ended_at=1010.0)
        assert summary["session_id"] == sid
        assert summary["duration_sec"] == 10.0
        assert summary["min_alertness"] == 12.0
        assert summary["total_distraction_duration_sec"] > 0.0
        assert summary["peak_fatigue_window"] is not None
        assert summary["event_counts"]["DISTRACTION"] == 1
        assert summary["event_counts"]["YAWN"] == 1
        assert summary["event_counts"]["MICROSLEEP"] == 1
        assert summary["event_counts"]["REST_STOP_TRIGGER"] == 1
        assert summary["rest_stop_suggestion"]["triggered"] is True
        assert len(summary["rest_stop_suggestion"]["nearest_stops"]) >= 1

        sessions = store.list_sessions()
        assert len(sessions) == 1
        assert sessions[0]["session_id"] == sid
    finally:
        store.close()
