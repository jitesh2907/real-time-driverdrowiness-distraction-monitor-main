from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient

from driver_monitor.config import MonitorConfig
from driver_monitor.pipeline import SyntheticFrameSource
from driver_monitor.server import create_app


def test_fastapi_endpoints_websocket_mjpeg_and_sessions(tmp_path: Path) -> None:
    cfg = MonitorConfig(
        running_mode="VIDEO",
        frame_width=320,
        frame_height=240,
        target_fps=40,
        telemetry_hz=20.0,
        mjpeg_max_fps=15.0,
        calibration_duration_sec=0.3,
        db_path=str(tmp_path / "test_sessions.db"),
    )
    app = create_app(
        cfg,
        start_runtime=True,
        source_factory=lambda: SyntheticFrameSource(width=320, height=240, fps=40.0),
    )

    with TestClient(app) as client:
        time.sleep(0.5)

        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "telemetryChart" in r_root.text
        assert "poseCompass" in r_root.text
        assert "signalInspectorBtn" in r_root.text
        assert "toggleSignalInspector" in r_root.text

        r_edge = client.get("/edge")
        assert r_edge.status_code == 200
        assert "@mediapipe/tasks-vision" in r_edge.text

        r_chart = client.get("/static/vendor/chart.umd.min.js")
        assert r_chart.status_code == 200

        r_model = client.get("/models/face_landmarker.task")
        assert r_model.status_code == 200

        r_health = client.get("/health")
        assert r_health.status_code == 200
        health_json = r_health.json()
        assert health_json["status"] == "ok"
        assert health_json["running"] is True

        r_telem = client.get("/api/telemetry")
        assert r_telem.status_code == 200
        telem = r_telem.json()
        for key in (
            "session_id",
            "timestamp",
            "alertness_score",
            "perclos",
            "blink_rate",
            "head_yaw",
            "head_pitch",
            "active_alert",
            "limited_eye_visibility",
            "low_light_active",
            "luminance_y",
            "raw_classic_ear_closure",
            "raw_classic_perclos",
            "raw_classic_alertness_score",
            "rest_stop_recommended",
        ):
            assert key in telem

        with client.websocket_connect("/ws/telemetry") as ws:
            msg1 = ws.receive_json()
            msg2 = ws.receive_json()
            assert "alertness_score" in msg1
            assert "active_alert" in msg2
            ws.send_json({"action": "recalibrate"})

        r_cal = client.post("/api/calibrate")
        assert r_cal.status_code == 200
        assert r_cal.json()["status"] == "recalibrating"

        r_cur = client.get("/api/sessions/current/summary")
        assert r_cur.status_code == 200
        assert "average_alertness" in r_cur.json()

        r_end = client.post("/api/sessions/end")
        assert r_end.status_code == 200
        assert "ended_summary" in r_end.json()

        r_list = client.get("/api/sessions")
        assert r_list.status_code == 200
        assert len(r_list.json()["sessions"]) >= 2

        with client.stream("GET", "/video/mjpeg") as mjpeg_resp:
            assert mjpeg_resp.status_code == 200
            chunk = next(mjpeg_resp.iter_bytes())
            assert b"--frame" in chunk or b"Content-Type: image/jpeg" in chunk
