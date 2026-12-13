from __future__ import annotations

import subprocess
import sys
import time

import numpy as np

from driver_monitor.config import MonitorConfig
from driver_monitor.pipeline import (
    FaceLandmarkerEngine,
    FramePacket,
    LandmarkPipeline,
    LatestFrameBuffer,
    SyntheticFrameSource,
)


def test_latest_frame_buffer_drops_stale_frames() -> None:
    buf = LatestFrameBuffer()
    for i in range(5):
        buf.push(
            FramePacket(
                frame_bgr=np.zeros((10, 10, 3), dtype=np.uint8),
                capture_ns=i * 1000,
                timestamp_ms=i * 10,
                frame_id=i + 1,
            )
        )
    assert buf.pushed_frames == 5
    assert buf.dropped_frames == 4
    popped = buf.pop(timeout=0.05)
    assert popped is not None
    assert popped.frame_id == 5


def test_face_landmarker_video_and_live_stream_modes() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    eng_video = FaceLandmarkerEngine(MonitorConfig(running_mode="VIDEO"))
    try:
        res = eng_video.process_frame(frame, 10)
        assert res is not None
        assert res.face_landmarks == []
    finally:
        eng_video.close()

    # Run LIVE_STREAM in an isolated process (each running mode runs standalone in production).
    code = (
        "import sys, numpy as np; "
        "sys.path.insert(0, 'src'); "
        "from driver_monitor.config import MonitorConfig; "
        "from driver_monitor.pipeline import FaceLandmarkerEngine; "
        "eng = FaceLandmarkerEngine(MonitorConfig(running_mode='LIVE_STREAM')); "
        "res = eng.process_frame(np.zeros((240, 320, 3), dtype=np.uint8), 20); "
        "assert res is not None and res.face_landmarks == []; "
        "eng.close()"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_landmark_pipeline_synthetic_throughput_and_latency() -> None:
    cfg = MonitorConfig(running_mode="VIDEO", frame_width=320, frame_height=240, target_fps=60)
    pipeline = LandmarkPipeline(
        cfg,
        source_factory=lambda: SyntheticFrameSource(width=320, height=240, fps=60.0),
    )
    pipeline.start()
    packets = []
    try:
        deadline = time.perf_counter() + 1.5
        while time.perf_counter() < deadline and len(packets) < 25:
            pkt = pipeline.step(timeout=0.1)
            if pkt is not None:
                packets.append(pkt)
    finally:
        pipeline.stop()

    assert len(packets) >= 15
    median_latency = float(np.median([p.latency_ms for p in packets]))
    assert median_latency < 45.0
