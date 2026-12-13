"""CLI entrypoint for the local telemetry stream and FastAPI WebSocket server."""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import uvicorn

from .alerts import AlertCoordinator, LocalAudioPlayer
from .anomaly_engine import AnomalyEngine
from .config import MonitorConfig
from .pipeline import (
    LandmarkPipeline,
    OpenCVCameraSource,
    SyntheticFrameSource,
    VideoFileSource,
    draw_landmark_overlay,
)
from .server import create_app


def _build_source_factory(args: argparse.Namespace, config: MonitorConfig):
    if args.source == "synthetic":
        return lambda: SyntheticFrameSource(
            width=config.frame_width,
            height=config.frame_height,
            fps=max(float(config.target_fps), 35.0),
        )
    if args.source == "video":
        if not args.video:
            raise ValueError("--video PATH is required when --source=video")
        return lambda: VideoFileSource(args.video, loop=True, pace_fps=float(config.target_fps))
    return lambda: OpenCVCameraSource(
        camera_index=args.camera,
        width=config.frame_width,
        height=config.frame_height,
        target_fps=config.target_fps,
    )


def run_local_stream(args: argparse.Namespace, config: MonitorConfig) -> int:
    """Run real-time local telemetry stream printing calibrated biometric features."""
    anomaly = AnomalyEngine(config)
    alerts = AlertCoordinator(LocalAudioPlayer(enabled=not args.no_audio))
    pipeline = LandmarkPipeline(
        config,
        source_factory=_build_source_factory(args, config),
        ear_baseline_provider=lambda: anomaly.ear_baseline,
    )

    pipeline.start()
    start_wall = time.perf_counter()
    last_print = 0.0
    print_interval = 1.0 / max(args.print_hz, 1.0)
    frames_processed = 0

    try:
        while True:
            if args.duration > 0 and (time.perf_counter() - start_wall) >= args.duration:
                break

            packet = pipeline.step(timeout=0.1)
            if packet is None:
                continue

            frames_processed += 1
            snap = anomaly.update(packet.features.timestamp_ms / 1000.0, packet.features)
            alerts.process(snap)

            now = time.perf_counter()
            if (now - last_print) >= print_interval:
                last_print = now
                f = packet.features
                print(
                    f"[{snap.state:<19}] T{snap.alert_tier} "
                    f"Score={snap.alertness_score:5.1f} PERCLOS={snap.perclos*100:4.1f}% "
                    f"EAR={snap.ear:.3f} (base={snap.ear_baseline:.3f}) MAR={snap.mar:.3f} "
                    f"BlinkBS=({f.eye_blink_left:.2f},{f.eye_blink_right:.2f}) JawBS={f.jaw_open:.2f} "
                    f"Pose=(P:{snap.head_pitch:+5.1f}, Y:{snap.head_yaw:+5.1f}, R:{snap.head_roll:+5.1f}) "
                    f"FPS={packet.fps:4.1f} Lat={packet.latency_ms:4.1f}ms Drop={packet.dropped_frames}",
                    flush=True,
                )

            if args.show:
                vis = draw_landmark_overlay(
                    packet.frame_bgr,
                    packet.landmarks,
                    packet.features,
                    pitch=snap.head_pitch,
                    yaw=snap.head_yaw,
                    roll=snap.head_roll,
                    alert_label=snap.active_alert,
                    alert_tier=snap.alert_tier,
                    alertness_score=snap.alertness_score,
                    perclos=snap.perclos,
                    fps=packet.fps,
                    latency_ms=packet.latency_ms,
                )
                cv2.imshow("Driver Monitor (Press Q to quit, R to recalibrate)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    anomaly.recalibrate()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        alerts.close()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - start_wall, 1e-6)
    print(f"Stopped after {frames_processed} frames ({frames_processed / elapsed:.1f} avg FPS).")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-Time Driver Drowsiness & Distraction Monitor")
    parser.add_argument("--serve", action="store_true", help="Launch FastAPI + WebSocket backend & Web HUD")
    parser.add_argument("--source", choices=["camera", "synthetic", "video"], default="camera")
    parser.add_argument("--camera", type=int, default=0, help="Camera index for OpenCV capture")
    parser.add_argument("--video", type=str, default=None, help="Path to video file when --source=video")
    parser.add_argument("--mode", choices=["VIDEO", "LIVE_STREAM"], default="VIDEO", help="MediaPipe Tasks running mode")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--show", action="store_true", help="Show local OpenCV preview window in CLI mode")
    parser.add_argument("--no-audio", action="store_true", help="Disable local audio beeps in CLI mode")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional run duration in seconds (0 = until quit)")
    parser.add_argument("--print-hz", type=float, default=10.0, help="Console telemetry print frequency")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = MonitorConfig(
        running_mode=args.mode,
        camera_index=args.camera,
        host=args.host,
        port=args.port,
        enable_local_audio=not args.no_audio,
    )

    if args.serve:
        app = create_app(config, start_runtime=True, source_factory=_build_source_factory(args, config))
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0

    return run_local_stream(args, config)


if __name__ == "__main__":
    sys.exit(main())
