"""FastAPI + WebSocket (10 Hz) + throttled MJPEG streaming and session analytics server."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import MonitorConfig
from .pipeline import FaceLandmarkerEngine, FrameSource
from .runtime import DriverMonitorRuntime


STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_INDEX = STATIC_DIR / "index.html"
STATIC_EDGE = STATIC_DIR / "edge.html"


def create_app(
    config: MonitorConfig | None = None,
    *,
    start_runtime: bool = True,
    source_factory: Callable[[], FrameSource] | None = None,
    engine_factory: Callable[[MonitorConfig], FaceLandmarkerEngine] | None = None,
) -> FastAPI:
    """Create configured FastAPI application for real-time telemetry and alert streaming."""
    cfg = config or MonitorConfig()
    runtime = DriverMonitorRuntime(
        cfg,
        source_factory=source_factory,
        engine_factory=engine_factory,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = runtime
        if start_runtime:
            runtime.start()
        try:
            yield
        finally:
            if start_runtime:
                runtime.stop()

    app = FastAPI(
        title="Driver Drowsiness & Distraction Monitor",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.runtime = runtime
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        if STATIC_INDEX.exists():
            return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Driver Monitor Backend Running</h1>")

    @app.get("/edge", response_class=HTMLResponse)
    async def edge_mode() -> HTMLResponse:
        if STATIC_EDGE.exists():
            return HTMLResponse(STATIC_EDGE.read_text(encoding="utf-8"))
        raise HTTPException(status_code=404, detail="Edge WebAssembly HUD not found")

    @app.get("/models/face_landmarker.task")
    async def serve_model() -> FileResponse:
        model_file = Path(cfg.model_path)
        if not model_file.exists():
            raise HTTPException(status_code=404, detail="Model bundle not found")
        return FileResponse(path=str(model_file), media_type="application/octet-stream")

    @app.get("/health")
    async def health() -> JSONResponse:
        telem = runtime.latest_telemetry()
        return JSONResponse(
            {
                "status": "ok" if runtime.error is None else "degraded",
                "running": runtime.is_running,
                "error": runtime.error,
                "fps": telem.get("fps", 0.0),
                "latency_ms": telem.get("latency_ms", 0.0),
                "state": telem.get("state", "UNKNOWN"),
            }
        )

    @app.get("/api/telemetry")
    async def get_telemetry() -> JSONResponse:
        return JSONResponse(runtime.latest_telemetry())

    @app.post("/api/calibrate")
    async def trigger_calibration() -> JSONResponse:
        runtime.recalibrate()
        return JSONResponse({"status": "recalibrating", "duration_sec": cfg.calibration_duration_sec})

    @app.get("/api/sessions")
    async def list_sessions() -> JSONResponse:
        return JSONResponse({"sessions": runtime.store.list_sessions()})

    @app.get("/api/sessions/current/summary")
    async def current_session_summary() -> JSONResponse:
        return JSONResponse(runtime.store.get_session_summary(runtime.session_id))

    @app.get("/api/sessions/{session_id}/summary")
    async def session_summary(session_id: str) -> JSONResponse:
        try:
            return JSONResponse(runtime.store.get_session_summary(session_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/end")
    async def end_and_rotate_session() -> JSONResponse:
        summary = runtime.rotate_session()
        return JSONResponse({"ended_summary": summary, "new_session_id": runtime.session_id})

    @app.websocket("/ws/telemetry")
    async def telemetry_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        interval = 1.0 / max(cfg.telemetry_hz, 1.0)

        async def _recv_commands() -> None:
            while True:
                msg: dict[str, Any] = await websocket.receive_json()
                if msg.get("action") == "recalibrate":
                    runtime.recalibrate()

        recv_task = asyncio.create_task(_recv_commands())
        try:
            while True:
                await websocket.send_json(runtime.latest_telemetry())
                await asyncio.sleep(interval)
        except WebSocketDisconnect:
            pass
        finally:
            recv_task.cancel()

    @app.get("/video/mjpeg")
    async def mjpeg_stream() -> StreamingResponse:
        interval = 1.0 / max(cfg.mjpeg_max_fps, 1.0)

        async def frame_generator():
            while True:
                frame = runtime.latest_jpeg()
                if frame is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                    )
                await asyncio.sleep(interval)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return app
