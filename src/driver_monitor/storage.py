"""SQLite session persistence and post-drive safety summary analytics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
import uuid

from .anomaly_engine import AnomalySnapshot


SIMULATED_REST_STOPS = [
    {"name": "Oakridge Highway Service Plaza", "distance_km": 4.2, "eta_min": 4, "amenities": "Fuel, Coffee, Restrooms"},
    {"name": "Cedar Creek Rest Area (Exit 118)", "distance_km": 10.6, "eta_min": 9, "amenities": "24h Parking, Lighting, Restrooms"},
]


def build_rest_stop_suggestion(triggered: bool, min_alertness: float) -> dict[str, Any]:
    """Build simulated nearest rest-stop recommendation payload."""
    return {
        "triggered": triggered,
        "threshold": 40.0,
        "min_alertness": round(min_alertness, 1),
        "message": (
            "Alertness dropped below 40 — pull over at the nearest safe rest stop."
            if triggered
            else "Alertness remained above rest-stop trigger threshold."
        ),
        "nearest_stops": SIMULATED_REST_STOPS if triggered else [],
    }


@dataclass(slots=True)
class _SessionTrackerState:
    last_sample_wall_ts: float = 0.0
    last_tick_sec: float | None = None
    prev_alert: str = "NONE"
    prev_yawn_count: int = 0
    prev_head_nod: bool = False
    rest_stop_logged: bool = False


class SessionStore:
    """Thread-safe SQLite repository for driving sessions, 1 Hz samples, and anomaly events."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._trackers: dict[str, _SessionTrackerState] = {}

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    alertness_sum REAL NOT NULL DEFAULT 0.0,
                    min_alertness REAL NOT NULL DEFAULT 100.0,
                    max_perclos REAL NOT NULL DEFAULT 0.0,
                    total_distraction_sec REAL NOT NULL DEFAULT 0.0,
                    rest_stop_triggered INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    alertness_score REAL NOT NULL,
                    perclos REAL NOT NULL,
                    head_yaw REAL NOT NULL,
                    head_pitch REAL NOT NULL,
                    state TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS anomaly_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    severity_tier INTEGER NOT NULL,
                    alertness_score REAL NOT NULL,
                    perclos REAL NOT NULL,
                    details TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def start_session(self, started_at: float | None = None) -> str:
        sid = uuid.uuid4().hex[:12]
        ts = time.time() if started_at is None else started_at
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (session_id, started_at, min_alertness, max_perclos)
                VALUES (?, ?, 100.0, 0.0)
                """,
                (sid, ts),
            )
            self._conn.commit()
            self._trackers[sid] = _SessionTrackerState()
        return sid

    def record_snapshot(
        self,
        session_id: str,
        snapshot: AnomalySnapshot,
        *,
        wall_timestamp: float | None = None,
        sample_interval_sec: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Persist session aggregates, 1 Hz chart samples, and discrete anomaly events."""
        if snapshot.calibrating:
            return []

        wall_ts = time.time() if wall_timestamp is None else wall_timestamp
        logged_events: list[dict[str, Any]] = []

        with self._lock:
            st = self._trackers.setdefault(session_id, _SessionTrackerState())
            dt = 0.0
            if st.last_tick_sec is not None:
                dt = max(0.0, min(0.5, snapshot.timestamp_sec - st.last_tick_sec))
            st.last_tick_sec = snapshot.timestamp_sec

            distraction_inc = dt if snapshot.state == "DISTRACTED" else 0.0
            rest_flag = 1 if snapshot.rest_stop_recommended else 0

            self._conn.execute(
                """
                UPDATE sessions
                SET sample_count = sample_count + 1,
                    alertness_sum = alertness_sum + ?,
                    min_alertness = MIN(min_alertness, ?),
                    max_perclos = MAX(max_perclos, ?),
                    total_distraction_sec = total_distraction_sec + ?,
                    rest_stop_triggered = MAX(rest_stop_triggered, ?)
                WHERE session_id = ?
                """,
                (
                    snapshot.alertness_score,
                    snapshot.alertness_score,
                    snapshot.perclos,
                    distraction_inc,
                    rest_flag,
                    session_id,
                ),
            )

            if (wall_ts - st.last_sample_wall_ts) >= sample_interval_sec:
                st.last_sample_wall_ts = wall_ts
                self._conn.execute(
                    """
                    INSERT INTO telemetry_samples (session_id, timestamp, alertness_score, perclos, head_yaw, head_pitch, state)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        wall_ts,
                        snapshot.alertness_score,
                        snapshot.perclos,
                        snapshot.head_yaw,
                        snapshot.head_pitch,
                        snapshot.state,
                    ),
                )

            # Log discrete event transitions
            if snapshot.yawn_count_3m > st.prev_yawn_count:
                logged_events.append(
                    self._insert_event(
                        session_id,
                        wall_ts,
                        "YAWN",
                        1,
                        snapshot,
                        f"Genuine yawn detected (3m count: {snapshot.yawn_count_3m})",
                    )
                )
            st.prev_yawn_count = snapshot.yawn_count_3m

            if snapshot.head_nod_detected and not st.prev_head_nod:
                logged_events.append(
                    self._insert_event(
                        session_id,
                        wall_ts,
                        "HEAD_NOD",
                        2,
                        snapshot,
                        f"Sharp downward head-nod oscillation (pitch={snapshot.head_pitch:+.1f} deg)",
                    )
                )
            st.prev_head_nod = snapshot.head_nod_detected

            if snapshot.active_alert != st.prev_alert:
                if snapshot.active_alert == "MICROSLEEP_CRITICAL":
                    logged_events.append(
                        self._insert_event(
                            session_id,
                            wall_ts,
                            "MICROSLEEP",
                            3,
                            snapshot,
                            "Continuous eye closure > 1.5s (P80)",
                        )
                    )
                elif snapshot.active_alert == "PHONE_HAND_DISTRACTION":
                    logged_events.append(
                        self._insert_event(
                            session_id,
                            wall_ts,
                            "PHONE_DISTRACTION",
                            2,
                            snapshot,
                            "Hand near face/phone detected during driving",
                        )
                    )
                elif snapshot.active_alert == "GAZE_OFF_ROAD_DISTRACTION":
                    logged_events.append(
                        self._insert_event(
                            session_id,
                            wall_ts,
                            "GAZE_DISTRACTION",
                            2,
                            snapshot,
                            f"Iris gaze off-road ({snapshot.gaze_zone}) > 2.5s",
                        )
                    )
                elif snapshot.active_alert == "COGNITIVE_TUNNEL_VISION":
                    logged_events.append(
                        self._insert_event(
                            session_id,
                            wall_ts,
                            "TUNNEL_VISION",
                            1,
                            snapshot,
                            f"Low blink rate ({snapshot.blink_rate:.1f}/min) with frozen gaze fixation",
                        )
                    )
                elif snapshot.active_alert == "DISTRACTION_EYES_OFF_ROAD":
                    logged_events.append(
                        self._insert_event(
                            session_id,
                            wall_ts,
                            "DISTRACTION",
                            2,
                            snapshot,
                            f"Eyes off road > 2.5s (yaw={snapshot.head_yaw:+.1f}, pitch={snapshot.head_pitch:+.1f})",
                        )
                    )
                elif snapshot.active_alert == "HIGH_RISK_PERCLOS":
                    logged_events.append(
                        self._insert_event(
                            session_id,
                            wall_ts,
                            "HIGH_PERCLOS",
                            2,
                            snapshot,
                            f"PERCLOS exceeded 25% ({snapshot.perclos * 100:.1f}%)",
                        )
                    )
            st.prev_alert = snapshot.active_alert

            if snapshot.rest_stop_recommended and not st.rest_stop_logged:
                st.rest_stop_logged = True
                logged_events.append(
                    self._insert_event(
                        session_id,
                        wall_ts,
                        "REST_STOP_TRIGGER",
                        2,
                        snapshot,
                        "Alertness dropped below 40; nearest rest stop suggested",
                    )
                )

            self._conn.commit()
        return logged_events

    def _insert_event(
        self,
        session_id: str,
        wall_ts: float,
        event_type: str,
        severity_tier: int,
        snapshot: AnomalySnapshot,
        details: str,
    ) -> dict[str, Any]:
        self._conn.execute(
            """
            INSERT INTO anomaly_events (session_id, timestamp, event_type, severity_tier, alertness_score, perclos, details)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                wall_ts,
                event_type,
                severity_tier,
                snapshot.alertness_score,
                snapshot.perclos,
                details,
            ),
        )
        return {
            "timestamp": round(wall_ts, 3),
            "event_type": event_type,
            "severity_tier": severity_tier,
            "details": details,
        }

    def end_session(self, session_id: str, ended_at: float | None = None) -> dict[str, Any]:
        ts = time.time() if ended_at is None else ended_at
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET ended_at = COALESCE(ended_at, ?) WHERE session_id = ?",
                (ts, session_id),
            )
            self._conn.commit()
        return self.get_session_summary(session_id)

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            cnt = max(1, int(r["sample_count"]))
            avg_alert = float(r["alertness_sum"]) / cnt if int(r["sample_count"]) > 0 else 100.0
            end_ts = r["ended_at"] if r["ended_at"] is not None else time.time()
            out.append(
                {
                    "session_id": r["session_id"],
                    "started_at": r["started_at"],
                    "ended_at": r["ended_at"],
                    "duration_sec": round(max(0.0, float(end_ts) - float(r["started_at"])), 1),
                    "average_alertness": round(avg_alert, 1),
                    "min_alertness": round(float(r["min_alertness"]), 1),
                    "max_perclos": round(float(r["max_perclos"]), 4),
                    "total_distraction_duration_sec": round(float(r["total_distraction_sec"]), 2),
                    "rest_stop_triggered": bool(r["rest_stop_triggered"]),
                }
            )
        return out

    def get_session_summary(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown session_id: {session_id}")

            samples = self._conn.execute(
                "SELECT timestamp, alertness_score, perclos, head_yaw, head_pitch, state "
                "FROM telemetry_samples WHERE session_id = ? ORDER BY timestamp ASC",
                (session_id,),
            ).fetchall()

            events = self._conn.execute(
                "SELECT timestamp, event_type, severity_tier, alertness_score, perclos, details "
                "FROM anomaly_events WHERE session_id = ? ORDER BY timestamp ASC",
                (session_id,),
            ).fetchall()

        sample_count = int(row["sample_count"])
        avg_alertness = float(row["alertness_sum"]) / sample_count if sample_count > 0 else 100.0
        min_alertness = float(row["min_alertness"])
        max_perclos = float(row["max_perclos"])
        end_ts = float(row["ended_at"]) if row["ended_at"] is not None else time.time()
        duration_sec = max(0.0, end_ts - float(row["started_at"]))

        peak_fatigue_window = self._compute_peak_fatigue_window(samples)

        event_counts: dict[str, int] = {}
        event_list: list[dict[str, Any]] = []
        for ev in events:
            et = str(ev["event_type"])
            event_counts[et] = event_counts.get(et, 0) + 1
            event_list.append(
                {
                    "timestamp": round(float(ev["timestamp"]), 3),
                    "event_type": et,
                    "severity_tier": int(ev["severity_tier"]),
                    "alertness_score": round(float(ev["alertness_score"]), 1),
                    "perclos": round(float(ev["perclos"]), 4),
                    "details": str(ev["details"]),
                }
            )

        rest_triggered = bool(row["rest_stop_triggered"]) or min_alertness < 40.0
        return {
            "session_id": session_id,
            "started_at": round(float(row["started_at"]), 3),
            "ended_at": round(float(row["ended_at"]), 3) if row["ended_at"] is not None else None,
            "duration_sec": round(duration_sec, 1),
            "sample_count": sample_count,
            "average_alertness": round(avg_alertness, 1),
            "min_alertness": round(min_alertness, 1),
            "max_perclos": round(max_perclos, 4),
            "total_distraction_duration_sec": round(float(row["total_distraction_sec"]), 2),
            "peak_fatigue_window": peak_fatigue_window,
            "event_counts": event_counts,
            "events": event_list,
            "rest_stop_suggestion": build_rest_stop_suggestion(rest_triggered, min_alertness),
        }

    def _compute_peak_fatigue_window(self, samples: list[sqlite3.Row]) -> dict[str, Any] | None:
        if not samples:
            return None
        if len(samples) == 1:
            s = samples[0]
            return {
                "start_timestamp": round(float(s["timestamp"]), 3),
                "end_timestamp": round(float(s["timestamp"]), 3),
                "avg_alertness": round(float(s["alertness_score"]), 1),
                "max_perclos": round(float(s["perclos"]), 4),
            }

        best: dict[str, Any] | None = None
        left = 0
        for right in range(len(samples)):
            t_r = float(samples[right]["timestamp"])
            while left < right and (t_r - float(samples[left]["timestamp"])) > 60.0:
                left += 1
            window = samples[left : right + 1]
            avg_a = sum(float(x["alertness_score"]) for x in window) / len(window)
            max_p = max(float(x["perclos"]) for x in window)
            if best is None or avg_a < best["avg_alertness"]:
                best = {
                    "start_timestamp": round(float(window[0]["timestamp"]), 3),
                    "end_timestamp": round(t_r, 3),
                    "avg_alertness": round(avg_a, 1),
                    "max_perclos": round(max_p, 4),
                }
        return best

    def close(self) -> None:
        with self._lock:
            self._conn.close()
