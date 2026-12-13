"""Escalating multi-modal alert coordinator and local audio player."""

from __future__ import annotations

import queue
import sys
import threading
import time

from .anomaly_engine import AnomalySnapshot


class LocalAudioPlayer:
    """Optional non-blocking local audio feedback for CLI/desktop mode."""

    def __init__(self, enabled: bool = False) -> None:
        self._enabled = enabled
        self._queue: queue.Queue[tuple[int, str | None]] = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if enabled:
            self._thread = threading.Thread(target=self._loop, name="local-audio", daemon=True)
            self._thread.start()

    def trigger(self, tier: int, voice_prompt: str | None = None) -> None:
        if not self._enabled or tier <= 0:
            return
        try:
            self._queue.put_nowait((tier, voice_prompt))
        except queue.Full:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                tier, _ = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            self._play_tone(tier)

    def _play_tone(self, tier: int) -> None:
        if sys.platform != "win32":
            return
        try:
            import winsound

            if tier == 1:
                winsound.Beep(660, 140)
            elif tier == 2:
                winsound.Beep(880, 180)
                time.sleep(0.06)
                winsound.Beep(880, 180)
            elif tier >= 3:
                winsound.Beep(1320, 200)
                time.sleep(0.05)
                winsound.Beep(1046, 200)
        except Exception:
            pass

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


class AlertCoordinator:
    """Rate-limits Tier 1/2 chime/voice cues while keeping Tier 3 pulsed continuously."""

    def __init__(self, audio_player: LocalAudioPlayer | None = None) -> None:
        self._audio = audio_player or LocalAudioPlayer(enabled=False)
        self._last_tier1_ts: float = -1e9
        self._last_tier2_ts: float = -1e9
        self._last_tier3_ts: float = -1e9
        self._prev_tier: int = 0

    def process(self, snapshot: AnomalySnapshot) -> dict[str, object]:
        now = snapshot.timestamp_sec
        tier = snapshot.alert_tier
        should_chime = False
        should_speak = False
        should_alarm = False

        if tier == 1:
            if self._prev_tier < 1 or (now - self._last_tier1_ts) >= 8.0:
                should_chime = True
                self._last_tier1_ts = now
                self._audio.trigger(1, None)
        elif tier == 2:
            if self._prev_tier < 2 or (now - self._last_tier2_ts) >= 6.0:
                should_speak = True
                self._last_tier2_ts = now
                self._audio.trigger(2, snapshot.voice_prompt)
        elif tier >= 3:
            if self._prev_tier < 3 or (now - self._last_tier3_ts) >= 0.7:
                should_alarm = True
                self._last_tier3_ts = now
                self._audio.trigger(3, snapshot.voice_prompt)

        self._prev_tier = tier
        return {
            "tier": tier,
            "should_chime": should_chime,
            "should_speak": should_speak,
            "should_alarm": should_alarm,
        }

    def close(self) -> None:
        self._audio.close()
