"""Test/benchmark harness: a SIMULATED browser client.

It streams recorded 16 kHz utterances as 20 ms microphone frames (paced in real time) and emulates the frontend's
playback engine: it plays received PCM at 24 kHz in real time (software clock, no speakers), reports
playback.started / progress / ended / stopped exactly like the browser does, and checks the safety invariants:

  * every audio frame belongs to a generation that was RELEASED before the frame arrived,
  * no frame of a cancelled generation is "played" after its cancel event.

Measurements made with this harness are "simulated transport + software playback" figures: they include real STT,
VAD, Gemini, TTS and WebSocket/in-process transport, but not browser audio-device latency or the room.
"""
from __future__ import annotations

import asyncio
import json
import struct
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

import numpy as np

FIXTURES = Path(__file__).parent / "fixtures"
HEADER = struct.Struct("<BBHIII")


def client_now_ms() -> float:
    return time.time() * 1000.0


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def speech_bounds(a: np.ndarray, thr: float = 0.01) -> tuple[int, int]:
    """First/last sample whose 10 ms RMS exceeds thr: ground truth for 'actual end of user speech'."""
    hop = 160
    rms = np.sqrt(np.convolve(a ** 2, np.ones(hop) / hop, mode="same"))
    idx = np.flatnonzero(rms > thr)
    return (int(idx[0]), int(idx[-1])) if idx.size else (0, len(a))


def frame(ts_ms: float, pcm: np.ndarray) -> bytes:
    return struct.pack("<d", ts_ms) + (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()


@dataclass
class Fed:
    name: str
    speech_start_ms: float
    speech_end_ms: float        # client clock when the last speech sample was captured


class MicFeeder:
    """Streams audio as 20 ms frames in real time. Between utterances it streams low-level noise like a real mic."""

    def __init__(self, send: Callable[[bytes], Awaitable[None]], speed: float = 1.0, seed: int = 0):
        self.send, self.speed = send, speed
        self.rng = np.random.default_rng(seed)
        self._t0 = None
        self._sent = 0

    async def _pace(self) -> None:
        if self._t0 is None:
            self._t0 = time.perf_counter()
        target = self._t0 + self._sent / 16000 / self.speed
        d = target - time.perf_counter()
        if d > 0:
            await asyncio.sleep(d)

    async def feed(self, a: np.ndarray) -> list[float]:
        """Returns the client capture timestamp of every frame start."""
        ts = []
        for i in range(0, len(a), 320):
            await self._pace()
            chunk = a[i:i + 320]
            t = client_now_ms()
            ts.append(t)
            await self.send(frame(t, chunk))
            self._sent += len(chunk)
        return ts

    async def silence(self, seconds: float) -> None:
        await self.feed((self.rng.standard_normal(int(16000 * seconds)) * 0.0008).astype(np.float32))

    async def utterance(self, name: str, audio: np.ndarray | None = None) -> Fed:
        a = read_wav(FIXTURES / f"{name}.wav") if audio is None else audio
        a = a + (self.rng.standard_normal(len(a)) * 0.0008).astype(np.float32)
        s, e = speech_bounds(a)
        ts = await self.feed(a)
        return Fed(name, ts[s // 320] + (s % 320) / 16, ts[e // 320] + (e % 320) / 16)


@dataclass
class SimulatedPlayer:
    report: Callable[[dict], Awaitable[None]]
    events: list = field(default_factory=list)
    violations: list = field(default_factory=list)
    released: dict = field(default_factory=dict)       # gen_id -> client ms of release event
    cancelled: set = field(default_factory=set)
    tts_done: set = field(default_factory=set)
    frames: list = field(default_factory=list)          # (gen_id, seq, samples, client_ms)
    audible: dict = field(default_factory=dict)         # gen_id -> client ms first sample "played"
    ended: set = field(default_factory=set)
    end_event_ms: dict = field(default_factory=dict)    # turn_id -> client ms speech.ended received

    def __post_init__(self):
        self.active: int | None = None
        self.queued = 0
        self.played = 0
        self.underruns = 0
        self._task = asyncio.create_task(self._play_loop())
        self.turn_done = asyncio.Event()
        self._last_turn_for_gen: dict = {}

    def close(self):
        self._task.cancel()

    def of_type(self, t: str) -> list[dict]:
        return [e for e in self.events if e.get("type") == t]

    async def on_json(self, msg: dict) -> None:
        msg = dict(msg)
        msg["_client_ms"] = client_now_ms()
        self.events.append(msg)
        t = msg.get("type")
        if t == "speech.ended":
            self.end_event_ms[msg["turn_id"]] = msg["_client_ms"]
        elif t == "playback.release":
            gid = msg["gen_id"]
            self.released[gid] = msg["_client_ms"]
            self._last_turn_for_gen[gid] = msg["turn_id"]
            self.active, self.queued, self.played = gid, 0, 0
        elif t == "playback.cancel":
            gid = msg["gen_id"]
            self.cancelled.add(gid)
            if gid == self.active:
                self.active = None
                self.queued = self.played = 0
                await self.report({"type": "playback.stopped", "gen_id": gid, "stopped_ms": client_now_ms()})
        elif t == "tts.done":
            self.tts_done.add(msg["gen_id"])
        elif t == "turn.completed":
            self.turn_done.set()

    async def on_bytes(self, b: bytes) -> None:
        kind, flags, _, gid, seq, rate = HEADER.unpack_from(b)
        n = (len(b) - HEADER.size) // 2
        t = client_now_ms()
        self.frames.append((gid, seq, n, t))
        if gid not in self.released:
            self.violations.append(f"audio for unreleased generation {gid}")
            return
        if gid in self.cancelled:
            return                                       # late chunk of a cancelled generation: dropped
        if gid != self.active:
            return
        self.queued += n
        if gid not in self.audible:
            # software playback starts the moment the first chunk arrives (as the browser worklet does)
            self.audible[gid] = t
            turn = self._last_turn_for_gen.get(gid)
            await self.report({"type": "playback.started", "gen_id": gid, "audible_ms": t,
                               "end_event_ms": self.end_event_ms.get(turn)})

    async def _play_loop(self) -> None:
        tick = 0.02
        last_progress = 0.0
        while True:
            await asyncio.sleep(tick)
            gid = self.active
            if gid is None:
                continue
            avail = self.queued - self.played
            if avail > 0:
                self.played += min(avail, int(24000 * tick))
            elif gid in self.tts_done and gid not in self.ended and self.played > 0:
                self.ended.add(gid)
                self.active = None
                await self.report({"type": "playback.ended", "gen_id": gid, "played_samples": self.played,
                                   "buffered_ms": 0})
                continue
            elif gid in self.tts_done and self.queued == 0 and gid not in self.ended:
                self.ended.add(gid)
                self.active = None
                await self.report({"type": "playback.ended", "gen_id": gid, "played_samples": 0, "buffered_ms": 0})
                continue
            elif self.played > 0 and gid not in self.tts_done:
                self.underruns += 1
            now = time.perf_counter()
            if now - last_progress > 0.1 and gid == self.active:
                last_progress = now
                await self.report({"type": "playback.progress", "gen_id": gid, "played_samples": self.played,
                                   "buffered_ms": (self.queued - self.played) / 24})


def dumps(msg: dict) -> str:
    return json.dumps(msg)
