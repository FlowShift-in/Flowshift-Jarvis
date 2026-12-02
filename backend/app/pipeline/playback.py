"""PlaybackGate and AudioQueueManager.

PlaybackGate - audio produced for a generation is held on the server until the generation is RELEASED (its request
was validated against the final transcript). Unreleased (speculative) audio is never transmitted, so it cannot be
played; cancelled generations drop everything and reject late chunks. The browser additionally drops any chunk whose
generation id is not the one it was told to play (defence in depth).

AudioQueueManager - bounded buffering + backpressure toward the browser: the client reports how much audio it has
buffered; synthesis of further phrases waits while that is above the high-water mark.
"""
from __future__ import annotations

import asyncio
import struct
from dataclasses import dataclass, field

import numpy as np

AUDIO_FRAME = 1
HEADER = struct.Struct("<BBHIII")      # kind, flags, reserved, gen_id, seq, sample_rate  (16 bytes)
FLAG_FIRST = 1


def pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def encode_audio_frame(gen_id: int, seq: int, audio: np.ndarray, rate: int = 24000) -> bytes:
    return HEADER.pack(AUDIO_FRAME, FLAG_FIRST if seq == 0 else 0, 0, gen_id, seq, rate) + pcm16(audio)


@dataclass
class PlaybackGate:
    gen_id: int
    max_pending_s: float = 20.0
    released: bool = False
    closed: bool = False
    pending: list = field(default_factory=list)       # encoded frames waiting for release
    pending_s: float = 0.0

    def offer(self, frame: bytes, seconds: float) -> bytes | None:
        """Returns the frame if it may be transmitted now, None if it is held (or dropped)."""
        if self.closed:
            return None
        if self.released:
            return frame
        self.pending.append(frame)
        self.pending_s += seconds
        return None

    def release(self) -> list[bytes]:
        if self.closed or self.released:
            return []
        self.released = True
        out, self.pending, self.pending_s = self.pending, [], 0.0
        return out

    def close(self) -> None:
        self.closed = True
        self.pending.clear()
        self.pending_s = 0.0

    @property
    def full(self) -> bool:
        return self.pending_s >= self.max_pending_s


@dataclass
class AudioQueueManager:
    high_water_ms: float = 12000.0
    client_buffer_ms: float = 0.0
    _event: asyncio.Event = field(default_factory=asyncio.Event)

    def report(self, buffered_ms: float) -> None:
        self.client_buffer_ms = max(0.0, float(buffered_ms))
        if self.client_buffer_ms < self.high_water_ms:
            self._event.set()

    async def wait_for_room(self) -> None:
        while self.client_buffer_ms >= self.high_water_ms:
            self._event.clear()
            try:
                await asyncio.wait_for(self._event.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                pass
