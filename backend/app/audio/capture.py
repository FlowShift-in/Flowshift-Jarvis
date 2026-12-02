"""AudioCaptureManager (server side): decodes binary microphone frames, keeps the pre-roll ring buffer and maps
sample positions back to the browser's capture clock.

Wire format of one microphone frame (client -> server, binary WebSocket message):
    float64 little-endian  capture time of the first sample, client epoch milliseconds
    int16  little-endian   16 kHz mono PCM samples (typically 320 = 20 ms)
Audio is processed in memory only and is never written to disk.
"""
from __future__ import annotations

import struct
from collections import deque

import numpy as np

SR = 16000
MAX_FRAME_BYTES = 16384          # 0.5 s of int16 audio + header; larger frames are rejected


class FrameError(ValueError):
    pass


def decode_frame(data: bytes) -> tuple[float, np.ndarray]:
    if len(data) < 10 or len(data) > MAX_FRAME_BYTES or (len(data) - 8) % 2:
        raise FrameError(f"bad audio frame size {len(data)}")
    ts = struct.unpack_from("<d", data, 0)[0]
    pcm = np.frombuffer(data, dtype="<i2", offset=8).astype(np.float32) / 32768.0
    return ts, pcm


class AudioCaptureManager:
    def __init__(self, ring_ms: int = 800):
        self.total = 0                                  # samples received this session
        self._ring: deque = deque()                     # (start_sample, samples)
        self._ring_samples = 0
        self._ring_max = SR * ring_ms // 1000
        self._ts: deque = deque(maxlen=4000)            # (start_sample, client_ts_ms) ~80 s of 20 ms frames

    def push(self, ts_ms: float, pcm: np.ndarray) -> int:
        start = self.total
        self._ts.append((start, ts_ms))
        self._ring.append((start, pcm))
        self._ring_samples += len(pcm)
        while self._ring and self._ring_samples - len(self._ring[0][1]) >= self._ring_max:
            self._ring_samples -= len(self._ring.popleft()[1])
        self.total += len(pcm)
        return start

    def since(self, sample: int) -> np.ndarray:
        """Ring-buffer audio from `sample` (clamped to what the ring still holds) up to now."""
        parts = []
        for start, pcm in self._ring:
            end = start + len(pcm)
            if end <= sample:
                continue
            parts.append(pcm[max(0, sample - start):])
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def client_ts(self, sample: int) -> float | None:
        """Client capture time (epoch ms) of a sample position."""
        best = None
        for start, ts in reversed(self._ts):
            if start <= sample:
                best = (start, ts)
                break
        if best is None:
            return None
        return best[1] + (sample - best[0]) * 1000.0 / SR

    def clear(self) -> None:
        self._ring.clear()
        self._ring_samples = 0
