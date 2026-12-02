"""ParadeeTTSAdapter: Paradee 8M, model version pinned to 1.2 (sahilmahendrakar/Paradee-8M-v1.2, revision v1.2),
INT8 ONNX on ONNX Runtime's CPU execution provider, official misaki phonemisation, 24 kHz mono float32 output.

Paradee generates a whole phrase per call (it has no token-level audio streaming). Streaming is done at the
application level: successive phrases are synthesised while earlier ones play.

Measured on this machine: every synthesised phrase carries ~290 ms of leading and ~350 ms of trailing silence.
Played back as-is that would add ~0.3 s to the first audible response and ~0.6 s gaps between phrases, so edges are
trimmed (keeping a few ms of natural onset/decay) and a punctuation-dependent pause is appended instead.
All inference runs on one dedicated thread; ONNX Runtime releases the GIL, so the event loop is never blocked.
"""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np

log = logging.getLogger("iris.tts")

SAMPLE_RATE = 24000
FEMALE_VOICES = ("af_heart", "bf_isabella")
PAUSE_MS = {"sentence": 170, "clause": 90, "cut": 40, "final": 0}
EDGE_THRESHOLD = 0.006
KEEP_LEAD_MS, KEEP_TAIL_MS = 12, 45


@dataclass
class SynthResult:
    audio: np.ndarray          # float32, 24 kHz mono, trimmed + pause appended
    speech_samples: int        # samples before the appended pause
    synth_ms: float


def trim_edges(audio: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(np.abs(audio) > EDGE_THRESHOLD)
    if idx.size == 0:
        return audio[:0]
    a = max(0, idx[0] - SAMPLE_RATE * KEEP_LEAD_MS // 1000)
    b = min(len(audio), idx[-1] + SAMPLE_RATE * KEEP_TAIL_MS // 1000)
    out = audio[a:b].astype(np.float32, copy=True)
    fade = min(len(out) // 2, SAMPLE_RATE * 4 // 1000)         # 4 ms raised-cosine fades: no clicks at cut points
    if fade > 1:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))).astype(np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


class ParadeeTTSAdapter:
    name = "paradee"

    def __init__(self, repo_id: str, version: str = "1.2", voice: str = "af_heart", speed: float = 1.0,
                 threads: int = 4):
        if version != "1.2":
            raise ValueError("IRIS pins Paradee to model version 1.2 (TTS_VERSION=1.2)")
        self.repo_id, self.version, self.voice, self.speed, self.threads = repo_id, version, voice, speed, threads
        self.tts = None
        self.package_version: Optional[str] = None
        self.model_revision: Optional[str] = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paradee")

    def load(self) -> None:
        import paradee
        from paradee import Paradee
        from paradee.tts import REPOS
        if REPOS.get("1.2") != self.repo_id:
            raise RuntimeError(f"installed paradee maps version 1.2 to {REPOS.get('1.2')!r}, expected {self.repo_id!r}")
        self.package_version = paradee.__version__
        self.tts = Paradee(version="1.2", quantized=True, threads=self.threads)
        if self.tts.version != "1.2":
            raise RuntimeError("Paradee did not load model version 1.2")
        from huggingface_hub import HfApi
        try:
            info = HfApi().model_info(self.repo_id, revision="v1.2")
            self.model_revision = info.sha
        except Exception:  # noqa: BLE001 - offline: the cached v1.2 files are still used
            self.model_revision = "v1.2 (cached)"
        providers = self.tts.session.get_providers()
        if "CPUExecutionProvider" not in providers:
            raise RuntimeError(f"unexpected ONNX Runtime providers {providers}")

    def warm_up(self) -> dict:
        """Initialise both female voices' phonemisers (British + American misaki) and the ONNX session."""
        out = {}
        for v in FEMALE_VOICES:
            t = time.perf_counter()
            self._synth_sync("Hello, I am ready.", v, 1.0, "final")
            self._synth_sync("Systems online.", v, 1.0, "final")
            out[v] = round((time.perf_counter() - t) * 1000)
        return out

    def _synth_sync(self, text: str, voice: str, speed: float, boundary: str) -> SynthResult:
        t = time.perf_counter()
        raw = self.tts(text, speed=speed, voice=voice)
        audio = trim_edges(raw)
        pause = np.zeros(SAMPLE_RATE * PAUSE_MS.get(boundary, 0) // 1000, dtype=np.float32)
        return SynthResult(np.concatenate([audio, pause]), len(audio), (time.perf_counter() - t) * 1000)

    async def synthesize(self, text: str, voice: Optional[str] = None, speed: Optional[float] = None,
                         boundary: str = "sentence") -> SynthResult:
        voice = voice or self.voice
        if voice not in FEMALE_VOICES:
            voice = self.voice
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, self._synth_sync, text, voice, speed or self.speed, boundary)
