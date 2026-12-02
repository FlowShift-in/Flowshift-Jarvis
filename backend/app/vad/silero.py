"""VoiceActivityDetector: Silero VAD v5 (ONNX, MIT licence) run on 32 ms windows of 16 kHz audio.

The model keeps a recurrent state and expects each 512-sample window prefixed by the last 64 samples of the previous
window (the official silero-vad OnnxWrapper does exactly this). One window costs well under a millisecond on CPU.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

SILERO_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx"
SILERO_SHA256 = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"
WINDOW = 512          # 32 ms at 16 kHz
CONTEXT = 64


def ensure_silero(models_dir: Path) -> Path:
    path = models_dir / "silero_vad.onnx"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != SILERO_SHA256:
        models_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(SILERO_URL, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SILERO_SHA256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError("downloaded silero_vad.onnx does not match the pinned v5.1.2 checksum")
        tmp.replace(path)
    return path


class SileroModel:
    """The shared, stateless ONNX session. Each stream keeps its own recurrent state (SileroStream)."""

    def __init__(self, path: Path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self._sr = np.array(16000, dtype=np.int64)

    def stream(self) -> "SileroStream":
        return SileroStream(self)


class SileroStream:
    def __init__(self, model: SileroModel):
        self.model = model
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT, dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)

    def window_prob(self, window: np.ndarray) -> float:
        x = np.concatenate([self.context, window]).reshape(1, -1).astype(np.float32, copy=False)
        out, self.state = self.model.session.run(None, {"input": x, "state": self.state, "sr": self.model._sr})
        self.context = window[-CONTEXT:].copy()
        return float(out[0, 0])

    def process(self, samples: np.ndarray) -> list[float]:
        """Feed any number of samples; returns one probability per completed 32 ms window."""
        buf = np.concatenate([self.pending, samples]) if self.pending.size else samples
        n = len(buf) // WINDOW
        probs = [self.window_prob(buf[i * WINDOW:(i + 1) * WINDOW]) for i in range(n)]
        self.pending = buf[n * WINDOW:].copy()
        return probs
