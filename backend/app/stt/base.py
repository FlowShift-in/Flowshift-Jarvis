"""Provider-neutral speech-to-text interfaces, so other STT engines can be added without touching the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

import numpy as np


@dataclass
class StreamUpdate:
    """One native streaming pass: words committed by this pass plus the still-unconfirmed tail."""
    committed: str
    pending: str
    language: str
    received_s: float
    pass_ms: float
    final: bool = False


@dataclass
class Transcript:
    text: str
    language: str
    compute_ms: float
    audio_s: float
    words: list = field(default_factory=list)


StreamCallback = Callable[[int, StreamUpdate], None]


class STTProvider(Protocol):
    name: str

    def load(self) -> None: ...
    def warm_up(self) -> None: ...
    async def transcribe(self, audio: np.ndarray, language: Optional[str]) -> Transcript: ...
    def stream_start(self, utterance_id: int, language: Optional[str], on_update: StreamCallback) -> None: ...
    def stream_feed(self, utterance_id: int, samples: np.ndarray) -> None: ...
    def stream_end(self, utterance_id: int) -> None: ...
