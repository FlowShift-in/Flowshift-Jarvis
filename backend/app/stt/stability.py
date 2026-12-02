"""TranscriptStabilityManager: turns native streaming passes into a stable prefix + unstable tail with revision ids.

Shruti's native stream reports, per pass, the words it has *committed* (they never change afterwards) and a pending
tail that may still be revised. Committed text is appended to the stable prefix, with defensive removal of words
repeated across a pass boundary; pending text is the unstable suffix and is never used as a confirmed request.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..speculation.text import normalize_words


@dataclass
class TranscriptState:
    utterance_id: int
    stable: str = ""
    unstable: str = ""
    final: str | None = None
    language: str = ""
    revision: int = 0
    stable_since: float = 0.0          # perf_counter time the stable prefix last changed

    @property
    def text(self) -> str:
        if self.final is not None:
            return self.final
        return " ".join(p for p in (self.stable, self.unstable) if p)


def _dedupe_join(stable: str, new: str, max_overlap: int = 4) -> str:
    """Append `new` to `stable`, dropping up to `max_overlap` leading words of `new` that repeat its tail."""
    if not new:
        return stable
    if not stable:
        return new
    a, b = stable.split(), new.split()
    na, nb = normalize_words(stable), normalize_words(new)
    best = 0
    for k in range(1, min(max_overlap, len(na), len(nb)) + 1):
        if na[-k:] == nb[:k]:
            best = k
    return " ".join(a + b[best:]) if best < len(b) else stable


@dataclass
class TranscriptStabilityManager:
    state: TranscriptState = field(default_factory=lambda: TranscriptState(0))

    def reset(self, utterance_id: int, now: float) -> TranscriptState:
        self.state = TranscriptState(utterance_id, stable_since=now)
        return self.state

    def apply(self, committed: str, pending: str, language: str, now: float) -> bool:
        """Apply one streaming pass. Returns True when the visible transcript changed."""
        s = self.state
        before = (s.stable, s.unstable)
        if committed:
            joined = _dedupe_join(s.stable, committed)
            if joined != s.stable:
                s.stable = joined
                s.stable_since = now
        s.unstable = pending
        if language:
            s.language = language
        if (s.stable, s.unstable) != before:
            s.revision += 1
            return True
        return False

    def finalize(self, text: str, language: str) -> TranscriptState:
        s = self.state
        s.final = text
        if language:
            s.language = language
        s.revision += 1
        return s
