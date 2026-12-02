"""SpeculativeResponseManager: decides when a speculative Gemini request may start, and validates it at end of turn.

Rules (all conservative):
* only stable text is used: a batch transcript of the audio at a pause, or the committed (never-revised) prefix of
  the native stream with an empty pending tail;
* the text must look complete (no trailing conjunction/preposition/auxiliary, no dangling correction cue); while the
  user is still speaking, texts with correction cues ("actually", "I mean", ...) or < 3 words are not used;
* debounced: a candidate is not replaced more often than SPEC_DEBOUNCE_MS;
* budgets: at most SPEC_MAX_PER_TURN requests per utterance and SPEC_MAX_PER_MINUTE per session;
* one live candidate per utterance; starting a new one cancels the previous;
* validation: the candidate's request must equal the final transcript after normalisation (case, punctuation,
  fillers). Anything else is cancelled and its audio discarded - a near match is NOT good enough.
Speculative generations only produce text and audio; there are no side-effecting tools in this system.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from .text import normalize_words, same_request, speculation_allowed


@dataclass
class SpeculativeResponseManager:
    enabled: bool = True
    max_per_turn: int = 3
    max_per_minute: int = 30
    debounce_ms: int = 150
    _turn_counts: dict = field(default_factory=dict)
    _recent: deque = field(default_factory=deque)
    _last_start: float = 0.0

    def may_start(self, turn_id: int, text: str, mid_speech: bool, current_request: str | None) -> tuple[bool, str]:
        if not self.enabled:
            return False, "disabled"
        if not speculation_allowed(text, mid_speech):
            return False, "not_complete"
        if current_request is not None and normalize_words(current_request) == normalize_words(text):
            return False, "same_as_current"
        t = time.monotonic()
        if (t - self._last_start) * 1000 < self.debounce_ms:
            return False, "debounced"
        if self._turn_counts.get(turn_id, 0) >= self.max_per_turn:
            return False, "turn_budget"
        while self._recent and t - self._recent[0] > 60:
            self._recent.popleft()
        if len(self._recent) >= self.max_per_minute:
            return False, "rate_limited"
        return True, "ok"

    def record_start(self, turn_id: int) -> None:
        t = time.monotonic()
        self._last_start = t
        self._recent.append(t)
        self._turn_counts[turn_id] = self._turn_counts.get(turn_id, 0) + 1
        if len(self._turn_counts) > 64:
            for k in sorted(self._turn_counts)[:-32]:
                self._turn_counts.pop(k, None)

    @staticmethod
    def validate(candidate_request: str, final_transcript: str) -> bool:
        return same_request(candidate_request, final_transcript)
