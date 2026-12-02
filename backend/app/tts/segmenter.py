"""PhraseSegmenter: turns streamed LLM text into speakable phrases for incremental TTS.

Rules
* Never split inside a word, a number (3.14, 1,000), an abbreviation (Dr., e.g., U.S.) or an initial.
* The FIRST phrase is released as early as it is linguistically ready: at the first sentence end, or at a clause
  boundary (, ; : dash) once it has >= 2 words - "Hello!" / "Sure," go to TTS immediately.
* Later phrases prefer sentence boundaries; a clause boundary is used once the phrase is long (>= 8 words), and a
  hard word-boundary cut at MAX_CHARS keeps every phrase well inside Paradee's 510-phoneme input limit.
* flush_stale() lets the caller release text that has waited too long without punctuation (max-wait rule).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "u.s", "u.k", "a.m", "p.m",
    "inc", "ltd", "co", "no", "fig", "approx", "dept", "est", "mt", "ft", "jan", "feb", "mar", "apr", "jun", "jul",
    "aug", "sep", "sept", "oct", "nov", "dec", "mon", "tue", "wed", "thu", "fri", "sat", "sun",
}
SENTENCE_END = ".!?…"
CLAUSE = ",;:—–"
MAX_CHARS = 220
FIRST_MIN_WORDS = 2
LATER_CLAUSE_MIN_WORDS = 8
CLOSERS = "\"')”’"
_SKIP = object()


@dataclass
class Phrase:
    text: str
    boundary: str      # "sentence" | "clause" | "cut" | "final"


def clean_for_speech(text: str) -> str:
    """Remove things that should not be pronounced: markdown, URLs, emoji, bullet markers."""
    t = re.sub(r"(https?://|www\.)\S*", "", text)
    t = re.sub(r"[*_`#>|~]+", "", t)
    t = re.sub(r"^\s*[-•]\s+", "", t, flags=re.M)
    t = re.sub(r"[\U0001F000-\U0001FAFF☀-➿️]", "", t)
    t = t.replace("&", " and ")
    return re.sub(r"[ \t]+", " ", t)


class PhraseSegmenter:
    def __init__(self) -> None:
        self.buf = ""
        self.emitted = 0

    def push(self, delta: str) -> list[Phrase]:
        self.buf += delta
        return self._drain(final=False)

    def flush(self) -> list[Phrase]:
        return self._drain(final=True)

    def flush_stale(self, min_words: int = 3) -> list[Phrase]:
        """Max-wait rule: release complete words that have waited too long, keeping a possibly partial last word."""
        b = self.buf
        cut = b.rstrip().rfind(" ")
        if cut <= 0 or len(b[:cut].split()) < min_words:
            return []
        p = self._take(cut, "cut")
        return [p] if isinstance(p, Phrase) else []

    # ---------------------------------------------------------------- internals
    def _drain(self, final: bool) -> list[Phrase]:
        out = []
        while True:
            p = self._next(final)
            if p is None:
                return out
            if isinstance(p, Phrase):
                out.append(p)

    def _take(self, k: int, boundary: str):
        head, self.buf = clean_for_speech(self.buf[:k]).strip(), self.buf[k:].lstrip()
        if not re.search(r"\w", head):
            return _SKIP
        self.emitted += 1
        return Phrase(head, boundary)

    @staticmethod
    def _abbreviation(b: str, i: int) -> bool:
        if b[i] != ".":
            return False
        m = re.search(r"([A-Za-z.]+)\.$", b[: i + 1])
        word = m.group(1).lower() if m else ""
        return word in ABBREVIATIONS or (len(word) == 1 and word.isalpha())

    def _next(self, final: bool):
        b = self.buf
        if not b.strip():
            self.buf = ""
            return None
        first = self.emitted == 0
        n, i = len(b), 0
        while i < n:
            ch = b[i]
            if ch in SENTENCE_END:
                j = i
                while j + 1 < n and (b[j + 1] in SENTENCE_END or b[j + 1] in CLOSERS):
                    j += 1
                if j + 1 >= n:
                    break                                   # cannot tell yet: 3.14 / "..." / e.g.
                if b[j + 1].isspace() and not self._abbreviation(b, i):
                    return self._take(j + 1, "sentence")
                i = j + 1
                continue
            if ch in CLAUSE and i + 1 < n and b[i + 1].isspace():
                words = len(b[: i + 1].split())
                if words >= (FIRST_MIN_WORDS if first else LATER_CLAUSE_MIN_WORDS):
                    return self._take(i + 1, "clause")
            if i >= MAX_CHARS:
                cut = b.rfind(" ", 0, i)
                if cut > 0:
                    return self._take(cut, "cut")
            i += 1
        if final:
            return self._take(len(b), "final")
        return None
