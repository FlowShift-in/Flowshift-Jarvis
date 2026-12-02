"""LatencyTracker: real per-turn timings and session aggregates. Nothing here is estimated or hard-coded.

Two clocks are involved and never mixed:
  * server monotonic seconds (time.perf_counter) for server-side stage durations, and
  * the client's epoch-millisecond clock for end-to-end figures (speech end and first audible sample are both
    measured by the browser / benchmark client, so their difference needs no clock synchronisation).
"""
from __future__ import annotations

import statistics
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Optional


def now() -> float:
    return time.perf_counter()


def pct(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


@dataclass
class TurnMetrics:
    turn_id: int
    gen_id: Optional[int] = None
    speculative_hit: Optional[bool] = None
    # client clock (epoch ms)
    speech_end_client_ms: Optional[float] = None       # capture time of the last speech frame
    end_event_client_ms: Optional[float] = None        # client received speech.ended
    audible_client_ms: Optional[float] = None          # first sample presented to the output device (browser estimate)
    # server durations (ms)
    endpoint_delay_ms: Optional[float] = None          # last speech frame processed -> endpoint decided
    stt_final_ms: Optional[float] = None               # final transcript compute time (0 when snapshot reused)
    stt_partial_count: int = 0
    llm_ttft_ms: Optional[float] = None                # request sent -> first text token
    llm_first_phrase_ms: Optional[float] = None        # request sent -> first speakable phrase
    tts_first_ms: Optional[float] = None               # synthesis time of the first phrase
    tts_rtf: Optional[float] = None                    # mean synth_time / audio_time for the generation
    endpoint_to_send_ms: Optional[float] = None        # endpoint decided -> first audio sent to client
    head_start_ms: Optional[float] = None              # how long before endpoint the used generation started
    interrupted: bool = False

    @property
    def e2e_ms(self) -> Optional[float]:
        if self.audible_client_ms is None or self.speech_end_client_ms is None:
            return None
        return self.audible_client_ms - self.speech_end_client_ms

    @property
    def event_to_audio_ms(self) -> Optional[float]:
        if self.audible_client_ms is None or self.end_event_client_ms is None:
            return None
        return self.audible_client_ms - self.end_event_client_ms

    def to_dict(self) -> dict:
        d = asdict(self)
        d["e2e_ms"] = self.e2e_ms
        d["event_to_audio_ms"] = self.event_to_audio_ms
        return d


@dataclass
class LatencyTracker:
    turns: deque = field(default_factory=lambda: deque(maxlen=500))
    speculative_started: int = 0
    speculative_hits: int = 0
    speculative_cancelled: int = 0
    llm_requests: int = 0
    llm_speculative_requests: int = 0
    interruptions: int = 0
    continuations: int = 0
    interruption_latencies_ms: list = field(default_factory=list)
    underruns: int = 0
    stt_partial_ms: deque = field(default_factory=lambda: deque(maxlen=500))

    def turn(self, turn_id: int) -> TurnMetrics:
        for t in reversed(self.turns):
            if t.turn_id == turn_id:
                return t
        t = TurnMetrics(turn_id)
        self.turns.append(t)
        return t

    def summary(self) -> dict:
        e2e = [t.e2e_ms for t in self.turns if t.e2e_ms is not None and not t.interrupted]
        ev = [t.event_to_audio_ms for t in self.turns if t.event_to_audio_ms is not None]
        ttft = [t.llm_ttft_ms for t in self.turns if t.llm_ttft_ms is not None]
        tts = [t.tts_first_ms for t in self.turns if t.tts_first_ms is not None]
        stt = [t.stt_final_ms for t in self.turns if t.stt_final_ms is not None]
        rtf = [t.tts_rtf for t in self.turns if t.tts_rtf is not None]
        last = self.turns[-1].to_dict() if self.turns else None
        decided = self.speculative_hits + self.speculative_cancelled
        return {
            "turns": len(self.turns),
            "e2e_ms": {"median": pct(e2e, .5), "p90": pct(e2e, .9), "p95": pct(e2e, .95), "n": len(e2e),
                        "last": e2e[-1] if e2e else None},
            "event_to_audio_ms": {"median": pct(ev, .5), "p90": pct(ev, .9), "n": len(ev)},
            "llm_ttft_ms": {"median": pct(ttft, .5), "p90": pct(ttft, .9), "last": ttft[-1] if ttft else None},
            "tts_first_ms": {"median": pct(tts, .5), "last": tts[-1] if tts else None},
            "tts_rtf": {"median": pct(rtf, .5)},
            "stt_final_ms": {"median": pct(stt, .5), "last": stt[-1] if stt else None},
            "stt_partial_pass_ms": {"median": pct(list(self.stt_partial_ms), .5)},
            "speculation": {"started": self.speculative_started, "hits": self.speculative_hits,
                            "cancelled": self.speculative_cancelled,
                            "hit_rate": (self.speculative_hits / decided) if decided else None},
            "llm_requests": self.llm_requests, "llm_speculative_requests": self.llm_speculative_requests,
            "interruptions": self.interruptions, "continuations": self.continuations,
            "interruption_ms": {"median": pct(self.interruption_latencies_ms, .5),
                                "all": [round(x, 1) for x in self.interruption_latencies_ms],
                                "last": self.interruption_latencies_ms[-1] if self.interruption_latencies_ms else None},
            "underruns": self.underruns,
            "last_turn": last,
        }

    def reset(self) -> None:
        self.__init__()  # type: ignore[misc]


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {"n": len(values), "min": min(values), "median": statistics.median(values), "mean": statistics.fmean(values),
            "p90": pct(values, .9), "p95": pct(values, .95), "max": max(values)}
