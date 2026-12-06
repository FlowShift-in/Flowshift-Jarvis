"""Generation: one candidate response = Gemini stream -> PhraseSegmenter -> Paradee -> PlaybackGate.

Three concurrent tasks per generation:
  reader   - consumes the Gemini stream into a delta queue (so timeouts never cancel the HTTP stream itself),
  segmenter- turns deltas into speakable phrases (with a max-wait flush), feeding a bounded phrase queue,
  speaker  - synthesises phrases in order and offers PCM to the PlaybackGate.

A speculative generation runs with a small look-ahead budget (TTS_AHEAD_PHRASES) until it is released or cancelled,
so speculation never burns unbounded CPU. Every event and frame carries session/turn/generation/revision/sequence ids.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from ..llm.base import ChatMessage
from ..llm.gemini import LLMError
from ..metrics.latency import now
from ..tool_calling.schema import ToolCall
from ..tts.segmenter import Phrase, PhraseSegmenter
from .playback import AudioQueueManager, PlaybackGate, encode_audio_frame

log = logging.getLogger("iris.gen")

MAX_WAIT_S = 0.35            # flush a phrase that has waited this long without punctuation
FIRST_TOKEN_TIMEOUT_S = 12.0
TTS_AHEAD_PHRASES = 2        # phrases a speculative generation may synthesise before it is released
FALLBACK_TEXT = "Sorry, I'm having trouble reaching my language model right now."


@dataclass
class PhraseAudio:
    seq: int
    text: str
    start_sample: int
    samples: int
    speech_samples: int


@dataclass
class GenContext:
    session_id: str
    llm: object
    tts: object
    send_json: Callable[[dict], Awaitable[None]]
    send_bytes: Callable[[bytes], Awaitable[None]]
    audio_queue: AudioQueueManager
    on_finished: Callable[["Generation"], None]
    on_tool_call: Optional[Callable[["Generation", ToolCall], Awaitable[str]]] = None
    voice: str = "af_heart"
    speed: float = 1.0


@dataclass
class Generation:
    ctx: GenContext
    gen_id: int
    turn_id: int
    revision: int
    request_text: str
    history: list[ChatMessage]
    speculative: bool
    trigger: str = "final"
    reply: Callable[[], Awaitable[str]] | None = None
    is_tool: bool = False
    # state
    released: bool = False
    cancelled: bool = False
    cancel_reason: str = ""
    text: str = ""
    llm_done: bool = False
    tts_done: bool = False
    failed: bool = False
    phrases: list = field(default_factory=list)
    total_samples: int = 0
    # timing (server perf_counter seconds)
    t_created: float = field(default_factory=now)
    t_first_token: Optional[float] = None
    t_first_phrase: Optional[float] = None
    t_first_audio_ready: Optional[float] = None
    t_released: Optional[float] = None
    t_first_sent: Optional[float] = None
    tts_first_ms: Optional[float] = None
    synth_ms_total: float = 0.0
    audible_at: Optional[float] = None
    played_samples: int = 0

    def __post_init__(self) -> None:
        self.gate = PlaybackGate(self.gen_id)
        self._released_evt = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self._seq = 0
        self._completed_sent = False
        self._tts_done_sent = False

    # ---------------------------------------------------------------- ids
    def ids(self) -> dict:
        return {"session_id": self.ctx.session_id, "turn_id": self.turn_id, "gen_id": self.gen_id,
                "revision": self.revision}

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        deltas: asyncio.Queue = asyncio.Queue()
        phrases: asyncio.Queue = asyncio.Queue(maxsize=16)
        self._tasks = [asyncio.create_task(self._reader(deltas), name=f"gen{self.gen_id}-reader"),
                       asyncio.create_task(self._segmenter(deltas, phrases), name=f"gen{self.gen_id}-seg"),
                       asyncio.create_task(self._speaker(phrases), name=f"gen{self.gen_id}-tts")]

    async def release(self) -> None:
        """Validated: this generation may now be heard. Flush held text/audio in order.

        Snapshotting the text and the held frames and flipping `released` happen with no await in between, and the
        transport's send_* only enqueue, so nothing produced concurrently can overtake or duplicate the flush."""
        if self.cancelled or self.released:
            return
        text_snapshot = self.text
        held = self.gate.release()
        self.released = True
        self.t_released = now()
        await self.ctx.send_json({"type": "playback.release", **self.ids(), "speculative": self.speculative,
                                  "trigger": self.trigger})
        if text_snapshot:
            await self.ctx.send_json({"type": "llm.delta", **self.ids(), "delta": text_snapshot})
        for frame in held:
            await self._send_frame(frame)
        if self.llm_done:
            await self._send_completed()
        if self.tts_done:
            await self._send_tts_done()
        self._released_evt.set()

    async def cancel(self, reason: str) -> None:
        if self.cancelled:
            return
        self.cancelled = True
        self.cancel_reason = reason
        self.gate.close()
        current = asyncio.current_task()
        for t in self._tasks:
            if t is not current and not t.done():
                t.cancel()
        if self.released:
            await self.ctx.send_json({"type": "playback.cancel", **self.ids(), "reason": reason})

    @property
    def finished(self) -> bool:
        return self.llm_done and self.tts_done

    # ---------------------------------------------------------------- spoken text
    def spoken_text(self, played_samples: int) -> str:
        """What the user actually heard, from the client's played-sample count."""
        words = []
        for p in self.phrases:
            if played_samples >= p.start_sample + p.speech_samples:
                words.append(p.text)
            elif played_samples > p.start_sample:
                frac = (played_samples - p.start_sample) / max(1, p.speech_samples)
                ws = p.text.split()
                k = int(len(ws) * frac)
                if k:
                    words.append(" ".join(ws[:k]) + "...")
                break
            else:
                break
        return " ".join(words)

    # ---------------------------------------------------------------- tasks
    async def _reader(self, deltas: asyncio.Queue) -> None:
        try:
            if self.reply is not None:
                self.is_tool = True
                await self._released_evt.wait()
                reply = await self.reply()
                self.t_first_token = now()
                await deltas.put(("d", reply))
                await deltas.put(("end", None))
                return
            stream = (self.ctx.llm.stream_with_tools(self.history, self.request_text)
                      if self.ctx.on_tool_call is not None and hasattr(self.ctx.llm, "stream_with_tools")
                      else self.ctx.llm.stream(self.history, self.request_text))
            pending_tool: ToolCall | None = None
            async for d in stream:
                if self.cancelled:
                    return
                if self.t_first_token is None:
                    self.t_first_token = now()
                if isinstance(d, ToolCall):
                    pending_tool = d
                    break
                await deltas.put(("d", d))
            if pending_tool is not None:
                self.is_tool = True
                await deltas.put(("hold", None))
                await self._released_evt.wait()
                if self.cancelled:
                    return
                reply = await self.ctx.on_tool_call(self, pending_tool)
                if self.cancelled:
                    return
                if self.text and not self.text[-1].isspace():
                    reply = " " + reply
                await deltas.put(("d", reply))
            await deltas.put(("end", None))
        except asyncio.CancelledError:
            raise
        except LLMError as e:
            await deltas.put(("err", str(e)))
        except Exception as e:  # noqa: BLE001
            log.exception("llm reader failed")
            await deltas.put(("err", f"LLM failure: {e}"))

    async def _segmenter(self, deltas: asyncio.Queue, phrases: asyncio.Queue) -> None:
        seg = PhraseSegmenter()
        first = True
        try:
            while True:
                timeout = FIRST_TOKEN_TIMEOUT_S if first else (MAX_WAIT_S if seg.buf.strip() else None)
                try:
                    kind, val = await asyncio.wait_for(deltas.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    if first:
                        kind, val = "err", f"no response from Gemini within {FIRST_TOKEN_TIMEOUT_S:.0f} s"
                    else:
                        for p in seg.flush_stale():
                            await self._put_phrase(phrases, p)
                        continue
                if kind == "hold":
                    first = False
                elif kind == "d":
                    first = False
                    self.text += val
                    if self.released:
                        await self.ctx.send_json({"type": "llm.delta", **self.ids(), "delta": val})
                    for p in seg.push(val):
                        await self._put_phrase(phrases, p)
                elif kind == "end":
                    for p in seg.flush():
                        await self._put_phrase(phrases, p)
                    break
                else:   # error
                    self.failed = True
                    await self.ctx.send_json({"type": "error", **self.ids(), "code": "llm_error", "message": val,
                                              "recoverable": True})
                    if not self.text.strip():
                        self.text = FALLBACK_TEXT
                        await self._put_phrase(phrases, Phrase(FALLBACK_TEXT, "final"))
                        if self.released:
                            await self.ctx.send_json({"type": "llm.delta", **self.ids(), "delta": FALLBACK_TEXT})
                    else:
                        for p in seg.flush():
                            await self._put_phrase(phrases, p)
                    break
            self.llm_done = True
            if self.released:
                await self._send_completed()
        finally:
            if not self.cancelled:
                await phrases.put(None)

    async def _put_phrase(self, phrases: asyncio.Queue, p: Phrase) -> None:
        if self.t_first_phrase is None:
            self.t_first_phrase = now()
        await phrases.put(p)

    async def _speaker(self, phrases: asyncio.Queue) -> None:
        start = 0
        while True:
            p = await phrases.get()
            if p is None:
                break
            if not self.released and self._seq >= TTS_AHEAD_PHRASES:
                await self._released_evt.wait()             # speculation budget: wait for validation
            if self.released:
                await self.ctx.audio_queue.wait_for_room()  # backpressure toward the browser
            if self.cancelled:
                return
            res = await self.ctx.tts.synthesize(p.text, self.ctx.voice, self.ctx.speed, p.boundary)
            if self.cancelled:
                return
            seq = self._seq
            self._seq += 1
            self.synth_ms_total += res.synth_ms
            if seq == 0:
                self.tts_first_ms = res.synth_ms
                self.t_first_audio_ready = now()
            n = len(res.audio)
            self.phrases.append(PhraseAudio(seq, p.text, start, n, res.speech_samples))
            start += n
            self.total_samples = start
            frame = encode_audio_frame(self.gen_id, seq, res.audio)
            out = self.gate.offer(frame, n / 24000)
            if out is not None:
                await self._send_frame(out)
        self.tts_done = True
        if self.released and not self.cancelled:
            await self._send_tts_done()
        self.ctx.on_finished(self)

    # ---------------------------------------------------------------- send helpers
    async def _send_frame(self, frame: bytes) -> None:
        if self.cancelled:
            return
        if self.t_first_sent is None:
            self.t_first_sent = now()
        await self.ctx.send_bytes(frame)

    async def _send_completed(self) -> None:
        if self._completed_sent:
            return
        self._completed_sent = True
        await self.ctx.send_json({"type": "llm.completed", **self.ids(), "text": self.text, "failed": self.failed})

    async def _send_tts_done(self) -> None:
        if self._tts_done_sent:
            return
        self._tts_done_sent = True
        await self.ctx.send_json({"type": "tts.done", **self.ids(), "chunks": self._seq,
                                  "samples": self.total_samples})

    @property
    def tts_rtf(self) -> Optional[float]:
        audio_s = self.total_samples / 24000
        return (self.synth_ms_total / 1000) / audio_s if audio_s else None
