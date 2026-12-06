"""SessionManager: one live voice session - state machine, turn detection, speculation, playback gating, barge-in.

Pipeline per microphone frame (all in memory, nothing blocks the event loop):
  frame -> AudioCaptureManager (pre-roll ring, client clock map) -> Silero VAD (32 ms windows)
        -> utterance audio + Shruti native stream (partials) -> pause snapshot (batch transcript of the audio so far)
        -> speculative Generation (gated) -> endpoint -> final transcript -> validate -> release | cancel + regenerate

Turn-taking rules
* speech starts after VAD_SPEECH_CONFIRM_MS of speech (BARGE_IN_CONFIRM_MS and a higher threshold while Iris is
  audible, so her own echo does not trigger it); the utterance includes VAD_PREROLL_MS of pre-roll;
* at SPEC_PAUSE_MS of silence the audio so far is transcribed (batch, ~50-150 ms); that text decides the endpoint
  timeout (complete / uncertain / incomplete) and may start a speculative response;
* the endpoint fires after the timeout for that verdict; a pause in the middle of a sentence ("what is the capital
  of ...") therefore waits longer, and speech that resumes cancels the speculation;
* continuation: if the user resumes speaking before Iris is audible (or within CONTINUATION_MERGE_MS of her starting),
  the response is cancelled and the two utterances are merged into one request ("open the door ... actually don't");
* barge-in: later speech while Iris is audible interrupts her at once; history keeps only what was actually heard.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Awaitable, Callable, Optional

import numpy as np

from ..audio.capture import AudioCaptureManager, decode_frame, FrameError
from ..config import Settings
from ..engines import Engines
from ..llm.base import ChatMessage
from ..metrics.latency import LatencyTracker, now
from ..pipeline.generation import GenContext, Generation
from ..pipeline.playback import AudioQueueManager
from ..speculation.manager import SpeculativeResponseManager
from ..speculation.text import completeness, normalize_words
from ..stt.base import StreamUpdate
from ..stt.stability import TranscriptStabilityManager
from ..tool_calling.controller import ToolError, run_tool
from ..tool_calling.schema import ToolCall
from ..tool_calling.tool import find_tool
from ..tts.paradee_tts import FEMALE_VOICES

log = logging.getLogger("iris.session")
SR = 16000
WIN_MS = 32.0
VAD_SENSITIVITY = {"low": 0.7, "medium": 0.5, "high": 0.35}


class State(str, Enum):
    OFFLINE = "OFFLINE"
    INITIALIZING = "INITIALIZING"
    READY = "READY"
    LISTENING = "LISTENING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"
    MUTED = "MUTED"
    ERROR = "ERROR"


@dataclass
class Snapshot:
    text: str
    language: str
    covered: int              # last speech sample included when the snapshot was taken
    compute_ms: float


@dataclass
class Utterance:
    turn_id: int
    start_sample: int
    onset_client_ms: Optional[float]
    audio: list = field(default_factory=list)
    n: int = 0
    last_speech_sample: int = 0
    t_last_speech: float = field(default_factory=now)
    silence_ms: float = 0.0
    paused: bool = False
    held: list = field(default_factory=list)
    snapshot: Optional[Snapshot] = None
    snapshot_task: Optional[asyncio.Task] = None
    verdict: str = "unknown"
    prefix_audio: Optional[np.ndarray] = None     # merged earlier utterance (continuation)
    prefix_text: str = ""
    revisions: int = 0
    ended: bool = False

    def samples(self, upto_sample: Optional[int] = None) -> np.ndarray:
        a = np.concatenate(self.audio) if self.audio else np.zeros(0, np.float32)
        if upto_sample is not None:
            a = a[: max(0, upto_sample - self.start_sample)]
        if self.prefix_audio is not None:
            a = np.concatenate([self.prefix_audio, a])
        return a


@dataclass
class SessionConfig:
    voice: str = "af_heart"
    speed: float = 1.0
    language: str = "auto"            # auto | en
    vad_sensitivity: str = "medium"   # low | medium | high
    speculative: bool = True

    def apply(self, d: dict) -> None:
        if d.get("voice") in FEMALE_VOICES:
            self.voice = d["voice"]
        if isinstance(d.get("speed"), (int, float)):
            self.speed = float(min(1.4, max(0.7, d["speed"])))
        if d.get("language") in ("auto", "en"):
            self.language = d["language"]
        if d.get("vad_sensitivity") in VAD_SENSITIVITY:
            self.vad_sensitivity = d["vad_sensitivity"]
        if isinstance(d.get("speculative"), bool):
            self.speculative = d["speculative"]


class SessionManager:
    def __init__(self, engines: Engines, settings: Settings,
                 send_json: Callable[[dict], Awaitable[None]], send_bytes: Callable[[bytes], Awaitable[None]],
                 *, open_browser: bool = False):
        self.engines, self.settings = engines, settings
        self.open_browser = open_browser
        self._send_json_raw, self._send_bytes_raw = send_json, send_bytes
        self.session_id = uuid.uuid4().hex[:12]
        self.cfg = SessionConfig(voice=settings.tts_voice, speed=settings.tts_speed, speculative=settings.speculative)
        self.metrics = LatencyTracker()
        self.spec = SpeculativeResponseManager(settings.speculative, settings.spec_max_per_turn,
                                               settings.spec_max_per_minute, settings.spec_debounce_ms)
        self.audio_queue = AudioQueueManager()
        self.stability = TranscriptStabilityManager()
        self.capture = AudioCaptureManager()
        self.vad = engines.vad.stream() if engines.vad else None
        self.active_session = False
        self.muted = False
        self.history: list[ChatMessage] = []
        self.turn_counter = 0
        self.gen_counter = 0
        self.utterance: Optional[Utterance] = None
        self.finalizing: Optional[Utterance] = None
        self.finalize_task: Optional[asyncio.Task] = None
        self.candidate: Optional[Generation] = None
        self.active: Optional[Generation] = None
        self.last_turn: Optional[Utterance] = None
        self._vad_pos = 0
        self._run_ms = 0.0
        self._run_start = 0
        self._state = State.READY
        self._interrupted_until = 0.0
        self._t_endpoint: dict[int, float] = {}
        self._barge_onset: dict[int, float] = {}
        self._evt_seq = 0
        self._closed = False
        self.loop = asyncio.get_running_loop()

    # ================================================================ transport
    async def send(self, msg: dict) -> None:
        if self._closed:
            return
        self._evt_seq += 1
        msg.setdefault("session_id", self.session_id)
        msg["seq"] = self._evt_seq
        await self._send_json_raw(msg)

    async def _send_bytes(self, b: bytes) -> None:
        if not self._closed:
            await self._send_bytes_raw(b)

    def _ctx(self) -> GenContext:
        return GenContext(self.session_id, self.engines.llm, self.engines.tts, self.send, self._send_bytes,
                          self.audio_queue, self._on_generation_finished, self._run_tool,
                          self.cfg.voice, self.cfg.speed)

    # ================================================================ state
    def compute_state(self) -> State:
        if not self.active_session:
            return State.READY
        if time.monotonic() < self._interrupted_until:
            return State.INTERRUPTED
        a = self.active
        if a is not None and a.audible_at is not None and not a.cancelled:
            return State.SPEAKING
        if self.muted:
            return State.MUTED
        if self.finalizing is not None or (a is not None and not a.cancelled):
            return State.PROCESSING
        return State.LISTENING

    async def publish_state(self, force: bool = False) -> None:
        st = self.compute_state()
        if st != self._state or force:
            self._state = st
            gens = [g for g in (self.candidate, self.active) if g is not None and not g.cancelled]
            await self.send({"type": "state", "state": st.value, "muted": self.muted, "flags": {
                "user_speaking": self.utterance is not None,
                "stt": self.utterance is not None or self.finalizing is not None,
                "llm": any(not g.llm_done for g in gens),
                "tts": any(not g.tts_done for g in gens),
                "speculating": self.candidate is not None and not self.candidate.cancelled and not self.candidate.released,
            }})

    # ================================================================ control messages
    async def start(self, config: dict) -> None:
        if not self.engines.ready:
            await self.send({"type": "error", "code": "not_ready", "recoverable": True,
                             "message": "Iris is not ready: " + (self.engines.status().get("error") or {}).get("message", "still initialising")})
            return
        self.cfg.apply(config or {})
        self.spec.enabled = self.cfg.speculative
        self.active_session = True
        self.muted = False
        self.vad.reset()
        self._vad_pos = 0
        self.capture = AudioCaptureManager()
        self.engines.llm.start_keepalive()
        await self.send({"type": "session.ready", "config": self.cfg.__dict__,
                         "models": self.engines.status()["models"],
                         "audio": {"input_rate": SR, "output_rate": 24000}})
        await self.publish_state(force=True)

    async def update(self, config: dict) -> None:
        self.cfg.apply(config or {})
        self.spec.enabled = self.cfg.speculative
        await self.send({"type": "session.updated", "config": self.cfg.__dict__})

    async def stop(self, reason: str = "stopped") -> None:
        """Release everything: no response may continue after the user stops the session."""
        self.active_session = False
        await self._abort_utterance()
        if self.finalize_task and not self.finalize_task.done():
            self.finalize_task.cancel()
        self.finalizing = None
        for g in (self.candidate, self.active):
            if g is not None:
                await g.cancel(reason)
        self.candidate = self.active = None
        self.capture.clear()
        if self.engines.llm:
            self.engines.llm.stop_keepalive()
        await self.publish_state(force=True)

    async def close(self) -> None:
        await self.stop("disconnected")
        self._closed = True

    async def set_muted(self, muted: bool) -> None:
        self.muted = muted
        if muted:
            await self._abort_utterance()
        else:
            self.vad.reset()
            self._run_ms = 0
        await self.publish_state(force=True)

    async def clear_conversation(self) -> None:
        if self.active is not None and (self.active.reply is not None or self.active.is_tool):
            await self.active.cancel("conversation_cleared")
            self.active = None
        self.history.clear()
        self.last_turn = None
        self.capture.clear()
        self.metrics.reset()
        await self.send({"type": "conversation.cleared"})
        await self.publish_state()

    async def _abort_utterance(self) -> None:
        u = self.utterance
        if u is not None:
            self.utterance = None
            self.engines.stt.stream_end(u.turn_id)
            if u.snapshot_task:
                u.snapshot_task.cancel()
            if self.candidate is not None and self.candidate.turn_id == u.turn_id and not self.candidate.released:
                await self._cancel_candidate("aborted")
            await self.send({"type": "speech.aborted", "turn_id": u.turn_id})

    # ================================================================ playback reports from the client
    async def on_playback(self, msg: dict) -> None:
        kind, gid = msg["type"], msg.get("gen_id")
        if msg.get("buffered_ms") is not None:
            self.audio_queue.report(msg["buffered_ms"])
        g = self.active if self.active is not None and self.active.gen_id == gid else None
        if kind == "playback.started" and g is not None:
            g.audible_at = now()
            tm = self.metrics.turn(g.turn_id)
            tm.audible_client_ms = msg.get("audible_ms")
            tm.end_event_client_ms = msg.get("end_event_ms")
            self._fill_metrics(g)
            await self.publish_state()
            await self.send({"type": "metrics.update", "summary": self.metrics.summary()})
        elif kind == "playback.progress" and g is not None:
            g.played_samples = int(msg.get("played_samples") or g.played_samples)
        elif kind == "playback.ended" and g is not None:
            played = msg.get("played_samples")
            g.played_samples = int(played if played is not None else g.total_samples)
            if g.finished:
                await self._complete_active(g)
        elif kind == "playback.stopped":
            onset = self._barge_onset.pop(gid, None)
            if onset is not None and msg.get("stopped_ms"):
                self.metrics.interruption_latencies_ms.append(msg["stopped_ms"] - onset)
                await self.send({"type": "metrics.update", "summary": self.metrics.summary()})
        elif kind == "playback.underrun":
            self.metrics.underruns += 1

    async def _complete_active(self, g: Generation) -> None:
        if self.active is not g:
            return
        if not g.failed and g.text.strip():
            self.history.append(ChatMessage("assistant", g.text.strip()))
        elif g.failed and self.history and self.history[-1].role == "user":
            self.history.pop()
        self.active = None
        self._trim_history()
        await self.publish_state()
        await self.send({"type": "turn.completed", "turn_id": g.turn_id, "gen_id": g.gen_id,
                         "metrics": self.metrics.turn(g.turn_id).to_dict()})
        await self.send({"type": "metrics.update", "summary": self.metrics.summary()})

    def _on_generation_finished(self, g: Generation) -> None:
        # Safety net: if the client never confirms playback end (tab hidden, lost message), finish the turn anyway.
        if g is self.active:
            delay = g.total_samples / 24000 + 4.0

            async def watchdog():
                await asyncio.sleep(delay)
                if self.active is g:
                    await self._complete_active(g)
            asyncio.create_task(watchdog())
        asyncio.create_task(self.publish_state())

    def _fill_metrics(self, g: Generation) -> None:
        tm = self.metrics.turn(g.turn_id)
        tm.gen_id = g.gen_id
        if g.t_first_token:
            tm.llm_ttft_ms = (g.t_first_token - g.t_created) * 1000
        if g.t_first_phrase:
            tm.llm_first_phrase_ms = (g.t_first_phrase - g.t_created) * 1000
        tm.tts_first_ms = g.tts_first_ms
        tm.tts_rtf = g.tts_rtf
        te = self._t_endpoint.get(g.turn_id)
        if te is not None:
            tm.head_start_ms = (te - g.t_created) * 1000
            if g.t_first_sent:
                tm.endpoint_to_send_ms = (g.t_first_sent - te) * 1000

    # ================================================================ audio path
    async def on_audio(self, data: bytes) -> None:
        if not self.active_session or self.muted:
            return
        try:
            ts, pcm = decode_frame(data)
        except FrameError as e:
            await self.send({"type": "error", "code": "bad_frame", "message": str(e), "recoverable": True})
            return
        start = self.capture.push(ts, pcm)
        u = self.utterance
        if u is not None:
            u.audio.append(pcm)
            u.n += len(pcm)
            if u.paused:
                u.held.append(pcm)
            else:
                self.engines.stt.stream_feed(u.turn_id, pcm)
        for prob in self.vad.process(pcm):
            self._vad_pos += 512
            await self._on_window(prob, self._vad_pos)

    def _barge_mode(self) -> bool:
        a = self.active
        return a is not None and a.audible_at is not None and not a.cancelled

    async def _on_window(self, prob: float, end_sample: int) -> None:
        thr = VAD_SENSITIVITY.get(self.cfg.vad_sensitivity, self.settings.vad_threshold)
        confirm = self.settings.vad_speech_confirm_ms
        if self._barge_mode():
            thr = max(thr, self.settings.barge_in_threshold)
            confirm = self.settings.barge_in_confirm_ms
        neg = max(0.15, thr - 0.15)
        u = self.utterance
        if u is None:
            if prob >= thr:
                if self._run_ms == 0:
                    self._run_start = end_sample - 512
                self._run_ms += WIN_MS
                if self._run_ms >= confirm:
                    self._run_ms = 0
                    await self._start_utterance(self._run_start)
            elif prob < neg:
                self._run_ms = 0
            return
        # inside an utterance: speech >= thr; silence < neg; in between keeps the current run (Silero hysteresis)
        if prob >= thr:
            if u.paused and u.silence_ms >= self.settings.spec_pause_ms:
                await self._on_resume(u)
            u.silence_ms = 0.0
            u.last_speech_sample = end_sample
            u.t_last_speech = now()
            if (u.n / SR) > self.settings.max_utterance_s:
                await self._endpoint(u, forced=True)
            return
        if prob >= neg and u.silence_ms == 0.0:
            return
        u.silence_ms += WIN_MS
        if not u.paused and u.silence_ms >= self.settings.spec_pause_ms:
            self._on_pause(u)
        await self._check_endpoint(u)

    # ---------------------------------------------------------------- utterance lifecycle
    async def _start_utterance(self, speech_start: int) -> None:
        preroll = SR * self.settings.vad_preroll_ms // 1000
        prefix_audio, prefix_text = None, ""
        onset_ts = self.capture.client_ts(speech_start)
        a = self.active
        # 1) still finalising the previous utterance, or its answer has not been heard yet -> continuation (merge)
        merge_from: Optional[Utterance] = None
        if self.finalizing is not None:
            merge_from = self.finalizing
            if self.finalize_task:
                self.finalize_task.cancel()
            self.finalizing = None
            await self._cancel_candidate("continuation")
        elif a is not None and a.reply is None and not a.is_tool and not a.cancelled and self.last_turn is not None and a.turn_id == self.last_turn.turn_id and (
                a.audible_at is None or (now() - a.audible_at) * 1000 < self.settings.continuation_merge_ms):
            merge_from = self.last_turn
            if a.audible_at is not None:
                self._barge_onset[a.gen_id] = onset_ts or 0
            await a.cancel("continuation")
            self.active = None
            if self.history and self.history[-1].role == "user":
                self.history.pop()
            self.metrics.turn(a.turn_id).interrupted = True
        elif a is not None and not a.cancelled:
            # 2) barge-in: Iris is audible -> stop her now, keep only what was heard
            heard = a.spoken_text(a.played_samples)
            self._barge_onset[a.gen_id] = onset_ts or 0
            await a.cancel("interrupted")
            self.active = None
            self.history.append(ChatMessage("assistant", (heard + " [interrupted]") if heard else "[interrupted before speaking]"))
            self.metrics.interruptions += 1
            self.metrics.turn(a.turn_id).interrupted = True
            self._interrupted_until = time.monotonic() + 0.35
            await self.send({"type": "response.interrupted", "turn_id": a.turn_id, "gen_id": a.gen_id, "heard": heard})
            asyncio.get_running_loop().call_later(0.4, lambda: asyncio.ensure_future(self.publish_state()))
        if merge_from is not None:
            self.metrics.continuations += 1
            gap = np.zeros(SR * 3 // 10, np.float32)
            prev = merge_from.samples(merge_from.last_speech_sample + SR // 10)
            prefix_audio = np.concatenate([prev, gap])
            st = self.stability.state
            prefix_text = (st.final or st.text) if st.utterance_id == merge_from.turn_id else ""
        if self.candidate is not None and not self.candidate.released:
            await self._cancel_candidate("new_utterance")

        self.turn_counter += 1
        u = Utterance(self.turn_counter, start_sample=max(0, speech_start - preroll), onset_client_ms=onset_ts,
                      prefix_audio=prefix_audio, prefix_text=prefix_text)
        init = self.capture.since(u.start_sample)
        u.start_sample = self.capture.total - len(init)
        u.audio.append(init)
        u.n = len(init)
        u.last_speech_sample = self.capture.total
        self.utterance = u
        self.stability.reset(u.turn_id, now())
        lang = None if self.cfg.language == "auto" else self.cfg.language
        self.engines.stt.stream_start(u.turn_id, lang, self._stream_cb)
        self.engines.stt.stream_feed(u.turn_id, init)
        await self.send({"type": "speech.started", "turn_id": u.turn_id, "onset_ms": onset_ts,
                         "merged_into_previous": merge_from is not None, "prefix_text": prefix_text})
        await self.publish_state()

    def _on_pause(self, u: Utterance) -> None:
        u.paused = True
        self.engines.stt.stream_flush(u.turn_id)
        if u.snapshot_task and not u.snapshot_task.done():
            u.snapshot_task.cancel()
        covered = u.last_speech_sample
        audio = u.samples()
        u.snapshot_task = asyncio.create_task(self._snapshot(u, audio, covered))

    async def _snapshot(self, u: Utterance, audio: np.ndarray, covered: int) -> None:
        lang = None if self.cfg.language == "auto" else self.cfg.language
        try:
            tr = await self.engines.stt.transcribe(audio, lang)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            log.warning("snapshot transcription failed: %s", e)
            return
        if self.utterance is not u or u.last_speech_sample != covered:
            return                                   # speech resumed meanwhile: stale
        u.snapshot = Snapshot(tr.text, tr.language, covered, tr.compute_ms)
        u.verdict = completeness(tr.text)
        u.revisions += 1
        self.stability.state.stable, self.stability.state.unstable = tr.text, ""
        self.stability.state.revision += 1
        await self.send({"type": "stt.partial", "turn_id": u.turn_id, "revision": self.stability.state.revision,
                         "stable": tr.text, "unstable": "", "source": "pause", "language": tr.language})
        ok, why = self.spec.may_start(u.turn_id, tr.text, mid_speech=False,
                                      current_request=self.candidate.request_text if self.candidate and not self.candidate.cancelled else None)
        if ok:
            await self._start_candidate(u, tr.text, "pause")
        await self._check_endpoint(u)

    async def _on_resume(self, u: Utterance) -> None:
        u.paused = False
        for pcm in u.held:
            self.engines.stt.stream_feed(u.turn_id, pcm)
        u.held.clear()
        if u.snapshot_task and not u.snapshot_task.done():
            u.snapshot_task.cancel()
        u.snapshot = None
        u.verdict = "unknown"
        if self.candidate is not None and self.candidate.turn_id == u.turn_id and not self.candidate.released:
            await self._cancel_candidate("speech_resumed")

    def _required_silence_ms(self, u: Utterance) -> Optional[float]:
        s = self.settings
        if u.snapshot is None:
            # wait for the pause transcript unless the silence is already long
            return s.vad_end_silence_incomplete_ms if u.silence_ms >= s.vad_end_silence_incomplete_ms else None
        return {"complete": s.vad_end_silence_ms, "uncertain": s.vad_end_silence_uncertain_ms}.get(
            u.verdict, s.vad_end_silence_incomplete_ms)

    async def _check_endpoint(self, u: Utterance) -> None:
        if u.ended or self.utterance is not u:
            return
        req = self._required_silence_ms(u)
        if req is not None and u.silence_ms >= req:
            await self._endpoint(u)

    async def _endpoint(self, u: Utterance, forced: bool = False) -> None:
        if u.ended:
            return
        u.ended = True
        self.utterance = None
        self.finalizing = u
        t_end = now()
        self._t_endpoint[u.turn_id] = t_end
        tm = self.metrics.turn(u.turn_id)
        tm.speech_end_client_ms = self.capture.client_ts(u.last_speech_sample)
        tm.endpoint_delay_ms = (t_end - u.t_last_speech) * 1000
        self.engines.stt.stream_end(u.turn_id)
        await self.send({"type": "speech.ended", "turn_id": u.turn_id, "speech_end_ms": tm.speech_end_client_ms,
                         "verdict": u.verdict, "forced": forced})
        self.finalize_task = asyncio.create_task(self._finalize(u))
        await self.publish_state()

    async def _finalize(self, u: Utterance) -> None:
        tm = self.metrics.turn(u.turn_id)
        lang = None if self.cfg.language == "auto" else self.cfg.language
        if u.snapshot is not None and u.snapshot.covered == u.last_speech_sample:
            # The speech content is identical to the pause snapshot (only silence followed), so its transcript IS
            # the final transcript of this audio. No second pass is needed.
            text, language, tm.stt_final_ms = u.snapshot.text, u.snapshot.language, 0.0
        else:
            try:
                tr = await self.engines.stt.transcribe(u.samples(u.last_speech_sample + SR // 5), lang)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                await self.send({"type": "error", "code": "stt_error", "message": str(e), "recoverable": True})
                self.finalizing = None
                await self.publish_state()
                return
            text, language, tm.stt_final_ms = tr.text, tr.language, tr.compute_ms
        if self.finalizing is not u:
            return
        self.stability.finalize(text, language)
        if not normalize_words(text):
            self.finalizing = None
            await self._cancel_candidate("empty_transcript")
            await self.send({"type": "stt.final", "turn_id": u.turn_id, "text": text, "language": language,
                             "ignored": True})
            await self.publish_state()
            return
        await self.send({"type": "stt.final", "turn_id": u.turn_id, "text": text, "language": language,
                         "revision": self.stability.state.revision})
        c = self.candidate
        call = find_tool(text)
        if call is not None:
            await self._cancel_candidate("tool_call")
            gen = self._new_generation(u, text, speculative=False, trigger="tool", call=call)
            tm.speculative_hit = False
        elif c is not None and c.turn_id == u.turn_id and not c.cancelled and self.spec.validate(c.request_text, text):
            gen = c
            self.candidate = None
            self.metrics.speculative_hits += 1
            tm.speculative_hit = True
        else:
            if c is not None and not c.cancelled:
                await self._cancel_candidate("mismatch")
            gen = self._new_generation(u, text, speculative=False, trigger="final")
            tm.speculative_hit = False
        self.finalizing = None
        self.last_turn = u
        self.active = gen
        self.history.append(ChatMessage("user", text))
        await gen.release()
        self._fill_metrics(gen)
        await self.publish_state()

    # ---------------------------------------------------------------- generations
    def _history_for_llm(self) -> list[ChatMessage]:
        msgs = self.history[-2 * self.settings.gemini_history_turns:]
        merged: list[ChatMessage] = []
        for m in msgs:                                   # Gemini expects alternating roles
            if merged and merged[-1].role == m.role:
                merged[-1] = ChatMessage(m.role, merged[-1].text + "\n" + m.text)
            else:
                merged.append(m)
        while merged and merged[0].role != "user":
            merged.pop(0)
        if merged and merged[-1].role == "user":        # the new request follows: fold a dangling user message in
            last = merged.pop()
            merged.append(ChatMessage("assistant", "[no reply]"))
            merged.insert(len(merged) - 1, last)
        return merged

    def _trim_history(self) -> None:
        keep = 2 * self.settings.gemini_history_turns + 2
        if len(self.history) > keep:
            del self.history[: len(self.history) - keep]

    def _new_generation(self, u: Utterance, text: str, speculative: bool, trigger: str,
                        call: ToolCall | None = None) -> Generation:
        self.gen_counter += 1
        u.revisions += 1
        g = Generation(self._ctx(), self.gen_counter, u.turn_id, u.revisions, text, self._history_for_llm(),
                       speculative, trigger)
        if call is not None:
            g.is_tool = True
            g.reply = lambda: self._run_tool(g, call)
        else:
            self.metrics.llm_requests += 1
        if speculative:
            self.metrics.llm_speculative_requests += 1
            self.metrics.speculative_started += 1
        g.start()
        return g

    async def _run_tool(self, gen: Generation, call: ToolCall) -> str:
        event = {**gen.ids(), "tool": call.name, "query": call.query}
        await self.send({**event, "type": "tool.started"})
        try:
            result = await run_tool(call, open_browser=self.open_browser)
        except ToolError as exc:
            message = str(exc)
            await self.send({**event, "type": "tool.failed", "message": message})
            return message
        await self.send({**event, "type": "tool.completed", "data": result.data.model_dump(mode="json")})
        return result.speech

    async def _start_candidate(self, u: Utterance, text: str, trigger: str) -> None:
        if find_tool(text) is not None:
            return
        if self.candidate is not None and not self.candidate.released:
            await self._cancel_candidate("superseded")
        self.spec.record_start(u.turn_id)
        self.candidate = self._new_generation(u, text, speculative=True, trigger=trigger)
        await self.send({"type": "speculation.started", "turn_id": u.turn_id, "gen_id": self.candidate.gen_id,
                         "revision": self.candidate.revision, "trigger": trigger})
        await self.publish_state()

    async def _cancel_candidate(self, reason: str) -> None:
        c = self.candidate
        if c is None:
            return
        self.candidate = None
        if not c.cancelled and not c.released:
            await c.cancel(reason)
            self.metrics.speculative_cancelled += 1
            await self.send({"type": "speculation.cancelled", "turn_id": c.turn_id, "gen_id": c.gen_id,
                             "reason": reason})

    # ---------------------------------------------------------------- native stream partials (worker thread)
    def _stream_cb(self, uid: int, upd: StreamUpdate) -> None:
        self.loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._on_stream(uid, upd)))

    async def _on_stream(self, uid: int, upd: StreamUpdate) -> None:
        u = self.utterance
        if upd.final or u is None or u.turn_id != uid or u.paused:
            return
        if upd.pass_ms:
            self.metrics.stt_partial_ms.append(upd.pass_ms)
            self.metrics.turn(uid).stt_partial_count += 1
        if not self.stability.apply(upd.committed, upd.pending, upd.language, now()):
            return
        st = self.stability.state
        stable = (u.prefix_text + " " + st.stable).strip()
        await self.send({"type": "stt.partial", "turn_id": uid, "revision": st.revision, "stable": stable,
                         "unstable": st.unstable, "source": "stream", "language": st.language})
        if not st.unstable and st.stable:
            ok, _ = self.spec.may_start(uid, stable, mid_speech=True,
                                        current_request=self.candidate.request_text if self.candidate and not self.candidate.cancelled else None)
            if ok:
                await self._start_candidate(u, stable, "partial")
