"""ShrutiSTTAdapter: Shruti (udgamlabs/Shruti, shruti.cact, 4-bit) on the official Cactus engine (cactus-compute).

Streaming uses the engine's NATIVE streaming interface (cactus.Whistle.stream -> cactus_stream_transcribe_process),
which takes ~0.25-1 s chunks and returns the words it has committed plus an unconfirmed "pending" tail. No rolling
window emulation is used.

All engine calls run on ONE dedicated worker thread, so inference never blocks the asyncio loop. The worker takes
commands from a priority queue: batch transcriptions (speculation snapshots, final transcripts) jump ahead of queued
stream chunks, because they sit on the critical path of a response. While a stream is open, the chunk iterator that
Whistle.stream pulls from services batch jobs between chunks (the engine allows other calls between stream chunks).
"""
from __future__ import annotations

import asyncio
import hashlib
import itertools
import logging
import os
import queue
import threading
import time
from typing import Optional

import numpy as np

from .base import StreamCallback, StreamUpdate, Transcript

log = logging.getLogger("iris.stt")

_PRI_BATCH, _PRI_CONTROL, _PRI_CHUNK = 0, 1, 2


class ShrutiSTTAdapter:
    name = "shruti"

    def __init__(self, repo_id: str, filename: str, sha256: str, chunk_ms: int = 500, threads: int = 0):
        self.repo_id, self.filename, self.sha256 = repo_id, filename, sha256
        self.chunk_samples = int(16000 * chunk_ms / 1000)
        self.threads = threads
        self.model = None
        self.model_path: Optional[str] = None
        self.engine_version: Optional[str] = None
        self._q: "queue.PriorityQueue" = queue.PriorityQueue()
        self._seq = itertools.count()
        self._thread: Optional[threading.Thread] = None
        self._streams: dict[int, dict] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- setup
    def download(self) -> str:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(self.repo_id, self.filename)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if self.sha256 and h.hexdigest() != self.sha256:
            raise RuntimeError(f"{self.filename} sha256 {h.hexdigest()} does not match the released file {self.sha256}")
        self.model_path = path
        return path

    def load(self) -> None:
        os.environ.setdefault("CACTUS_TELEMETRY", "0")
        import cactus
        from cactus import Whistle
        if self.model_path is None:
            self.download()
        self.engine_version = cactus.__version__
        if self.threads:
            cactus.set_threads(self.threads)
        self.model = Whistle(self.model_path)          # loaded once, kept warm for the process lifetime
        self._thread = threading.Thread(target=self._worker, name="shruti-worker", daemon=True)
        self._thread.start()

    def warm_up(self) -> None:
        """Exercise both batch and native streaming paths once so the first real turn pays no first-call cost."""
        rng = np.random.default_rng(0)
        t = np.arange(16000) / 16000
        audio = (0.05 * np.sin(2 * np.pi * 220 * t) + 0.01 * rng.standard_normal(16000)).astype(np.float32)
        self._call_sync(audio, None)
        done = threading.Event()
        self.stream_start(-1, None, lambda _u, upd: done.set() if upd.final else None)
        self.stream_feed(-1, audio)
        self.stream_end(-1)
        done.wait(30)

    # ---------------------------------------------------------------- batch
    def _call_sync(self, audio: np.ndarray, language: Optional[str]) -> Transcript:
        ev = threading.Event()
        box: dict = {}
        self._q.put((_PRI_BATCH, next(self._seq), ("batch", audio, language, (ev, box))))
        ev.wait()
        if "error" in box:
            raise box["error"]
        return box["result"]

    async def transcribe(self, audio: np.ndarray, language: Optional[str]) -> Transcript:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._q.put((_PRI_BATCH, next(self._seq), ("batch", np.ascontiguousarray(audio, np.float32), language, (loop, fut))))
        return await fut

    def _run_batch(self, audio, language, reply) -> None:
        try:
            t = time.perf_counter()
            r = self.model.transcribe(audio, language=language)
            res = Transcript(text=(r.get("text") or "").strip(), language=r.get("language", ""),
                             compute_ms=(time.perf_counter() - t) * 1000, audio_s=len(audio) / 16000)
            out = ("result", res)
        except Exception as e:  # noqa: BLE001 - reported to the caller
            out = ("error", e)
        if isinstance(reply[0], threading.Event):
            reply[1][out[0]] = out[1]
            reply[0].set()
        else:
            loop, fut = reply

            def _set():
                if not fut.done():
                    (fut.set_result if out[0] == "result" else fut.set_exception)(out[1])
            loop.call_soon_threadsafe(_set)

    # ---------------------------------------------------------------- streaming
    def stream_start(self, utterance_id: int, language: Optional[str], on_update: StreamCallback) -> None:
        with self._lock:
            self._streams[utterance_id] = {"buf": [], "n": 0, "cb": on_update, "lang": language}
        self._q.put((_PRI_CONTROL, next(self._seq), ("start", utterance_id)))

    def stream_feed(self, utterance_id: int, samples: np.ndarray) -> None:
        with self._lock:
            st = self._streams.get(utterance_id)
            if st is None:
                return
            st["buf"].append(samples)
            st["n"] += len(samples)
            if st["n"] < self.chunk_samples:
                return
            chunk = np.concatenate(st["buf"]).astype(np.float32)
            st["buf"], st["n"] = [], 0
        self._q.put((_PRI_CHUNK, next(self._seq), ("chunk", utterance_id, chunk)))

    def stream_end(self, utterance_id: int, flush: bool = False) -> None:
        with self._lock:
            st = self._streams.get(utterance_id)
            if st is not None and flush and st["n"]:
                chunk = np.concatenate(st["buf"]).astype(np.float32)
                st["buf"], st["n"] = [], 0
                self._q.put((_PRI_CHUNK, next(self._seq), ("chunk", utterance_id, chunk)))
        # ends are ordered after the chunks already queued for this utterance
        self._q.put((_PRI_CHUNK, next(self._seq), ("end", utterance_id)))

    def stream_flush(self, utterance_id: int) -> None:
        """Send buffered samples now (at a pause) so partials catch up with everything said so far."""
        with self._lock:
            st = self._streams.get(utterance_id)
            if st is None or not st["n"]:
                return
            chunk = np.concatenate(st["buf"]).astype(np.float32)
            st["buf"], st["n"] = [], 0
        self._q.put((_PRI_CHUNK, next(self._seq), ("chunk", utterance_id, chunk)))

    def stream_discard_pending(self, utterance_id: int) -> None:
        """Drop buffered (not yet sent) samples, e.g. silence after a pause, so the engine stays idle."""
        with self._lock:
            st = self._streams.get(utterance_id)
            if st is not None:
                st["buf"], st["n"] = [], 0

    # ---------------------------------------------------------------- worker
    def _worker(self) -> None:
        while True:
            _, _, cmd = self._q.get()
            kind = cmd[0]
            if kind == "batch":
                self._run_batch(*cmd[1:])
            elif kind == "start":
                self._run_stream(cmd[1])
            # stray chunks/ends for streams that never started are ignored

    def _run_stream(self, uid: int) -> None:
        with self._lock:
            st = self._streams.get(uid)
        if st is None:
            return
        cb, lang = st["cb"], st["lang"]

        def chunks():
            while True:
                pri, seq, cmd = self._q.get()
                kind = cmd[0]
                if kind == "batch":
                    self._run_batch(*cmd[1:])
                elif kind == "chunk":
                    if cmd[1] == uid:
                        yield cmd[2]
                elif kind == "end":
                    if cmd[1] == uid:
                        return
                elif kind == "start":
                    # a new stream before this one ended (should not happen): end this one, run that next
                    self._q.put((pri, seq, cmd))
                    return

        try:
            for r in self.model.stream(chunks(), language=lang):
                upd = StreamUpdate(committed=(r.get("text") or "").strip(), pending=(r.get("pending") or "").strip(),
                                   language=r.get("language", ""), received_s=float(r.get("received", 0.0)),
                                   pass_ms=float(r.get("pass_ms", 0.0)), final=False)
                self._emit(uid, cb, upd)
        except Exception:  # noqa: BLE001
            log.exception("shruti stream failed")
        self._emit(uid, cb, StreamUpdate("", "", "", 0.0, 0.0, final=True))
        with self._lock:
            self._streams.pop(uid, None)

    @staticmethod
    def _emit(uid, cb, upd) -> None:
        try:
            cb(uid, upd)
        except Exception:  # noqa: BLE001
            log.exception("stream callback failed")
