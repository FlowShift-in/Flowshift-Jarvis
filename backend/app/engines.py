"""Process-wide engines (loaded once, kept warm) and REAL initialisation progress.

Steps run in order and each one's status reflects what actually happened; nothing is marked ready before its
component has been exercised. STT/TTS/VAD load even when Gemini is not configured, so the UI can show exactly what
is missing.
"""
from __future__ import annotations

import asyncio
import importlib
import logging
import time
import traceback
from dataclasses import dataclass, field
from typing import Optional

from .config import Settings
from .llm.gemini import GeminiStreamingAdapter, LLMError
from .stt.shruti import ShrutiSTTAdapter
from .tts.paradee_tts import ParadeeTTSAdapter
from .vad.silero import SileroModel, ensure_silero

log = logging.getLogger("iris.engines")

STEPS = [
    ("deps", "Checking dependencies"),
    ("stt_model", "Downloading / verifying Shruti (shruti.cact)"),
    ("stt_load", "Loading Shruti on the Cactus engine"),
    ("stt_warm", "Warming up speech recognition"),
    ("tts_load", "Loading Paradee v1.2 (INT8 ONNX)"),
    ("tts_warm", "Warming up voices af_heart + bf_isabella"),
    ("vad", "Loading Silero VAD"),
    ("llm", "Connecting to Gemini"),
]


@dataclass
class StepStatus:
    key: str
    label: str
    status: str = "pending"          # pending | running | done | error
    detail: str = ""
    ms: Optional[float] = None


@dataclass
class Engines:
    settings: Settings
    stt: Optional[ShrutiSTTAdapter] = None
    tts: Optional[ParadeeTTSAdapter] = None
    vad: Optional[SileroModel] = None
    llm: Optional[GeminiStreamingAdapter] = None
    steps: list = field(default_factory=lambda: [StepStatus(k, l) for k, l in STEPS])
    started_at: float = field(default_factory=time.time)
    finished: bool = False
    listeners: set = field(default_factory=set)

    # ---------------------------------------------------------------- status
    @property
    def local_ready(self) -> bool:
        return all(s.status == "done" for s in self.steps if s.key != "llm")

    @property
    def ready(self) -> bool:
        return all(s.status == "done" for s in self.steps)

    def status(self) -> dict:
        err = next((s for s in self.steps if s.status == "error"), None)
        return {
            "ready": self.ready, "local_ready": self.local_ready, "finished": self.finished,
            "error": {"step": err.key, "message": err.detail} if err else None,
            "steps": [s.__dict__ for s in self.steps],
            "models": {
                "stt": {"id": self.settings.stt_model_id, "file": self.settings.stt_model_file,
                        "engine": f"cactus-compute {self.stt.engine_version}" if self.stt and self.stt.engine_version else None},
                "tts": {"id": self.settings.tts_model_id, "version": self.settings.tts_version,
                        "package": self.tts.package_version if self.tts else None,
                        "revision": self.tts.model_revision if self.tts else None},
                "llm": {"model": self.llm.model if self.llm and self.llm.model else self.settings.gemini_model or None},
            },
        }

    def _step(self, key: str) -> StepStatus:
        return next(s for s in self.steps if s.key == key)

    async def _notify(self) -> None:
        st = self.status()
        for cb in list(self.listeners):
            try:
                await cb(st)
            except Exception:  # noqa: BLE001
                self.listeners.discard(cb)

    async def _run(self, key: str, fn, *, in_thread: bool = True) -> bool:
        s = self._step(key)
        s.status, s.detail = "running", ""
        await self._notify()
        t = time.perf_counter()
        try:
            res = await (asyncio.to_thread(fn) if in_thread else fn())
            s.status = "done"
            if isinstance(res, str):
                s.detail = res
        except Exception as e:  # noqa: BLE001
            s.status, s.detail = "error", str(e) or e.__class__.__name__
            log.error("init step %s failed: %s\n%s", key, e, traceback.format_exc())
        s.ms = round((time.perf_counter() - t) * 1000, 1)
        await self._notify()
        return s.status == "done"

    # ---------------------------------------------------------------- init
    async def initialize(self) -> None:
        cfg = self.settings

        def deps():
            missing = []
            for mod in ("cactus", "paradee", "onnxruntime", "google.genai", "misaki", "numpy", "soxr"):
                try:
                    importlib.import_module(mod)
                except Exception as e:  # noqa: BLE001
                    missing.append(f"{mod} ({e.__class__.__name__})")
            if missing:
                raise RuntimeError("missing Python packages: " + ", ".join(missing) + " - run scripts\\install.ps1")
            import onnxruntime
            return f"onnxruntime {onnxruntime.__version__}, providers {onnxruntime.get_available_providers()}"

        if not await self._run("deps", deps):
            self.finished = True
            return

        self.stt = ShrutiSTTAdapter(cfg.stt_model_id, cfg.stt_model_file, cfg.stt_model_sha256,
                                    cfg.stt_stream_chunk_ms, cfg.stt_threads)
        ok = await self._run("stt_model", lambda: f"sha256 verified: {self.stt.download()}")
        ok = ok and await self._run("stt_load", lambda: (self.stt.load(), f"cactus-compute {self.stt.engine_version}")[1])
        ok and await self._run("stt_warm", self.stt.warm_up)

        self.tts = ParadeeTTSAdapter(cfg.tts_model_id, cfg.tts_version, cfg.tts_voice, cfg.tts_speed, cfg.tts_threads)
        ok = await self._run("tts_load", lambda: (self.tts.load(),
                                                 f"paradee {self.tts.package_version}, model v1.2 @ {self.tts.model_revision}")[1])
        ok and await self._run("tts_warm", lambda: f"warm-up ms {self.tts.warm_up()}")

        await self._run("vad", lambda: (setattr(self, "vad", SileroModel(ensure_silero(cfg.models_dir))), "silero v5.1.2")[1])

        async def llm():
            if not cfg.gemini_api_key:
                raise LLMError("GEMINI_API_KEY is missing. Add it to the .env file in the project folder, then press Retry.")
            self.llm = GeminiStreamingAdapter(cfg.gemini_api_key, cfg.gemini_model, cfg.gemini_thinking_budget,
                                              cfg.gemini_max_output_tokens)
            await self.llm.start()
            skipped = f"; skipped {'; '.join(self.llm.skipped)}" if self.llm.skipped else ""
            return f"model {self.llm.model} (verified, warm-up {self.llm.warm_ms:.0f} ms){skipped}"
        await self._run("llm", llm, in_thread=False)
        self.finished = True
        await self._notify()

    async def retry_llm(self) -> None:
        s = self._step("llm")
        if s.status == "running":
            return
        from dotenv import load_dotenv
        from .config import ROOT, Settings as _S
        load_dotenv(ROOT / ".env", override=True)        # pick up a key added after startup
        fresh = _S()
        self.settings.gemini_api_key = fresh.gemini_api_key
        self.settings.gemini_model = fresh.gemini_model

        async def llm():
            if not self.settings.gemini_api_key:
                raise LLMError("GEMINI_API_KEY is missing. Put it in the .env file in the project folder and press Retry.")
            if self.llm:
                await self.llm.close()
            self.llm = GeminiStreamingAdapter(self.settings.gemini_api_key, self.settings.gemini_model,
                                              self.settings.gemini_thinking_budget, self.settings.gemini_max_output_tokens)
            await self.llm.start()
            return f"model {self.llm.model}"
        await self._run("llm", llm, in_thread=False)

    async def close(self) -> None:
        if self.llm:
            await self.llm.close()
