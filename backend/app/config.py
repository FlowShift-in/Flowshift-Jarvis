"""Typed runtime configuration, read from the environment and the project-root .env (backend only)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]          # project root
load_dotenv(ROOT / ".env", override=False)
os.environ.setdefault("CACTUS_TELEMETRY", "0")      # cactus-compute telemetry off unless explicitly enabled
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _b(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v in (None, "") else v.strip().lower() in ("1", "true", "yes", "on")


def _i(name: str, default: int) -> int:
    v = os.environ.get(name)
    return default if v in (None, "") else int(v)


def _f(name: str, default: float) -> float:
    v = os.environ.get(name)
    return default if v in (None, "") else float(v)


def _s(name: str, default: str) -> str:
    v = os.environ.get(name)
    return default if v in (None, "") else v.strip()


# Fastest text models first. The first one the API key actually lists is used when GEMINI_MODEL is empty.
GEMINI_PREFERENCE = (
    "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest",
    "gemini-3.5-flash", "gemini-3.8-flash", "gemini-flash-latest", "gemini-2.5-flash-lite", "gemini-2.5-flash",
)


@dataclass
class Settings:
    gemini_api_key: str = field(default_factory=lambda: _s("GEMINI_API_KEY", "") or _s("GOOGLE_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: _s("GEMINI_MODEL", ""))
    gemini_thinking_budget: int = field(default_factory=lambda: _i("GEMINI_THINKING_BUDGET", 0))
    gemini_max_output_tokens: int = field(default_factory=lambda: _i("GEMINI_MAX_OUTPUT_TOKENS", 400))
    gemini_history_turns: int = field(default_factory=lambda: _i("GEMINI_HISTORY_TURNS", 8))

    stt_model_id: str = field(default_factory=lambda: _s("STT_MODEL_ID", "udgamlabs/Shruti"))
    stt_model_file: str = field(default_factory=lambda: _s("STT_MODEL_FILE", "shruti.cact"))
    stt_model_sha256: str = field(default_factory=lambda: _s(
        "STT_MODEL_SHA256", "b189e954aaed4a9fd41acbad3ac05e486381e96325b22a4c695b9ea5153d7065"))
    stt_stream_chunk_ms: int = field(default_factory=lambda: _i("STT_STREAM_CHUNK_MS", 500))
    stt_threads: int = field(default_factory=lambda: _i("STT_THREADS", 0))

    tts_model_id: str = field(default_factory=lambda: _s("TTS_MODEL_ID", "sahilmahendrakar/Paradee-8M-v1.2"))
    tts_version: str = field(default_factory=lambda: _s("TTS_VERSION", "1.2"))
    tts_voice: str = field(default_factory=lambda: _s("TTS_VOICE", "af_heart"))
    tts_speed: float = field(default_factory=lambda: _f("TTS_SPEED", 1.0))
    tts_threads: int = field(default_factory=lambda: _i("TTS_THREADS", 4))

    speculative: bool = field(default_factory=lambda: _b("SPECULATIVE_GENERATION", True))
    target_latency_ms: int = field(default_factory=lambda: _i("TARGET_LATENCY_MS", 500))
    input_rate: int = field(default_factory=lambda: _i("AUDIO_INPUT_SAMPLE_RATE", 16000))
    output_rate: int = field(default_factory=lambda: _i("AUDIO_OUTPUT_SAMPLE_RATE", 24000))

    vad_threshold: float = field(default_factory=lambda: _f("VAD_THRESHOLD", 0.5))
    vad_speech_confirm_ms: int = field(default_factory=lambda: _i("VAD_SPEECH_CONFIRM_MS", 96))
    vad_end_silence_ms: int = field(default_factory=lambda: _i("VAD_END_SILENCE_MS", 224))
    vad_end_silence_uncertain_ms: int = field(default_factory=lambda: _i("VAD_END_SILENCE_UNCERTAIN_MS", 480))
    vad_end_silence_incomplete_ms: int = field(default_factory=lambda: _i("VAD_END_SILENCE_INCOMPLETE_MS", 800))
    vad_preroll_ms: int = field(default_factory=lambda: _i("VAD_PREROLL_MS", 200))
    spec_pause_ms: int = field(default_factory=lambda: _i("SPEC_PAUSE_MS", 96))
    barge_in_confirm_ms: int = field(default_factory=lambda: _i("BARGE_IN_CONFIRM_MS", 160))
    barge_in_threshold: float = field(default_factory=lambda: _f("BARGE_IN_THRESHOLD", 0.75))
    max_utterance_s: float = field(default_factory=lambda: _f("MAX_UTTERANCE_S", 30.0))
    spec_max_per_turn: int = field(default_factory=lambda: _i("SPEC_MAX_PER_TURN", 3))
    spec_max_per_minute: int = field(default_factory=lambda: _i("SPEC_MAX_PER_MINUTE", 30))
    spec_debounce_ms: int = field(default_factory=lambda: _i("SPEC_DEBOUNCE_MS", 150))
    continuation_merge_ms: int = field(default_factory=lambda: _i("CONTINUATION_MERGE_MS", 1200))

    host: str = field(default_factory=lambda: _s("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _i("PORT", 8765))
    allowed_origins: tuple[str, ...] = field(default_factory=lambda: tuple(
        o.strip() for o in _s("ALLOWED_ORIGINS", "http://localhost:5180,http://127.0.0.1:5180,"
                                                  "http://localhost:8765,http://127.0.0.1:8765").split(",") if o.strip()))
    models_dir: Path = field(default_factory=lambda: Path(_s("IRIS_MODELS_DIR", str(ROOT / "models"))))
    frontend_dist: Path = field(default_factory=lambda: ROOT / "frontend" / "dist")


settings = Settings()
