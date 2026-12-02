import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("CACTUS_TELEMETRY", "0")

from app.config import Settings  # noqa: E402
from app.engines import Engines  # noqa: E402
from app.stt.shruti import ShrutiSTTAdapter  # noqa: E402
from app.tts.paradee_tts import ParadeeTTSAdapter  # noqa: E402
from app.vad.silero import SileroModel, ensure_silero  # noqa: E402

from harness import MicFeeder, SimulatedPlayer  # noqa: E402


@pytest.fixture(scope="session")
def local_engines():
    """Real Shruti + Paradee v1.2 + Silero, loaded once for the whole test run (no LLM)."""
    s = Settings()
    e = Engines(s)
    e.stt = ShrutiSTTAdapter(s.stt_model_id, s.stt_model_file, s.stt_model_sha256, s.stt_stream_chunk_ms)
    e.stt.load()
    e.stt.warm_up()
    e.tts = ParadeeTTSAdapter(s.tts_model_id, "1.2", s.tts_voice, 1.0, s.tts_threads)
    e.tts.load()
    e.tts.warm_up()
    e.vad = SileroModel(ensure_silero(s.models_dir))
    for st in e.steps:
        st.status = "done"
    return e


class Rig:
    """SessionManager wired to a simulated browser (in-process transport)."""

    def __init__(self, engines, llm, **overrides):
        from app.session.manager import SessionManager
        self.engines = engines
        engines.llm = llm
        self.settings = Settings()
        for k, v in overrides.items():
            setattr(self.settings, k, v)
        self.player = SimulatedPlayer(self._report)
        self.session = SessionManager(engines, self.settings, self.player.on_json, self.player.on_bytes)
        self.mic = MicFeeder(self.session.on_audio)

    async def _report(self, msg):
        await self.session.on_playback(msg)

    async def start(self, **cfg):
        await self.session.start(cfg)

    async def wait_turns(self, n: int, timeout: float = 20.0):
        t0 = asyncio.get_running_loop().time()
        while len(self.player.of_type("turn.completed")) < n:
            if asyncio.get_running_loop().time() - t0 > timeout:
                raise TimeoutError(f"only {len(self.player.of_type('turn.completed'))}/{n} turns completed")
            await self.mic.silence(0.1)

    async def close(self):
        await self.session.close()
        self.player.close()

    def assert_safe(self):
        assert not self.player.violations, self.player.violations
        released = set(self.player.released)
        # no audio ever reached the client for a generation that was not released first
        for gid, seq, n, t in self.player.frames:
            assert gid in released and t >= self.player.released[gid]


@pytest.fixture
def rig_factory(local_engines):
    rigs = []

    def make(llm, **overrides):
        r = Rig(local_engines, llm, **overrides)
        rigs.append(r)
        return r
    yield make
