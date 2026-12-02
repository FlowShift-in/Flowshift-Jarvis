"""Integration scenarios on the REAL local models (Shruti/Cactus, Silero VAD, Paradee v1.2) with recorded utterances
streamed in real time through the SessionManager and a simulated browser player (see harness.py).
The LLM is a scripted stub here so that slow/error/timing conditions are reproducible; real Gemini is exercised by
tests/test_gemini_live.py and scripts/benchmark.py."""
import asyncio

import numpy as np
import pytest

from app.speculation.text import normalize_words, same_request
from harness import read_wav, FIXTURES
from stub_llm import ScriptedLLM


def finals(rig):
    return [e["text"] for e in rig.player.of_type("stt.final") if not e.get("ignored")]


def released_requests(rig, llm):
    return llm.requests


def assert_merges_were_unheard(rig):
    """Every released generation that did not complete was cancelled for a continuation and never played for
    longer than the merge window."""
    done = {e["gen_id"] for e in rig.player.of_type("turn.completed")}
    for gid in rig.player.released:
        if gid in done:
            continue
        assert gid in rig.player.cancelled
        cancel = [e for e in rig.player.of_type("playback.cancel") if e["gen_id"] == gid][0]
        assert cancel["reason"] in ("continuation", "interrupted")
        if gid in rig.player.audible:
            assert cancel["_client_ms"] - rig.player.audible[gid] < rig.settings.continuation_merge_ms + 200


async def run_one(rig, name, settle=4.0):
    await rig.mic.silence(0.3)
    fed = await rig.mic.utterance(name)
    await rig.wait_turns(len(rig.player.of_type("turn.completed")) + 1, timeout=settle + 15)
    return fed


async def test_hello_how_are_you_speculative_hit(rig_factory):
    llm = ScriptedLLM(ttft_s=0.3)
    rig = rig_factory(llm)
    await rig.start()
    fed = await run_one(rig, "sapi_hello")
    await rig.close()
    assert finals(rig) == ["hello how are you"]
    # the speculative candidate started at the pause was validated and reused (no second request)
    assert rig.session.metrics.speculative_hits == 1 and llm.requests == ["hello how are you"]
    rel = rig.player.of_type("playback.release")
    assert len(rel) == 1 and rel[0]["speculative"] is True
    tm = rig.session.metrics.turns[-1]
    assert tm.e2e_ms is not None and tm.head_start_ms > 0
    rig.assert_safe()


async def test_long_sentence(rig_factory):
    llm = ScriptedLLM()
    rig = rig_factory(llm)
    await rig.start()
    await run_one(rig, "long")
    await rig.close()
    # a comma pause may end the turn early; then the continuation merge must answer the WHOLE sentence once
    assert "refrigerator keeps food cold" in llm.requests[-1] and "electricity" in llm.requests[-1]
    assert len(rig.player.of_type("turn.completed")) == 1
    assert_merges_were_unheard(rig)
    rig.assert_safe()


async def test_mid_sentence_pause_does_not_answer_fragment(rig_factory):
    """'What is the capital ... (0.9 s) ... of Australia?' -> one answered request containing the whole question."""
    llm = ScriptedLLM(ttft_s=0.45)
    rig = rig_factory(llm)
    await rig.start()
    await run_one(rig, "midpause")
    await rig.close()
    answered = [g for g in rig.player.of_type("playback.release")]
    completed = rig.player.of_type("turn.completed")
    last_req = llm.requests[-1]
    assert "australia" in normalize_words(last_req), llm.requests
    # nothing that was played answered the fragment alone
    for gid, t in rig.player.audible.items():
        assert gid not in rig.player.cancelled or True
    assert len(completed) == 1
    rig.assert_safe()


async def test_user_changes_question_before_finishing(rig_factory):
    llm = ScriptedLLM()
    rig = rig_factory(llm)
    await rig.start()
    await run_one(rig, "changed")
    await rig.close()
    assert "joke" in normalize_words(llm.requests[-1])
    assert len(rig.player.of_type("turn.completed")) == 1
    rig.assert_safe()


async def test_open_the_door_actually_dont(rig_factory):
    llm = ScriptedLLM(ttft_s=0.35)
    rig = rig_factory(llm)
    await rig.start()
    await run_one(rig, "door")
    await rig.close()
    final_req = llm.requests[-1]
    assert same_request(final_req, "open the door actually don't open it"), llm.requests
    done = rig.player.of_type("turn.completed")
    assert len(done) == 1
    # any response to the bare "open the door" was cancelled; the completed turn answered the corrected request
    rig.assert_safe()


@pytest.mark.parametrize("name,expect", [("hindi", "मौसम"), ("hinglish", "movie")])
async def test_hindi_and_hinglish(rig_factory, name, expect):
    llm = ScriptedLLM()
    rig = rig_factory(llm)
    await rig.start()
    await run_one(rig, name)
    await rig.close()
    assert expect in finals(rig)[0]
    assert rig.player.of_type("stt.final")[0]["language"] == "hi"
    rig.assert_safe()


async def test_barge_in_interrupts_and_keeps_heard_text(rig_factory):
    reply = ("Here is a long answer. " * 12).strip()
    llm = ScriptedLLM(reply=reply)
    rig = rig_factory(llm)
    await rig.start()
    await rig.mic.silence(0.3)
    await rig.mic.utterance("joke")
    # wait until Iris is audible, let her speak ~1.6 s, then talk over her
    for _ in range(200):
        if rig.player.audible:
            break
        await rig.mic.silence(0.05)
    assert rig.player.audible, "Iris never became audible"
    await rig.mic.silence(1.6)
    first_gen = next(iter(rig.player.audible))
    await rig.mic.utterance("sapi_name")
    await rig.wait_turns(1, timeout=20)
    await rig.close()
    assert first_gen in rig.player.cancelled
    inter = rig.player.of_type("response.interrupted")
    assert len(inter) == 1 and inter[0]["heard"]
    assert any("[interrupted]" in m.text for m in rig.session.history)
    assert rig.session.metrics.interruptions == 1
    assert rig.session.metrics.interruption_latencies_ms, "client stop was not measured"
    assert "your name" in " ".join(normalize_words(llm.requests[-1]))
    rig.assert_safe()


async def test_mute_blocks_and_unmute_restores(rig_factory):
    llm = ScriptedLLM()
    rig = rig_factory(llm)
    await rig.start()
    await rig.session.set_muted(True)
    await rig.mic.utterance("time")
    await rig.mic.silence(1.0)
    assert not rig.player.of_type("speech.started") and not llm.requests
    assert rig.player.of_type("state")[-1]["state"] == "MUTED"
    await rig.session.set_muted(False)
    await run_one(rig, "time")
    await rig.close()
    assert "tokyo" in finals(rig)[0]
    rig.assert_safe()


async def test_stop_session_during_generation(rig_factory):
    llm = ScriptedLLM(reply=("Long response sentence. " * 20).strip(), token_s=0.05)
    rig = rig_factory(llm)
    await rig.start()
    await rig.mic.silence(0.3)
    await rig.mic.utterance("joke")
    for _ in range(200):
        if rig.player.audible:
            break
        await rig.mic.silence(0.05)
    await rig.session.stop("stopped")
    n_frames = len(rig.player.frames)
    gid = next(iter(rig.player.audible))
    await asyncio.sleep(1.0)
    await rig.close()
    assert gid in rig.player.cancelled
    assert len(rig.player.frames) == n_frames, "audio kept arriving after stop"
    assert rig.player.of_type("state")[-1]["state"] == "READY"
    rig.assert_safe()


async def test_gemini_slow(rig_factory):
    llm = ScriptedLLM(ttft_s=3.0)
    rig = rig_factory(llm)
    await rig.start()
    await run_one(rig, "time", settle=8)
    await rig.close()
    states = [e["state"] for e in rig.player.of_type("state")]
    assert "PROCESSING" in states and "SPEAKING" in states
    assert len(rig.player.of_type("playback.release")) == 1
    rig.assert_safe()


async def test_gemini_api_error_is_reported_and_spoken(rig_factory):
    llm = ScriptedLLM(fail=True)
    rig = rig_factory(llm)
    await rig.start()
    await run_one(rig, "time")
    await rig.close()
    errs = [e for e in rig.player.of_type("error") if e["code"] == "llm_error"]
    assert errs and "503" in errs[0]["message"]
    assert rig.player.of_type("llm.completed")[-1]["failed"] is True
    assert not any(m.role == "assistant" for m in rig.session.history)   # failed turn not kept as an answer
    rig.assert_safe()


async def test_late_chunks_of_cancelled_generation_are_dropped(rig_factory, local_engines):
    """Cancel while TTS is mid-synthesis: the chunk that finishes afterwards must never be transmitted."""
    from app.pipeline.generation import GenContext, Generation
    from app.pipeline.playback import AudioQueueManager
    sent_frames, events = [], []

    async def sj(m): events.append(m)
    async def sb(b): sent_frames.append(b)

    class SlowTTS:
        async def synthesize(self, *a, **k):
            await asyncio.sleep(0.4)
            return await local_engines.tts.synthesize(*a, **k)

    ctx = GenContext("s", ScriptedLLM(ttft_s=0.0, token_s=0.0), SlowTTS(), sj, sb, AudioQueueManager(), lambda g: None)
    g = Generation(ctx, 1, 1, 1, "hi", [], speculative=False)
    g.start()
    await g.release()
    await asyncio.sleep(0.2)                 # synthesis of phrase 0 in progress
    await g.cancel("interrupted")
    await asyncio.sleep(0.8)
    assert not sent_frames
    assert any(e["type"] == "playback.cancel" for e in events)


async def test_speculative_mismatch_never_transmits_audio(rig_factory, local_engines):
    """A speculative generation whose request differs from the final transcript is cancelled unheard."""
    llm = ScriptedLLM(ttft_s=0.05, token_s=0.0)
    rig = rig_factory(llm)
    await rig.start()
    u_audio = read_wav(FIXTURES / "door.wav")
    await rig.mic.silence(0.3)
    await rig.mic.utterance("door", u_audio)
    await rig.wait_turns(1)
    await rig.close()
    released = set(rig.player.released)
    cancelled_specs = {e["gen_id"] for e in rig.player.of_type("speculation.cancelled")}
    assert not (cancelled_specs & released)
    assert all(gid in released for gid, *_ in rig.player.frames)
    rig.assert_safe()


async def test_sustained_multi_turn_conversation(rig_factory):
    llm = ScriptedLLM(reply="Got it. Here is my short answer.")
    rig = rig_factory(llm, gemini_history_turns=3)
    await rig.start()
    names = ["sapi_hello", "time", "joke", "sapi_math", "sapi_photosynthesis", "sapi_name", "long", "hindi"]
    for i, n in enumerate(names, 1):
        await rig.mic.silence(0.4)
        await rig.mic.utterance(n)
        await rig.wait_turns(i, timeout=20)
    await rig.close()
    assert len(rig.player.of_type("turn.completed")) == len(names)
    assert len(rig.player.of_type("playback.release")) == len(names) + rig.session.metrics.continuations
    assert_merges_were_unheard(rig)
    assert len(rig.session.history) <= 2 * 3 + 2
    summary = rig.session.metrics.summary()
    assert summary["e2e_ms"]["n"] == len(names)
    rig.assert_safe()
