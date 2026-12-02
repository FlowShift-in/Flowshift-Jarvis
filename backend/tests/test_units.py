"""Fast unit tests: text heuristics, phrase segmentation, playback gate, backpressure, ids, protocol validation."""
import asyncio
import struct

import numpy as np
import pytest

from app.pipeline.playback import AudioQueueManager, HEADER, PlaybackGate, encode_audio_frame
from app.speculation.manager import SpeculativeResponseManager
from app.speculation.text import completeness, has_correction, normalize, same_request, speculation_allowed
from app.stt.stability import TranscriptStabilityManager
from app.tts.paradee_tts import trim_edges
from app.tts.segmenter import PhraseSegmenter
from app.websocket.protocol import ProtocolError, parse
from app.audio.capture import AudioCaptureManager, FrameError, decode_frame


# ---------------------------------------------------------------- text heuristics
@pytest.mark.parametrize("text,verdict", [
    ("hello how are you", "complete"),
    ("what is the weather like in", "incomplete"),
    ("tell me about the history of", "incomplete"),
    ("open the door actually", "incomplete"),
    ("what is the capital", "uncertain"),
    ("आज मौसम कैसा है", "complete"),
    ("मुझे एक movie और", "incomplete"),
    ("um", "empty"),
    ("hello", "uncertain"),
    ("thanks", "complete"),
    ("explain", "uncertain"),
    # stranded prepositions finish a wh-question; after a noun or determiner they do not
    ("what is python used for", "complete"),
    ("where are you from", "complete"),
    ("what are you talking about", "complete"),
    ("what is it like", "complete"),
    ("who is this for", "complete"),
    ("what is the capital of", "incomplete"),
    ("what is a good book for", "incomplete"),
    ("tell me what python is used for", "incomplete"),   # not a wh-question: may continue ("...used for in finance")
    ("why it needs electricity to do that", "complete"),
    ("i think that", "incomplete"),
    ("can you explain that", "complete"),
])
def test_completeness(text, verdict):
    assert completeness(text) == verdict


def test_normalisation_and_same_request():
    assert normalize("Don't open it!") == "don't open it"
    assert same_request("open the door actually don t open it", "Open the door. Actually, don't open it.")
    assert same_request("um hello how are you", "hello, how are you?")
    assert not same_request("what is the weather like in", "what is the weather like in actually tell me a joke")
    assert not same_request("open the door", "open the door actually don't open it")


def test_corrections_block_mid_speech_speculation():
    assert has_correction("open the door actually don't open it")
    assert not speculation_allowed("open the door actually don't open it", mid_speech=True)
    assert speculation_allowed("open the door actually don't open it", mid_speech=False)
    assert not speculation_allowed("what is the weather like in", mid_speech=False)


def test_speculation_budget_and_debounce():
    m = SpeculativeResponseManager(True, max_per_turn=2, max_per_minute=100, debounce_ms=0)
    ok, _ = m.may_start(1, "hello how are you", False, None)
    assert ok
    m.record_start(1)
    assert m.may_start(1, "hello how are you", False, "hello how are you")[1] == "same_as_current"
    m.record_start(1)
    assert m.may_start(1, "something else entirely now", False, None)[1] == "turn_budget"
    m2 = SpeculativeResponseManager(True, 5, 100, debounce_ms=10_000)
    m2.record_start(1)
    assert m2.may_start(2, "hello how are you", False, None)[1] == "debounced"
    assert SpeculativeResponseManager(False).may_start(1, "hello how are you", False, None)[1] == "disabled"


def test_stability_dedupe_and_revisions():
    s = TranscriptStabilityManager()
    s.reset(1, 0.0)
    assert s.apply("can you explain", "in simple", "en", 0.1)
    assert s.apply("explain in simple", "terms", "en", 0.2)     # repeated boundary words removed
    assert s.state.stable == "can you explain in simple"
    assert s.state.unstable == "terms"
    rev = s.state.revision
    assert not s.apply("", "terms", "en", 0.3)                   # no visible change -> no new revision
    assert s.state.revision == rev


# ---------------------------------------------------------------- segmentation
def _segment(text, step=3):
    seg, out = PhraseSegmenter(), []
    for i in range(0, len(text), step):
        out += seg.push(text[i:i + step])
    return [p.text for p in out + seg.flush()]


def test_segmenter_first_phrase_fast_and_sentences():
    assert _segment("Hello! I'm doing well. What can I help you with today?") == [
        "Hello!", "I'm doing well.", "What can I help you with today?"]


def test_segmenter_keeps_numbers_abbreviations_and_cleans():
    out = _segment("Sure, Dr. Smith measured 3.14 meters, e.g. in the U.S. it costs $1,000. See **this** https://a.b/c now.")
    assert out[0] == "Sure, Dr. Smith measured 3.14 meters,"
    assert "e.g. in the U.S. it costs $1,000." in out
    assert out[-1] == "See this now."


def test_segmenter_hard_cut_inside_limit():
    long = " ".join(["word"] * 120)
    out = _segment(long, step=7)
    assert all(len(p) <= 230 for p in out) and " ".join(out) == long


def test_segmenter_stale_flush():
    seg = PhraseSegmenter()
    seg.push("The answer to that question is going to be partial")
    p = seg.flush_stale()
    assert p and p[0].text == "The answer to that question is going to be" and seg.buf == "partial"


# ---------------------------------------------------------------- audio
def test_trim_edges_removes_paradee_padding():
    a = np.zeros(24000, np.float32)
    a[7000:9000] = 0.3
    t = trim_edges(a)
    assert 2000 <= len(t) <= 2000 + 24 * 60
    assert abs(t[0]) < 1e-3 and abs(t[-1]) < 1e-3          # faded, no click


def test_audio_frame_header_roundtrip():
    f = encode_audio_frame(7, 3, np.zeros(240, np.float32))
    kind, flags, _, gid, seq, rate = HEADER.unpack_from(f)
    assert (kind, gid, seq, rate) == (1, 7, 3, 24000) and len(f) == 16 + 480


def test_mic_frame_decode_and_limits():
    ts, pcm = decode_frame(struct.pack("<d", 123.5) + np.zeros(320, "<i2").tobytes())
    assert ts == 123.5 and len(pcm) == 320
    with pytest.raises(FrameError):
        decode_frame(b"\x00" * 5)
    with pytest.raises(FrameError):
        decode_frame(b"\x00" * 20000)


def test_capture_preroll_and_clock_map():
    c = AudioCaptureManager(ring_ms=400)
    for i in range(50):                                     # 1 s of 20 ms frames
        c.push(1000.0 + i * 20, np.full(320, i, np.float32))
    assert len(c.since(0)) <= 16000 * 0.4 + 320
    assert c.client_ts(16000 - 160) == pytest.approx(1000 + 49 * 20 + 10)


def test_playback_gate_holds_until_release_and_drops_after_close():
    g = PlaybackGate(1)
    assert g.offer(b"a", 1.0) is None and g.offer(b"b", 1.0) is None
    assert g.release() == [b"a", b"b"]
    assert g.offer(b"c", 1.0) == b"c"
    g.close()
    assert g.offer(b"late", 1.0) is None                    # late chunk rejected


async def test_backpressure_waits_for_room():
    q = AudioQueueManager(high_water_ms=1000)
    q.report(5000)
    waiter = asyncio.create_task(q.wait_for_room())
    await asyncio.sleep(0.05)
    assert not waiter.done()                               # temporarily full: producer waits
    q.report(200)
    await asyncio.wait_for(waiter, 1.0)


def test_protocol_validation():
    assert parse('{"type":"session.start","config":{"voice":"bf_isabella","speed":1.1}}').config.voice == "bf_isabella"
    for bad in ('{"type":"session.start","config":{"voice":"am_puck"}}', '{"type":"nope"}', "not json",
                '{"type":"playback.started","gen_id":-1}', '{"type":"session.update","config":{"speed":9}}',
                '{"type":"ping","x":"' + "a" * 9000 + '"}'):
        with pytest.raises(ProtocolError):
            parse(bad)
