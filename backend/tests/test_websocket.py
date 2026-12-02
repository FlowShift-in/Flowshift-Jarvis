"""WebSocket transport tests through the real FastAPI app: origin restriction, validation, ordering of binary audio
frames after playback.release, single-session lock, and cleanup on disconnect. Real local models, scripted LLM."""
import json
import struct
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from harness import FIXTURES, read_wav
from stub_llm import ScriptedLLM


@pytest.fixture
def client(local_engines, monkeypatch):
    import app.main as main
    local_engines.llm = ScriptedLLM(ttft_s=0.1)
    monkeypatch.setattr(main, "engines", local_engines)

    async def noop():
        return None
    monkeypatch.setattr(local_engines, "initialize", noop)
    with TestClient(main.app) as c:
        yield c


def test_rejects_foreign_origin(client):
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_text()
    assert e.value.code == 4403


def test_validation_errors_and_ping(client):
    with client.websocket_connect("/ws", headers={"origin": "http://localhost:8765"}) as ws:
        assert json.loads(ws.receive_text())["type"] == "system.status"
        ws.send_text('{"type":"session.start","config":{"voice":"am_puck"}}')   # male voice not allowed
        err = json.loads(ws.receive_text())
        assert err["type"] == "error" and err["code"] == "bad_message"
        ws.send_text('{"type":"ping","t":1}')
        assert json.loads(ws.receive_text())["type"] == "pong"


def test_full_turn_over_websocket(client):
    audio = read_wav(FIXTURES / "sapi_name.wav")
    with client.websocket_connect("/ws", headers={"origin": "http://127.0.0.1:8765"}) as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "session.start", "config": {"speculative": True}}))
        events, frames, released = [], [], {}
        stop = threading.Event()

        def mic():
            pad = np.zeros(16000 // 2, np.float32)
            for a in (pad, audio, pad, pad, pad):
                for i in range(0, len(a), 320):
                    if stop.is_set():
                        return
                    pcm = (a[i:i + 320] * 32767).astype("<i2").tobytes()
                    ws.send_bytes(struct.pack("<d", time.time() * 1000) + pcm)
                    time.sleep(0.02)
        t = threading.Thread(target=mic, daemon=True)
        t.start()
        deadline = time.time() + 25
        while time.time() < deadline:
            m = ws.receive()
            if m.get("bytes"):
                gid = struct.unpack_from("<I", m["bytes"], 4)[0]
                assert gid in released, "audio arrived before playback.release"
                frames.append(gid)
                continue
            ev = json.loads(m["text"])
            events.append(ev)
            if ev["type"] == "playback.release":
                released[ev["gen_id"]] = True
            if ev["type"] == "tts.done":
                break
        stop.set()
        t.join(2)
        types = [e["type"] for e in events]
        for need in ("session.ready", "speech.started", "speech.ended", "stt.final", "playback.release",
                     "llm.delta", "llm.completed", "tts.done"):
            assert need in types, f"missing {need}: {types}"
        assert [e["text"] for e in events if e["type"] == "stt.final"] == ["what is your name"]
        assert frames and set(frames) <= set(released)
        # every event carries ids
        for e in events:
            if e["type"] in ("playback.release", "llm.delta", "llm.completed", "tts.done"):
                assert {"session_id", "turn_id", "gen_id", "revision", "seq"} <= set(e)
        ws.send_text('{"type":"session.stop"}')


def test_second_tab_is_refused_while_session_active(client):
    with client.websocket_connect("/ws", headers={"origin": "http://localhost:8765"}) as a, \
            client.websocket_connect("/ws", headers={"origin": "http://localhost:8765"}) as b:
        a.receive_text()
        b.receive_text()
        a.send_text('{"type":"session.start"}')
        while json.loads(a.receive_text())["type"] != "session.ready":
            pass
        b.send_text('{"type":"session.start"}')
        msg = json.loads(b.receive_text())
        while msg["type"] == "system.status":
            msg = json.loads(b.receive_text())
        assert msg["type"] == "error" and msg["code"] == "busy"
    # after both disconnect, a new session can start (lock released on disconnect)
    with client.websocket_connect("/ws", headers={"origin": "http://localhost:8765"}) as c:
        c.receive_text()
        c.send_text('{"type":"session.start"}')
        types = []
        for _ in range(5):
            types.append(json.loads(c.receive_text())["type"])
            if "session.ready" in types:
                break
        assert "session.ready" in types


def test_playback_reports_with_omitted_fields_keep_session_alive(client):
    """Regression (found by the benchmark): a playback report without buffered_ms / played_samples crashed the
    handler and dropped the connection."""
    with client.websocket_connect("/ws", headers={"origin": "http://localhost:8765"}) as ws:
        ws.receive_text()
        ws.send_text('{"type":"session.start"}')
        while json.loads(ws.receive_text())["type"] != "session.ready":
            pass
        for kind in ("playback.started", "playback.progress", "playback.ended", "playback.stopped",
                     "playback.underrun"):
            ws.send_text(json.dumps({"type": kind, "gen_id": 1}))
        ws.send_text('{"type":"ping","t":7}')
        while True:
            msg = json.loads(ws.receive_text())
            assert msg["type"] != "error", msg
            if msg["type"] == "pong":
                assert msg["t"] == 7
                break
