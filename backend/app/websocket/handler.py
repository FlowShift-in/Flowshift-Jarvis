"""Persistent bidirectional WebSocket: binary microphone frames in, binary PCM frames + JSON events out.

* Origin must be in ALLOWED_ORIGINS (the browser always sends it; non-browser local clients may omit it).
* One voice session at a time (the speech engine is a single local resource).
* Outbound messages go through one ordered queue and one writer task, so events and audio keep their order.
* Inbound rate limit: microphone frames are bounded per second; control messages are size-limited and validated.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from urllib.parse import urlsplit

from fastapi import WebSocket, WebSocketDisconnect

from ..config import Settings
from ..engines import Engines
from ..session.manager import SessionManager
from .protocol import Playback, ProtocolError, SessionStart, SessionUpdate, parse

log = logging.getLogger("iris.ws")
MAX_FRAMES_PER_S = 200          # 20 ms frames arrive at 50/s; allow bursts after a stall
MAX_OUTBOUND = 2000

_active_lock = asyncio.Lock()
_active: dict = {"ws": None}


async def handle(ws: WebSocket, engines: Engines, settings: Settings) -> None:
    origin = ws.headers.get("origin")
    if origin is not None and origin not in settings.allowed_origins:
        await ws.close(code=4403, reason="origin not allowed")
        return
    loopback = {"127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost"}
    open_browser = (origin is not None and urlsplit(origin).hostname in loopback
                    and ws.client is not None and ws.client.host in loopback)
    await ws.accept()

    out: asyncio.Queue = asyncio.Queue(maxsize=MAX_OUTBOUND)
    closed = asyncio.Event()

    async def send_json(msg: dict) -> None:
        if not closed.is_set():
            try:
                out.put_nowait(("t", json.dumps(msg, ensure_ascii=False)))
            except asyncio.QueueFull:
                log.warning("outbound queue full; dropping %s", msg.get("type"))

    async def send_bytes(b: bytes) -> None:
        if not closed.is_set():
            try:
                out.put_nowait(("b", b))
            except asyncio.QueueFull:
                log.warning("outbound queue full; dropping audio frame")

    async def writer() -> None:
        try:
            while True:
                kind, payload = await out.get()
                if kind == "t":
                    await ws.send_text(payload)
                else:
                    await ws.send_bytes(payload)
        except Exception:  # noqa: BLE001 - socket gone
            closed.set()

    writer_task = asyncio.create_task(writer())

    async def status_listener(st: dict) -> None:
        await send_json({"type": "system.status", **st})

    engines.listeners.add(status_listener)
    await send_json({"type": "system.status", **engines.status()})

    session: SessionManager | None = None
    window_start, frames = time.monotonic(), 0
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                frames += 1
                t = time.monotonic()
                if t - window_start >= 1.0:
                    window_start, frames = t, 0
                elif frames > MAX_FRAMES_PER_S:
                    continue
                if session is not None:
                    await session.on_audio(msg["bytes"])
                continue
            text = msg.get("text")
            if text is None:
                continue
            try:
                m = parse(text)
            except ProtocolError as e:
                await send_json({"type": "error", "code": "bad_message", "message": str(e), "recoverable": True})
                continue
            try:
                if isinstance(m, SessionStart):
                    async with _active_lock:
                        if _active["ws"] is not None and _active["ws"] is not ws:
                            await send_json({"type": "error", "code": "busy", "recoverable": True,
                                             "message": "Another Iris session is active in a different tab."})
                            continue
                        _active["ws"] = ws
                    if session is None:
                        session = SessionManager(engines, settings, send_json, send_bytes, open_browser=open_browser)
                    await session.start(m.config.model_dump(exclude_none=True))
                    if not session.active_session:
                        async with _active_lock:
                            if _active["ws"] is ws:
                                _active["ws"] = None
                elif m.type == "system.retry_llm":
                    asyncio.create_task(engines.retry_llm())
                elif m.type == "ping":
                    await send_json({"type": "pong", "t": m.t, "server_ms": time.time() * 1000})
                elif session is None:
                    continue
                elif isinstance(m, SessionUpdate):
                    await session.update(m.config.model_dump(exclude_none=True))
                elif isinstance(m, Playback):
                    await session.on_playback(m.model_dump(exclude_none=True))
                elif m.type == "session.stop":
                    await session.stop("stopped")
                    async with _active_lock:
                        if _active["ws"] is ws:
                            _active["ws"] = None
                elif m.type == "microphone.mute":
                    await session.set_muted(True)
                elif m.type == "microphone.unmute":
                    await session.set_muted(False)
                elif m.type == "conversation.clear":
                    await session.clear_conversation()
            except Exception:  # noqa: BLE001 - one failing message must not end the session
                log.exception("handling %s failed", m.type)
                await send_json({"type": "error", "code": "internal", "recoverable": True,
                                 "message": f"Iris could not handle {m.type}; see the server log."})
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001
        log.exception("websocket handler failed")
    finally:
        closed.set()
        engines.listeners.discard(status_listener)
        if session is not None:
            await session.close()
        async with _active_lock:
            if _active["ws"] is ws:
                _active["ws"] = None
        writer_task.cancel()
