"""Validated client -> server control messages. Anything not matching these schemas is rejected."""
from __future__ import annotations

import json
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

MAX_TEXT_BYTES = 8192


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")


class SessionConfigMsg(_Base):
    voice: Optional[Literal["af_heart", "bf_isabella"]] = None
    speed: Optional[float] = Field(default=None, ge=0.7, le=1.4)
    language: Optional[Literal["auto", "en"]] = None
    vad_sensitivity: Optional[Literal["low", "medium", "high"]] = None
    speculative: Optional[bool] = None


class SessionStart(_Base):
    type: Literal["session.start"]
    config: SessionConfigMsg = SessionConfigMsg()


class SessionUpdate(_Base):
    type: Literal["session.update"]
    config: SessionConfigMsg


class Simple(_Base):
    type: Literal["session.stop", "microphone.mute", "microphone.unmute", "conversation.clear", "ping",
                  "system.retry_llm"]
    t: Optional[float] = None


class Playback(_Base):
    type: Literal["playback.started", "playback.progress", "playback.ended", "playback.stopped", "playback.underrun"]
    gen_id: int = Field(ge=0)
    audible_ms: Optional[float] = None
    end_event_ms: Optional[float] = None
    stopped_ms: Optional[float] = None
    played_samples: Optional[int] = Field(default=None, ge=0)
    buffered_ms: Optional[float] = Field(default=None, ge=0)


ClientMessage = Union[SessionStart, SessionUpdate, Simple, Playback]
_adapter = TypeAdapter(ClientMessage)


class ProtocolError(ValueError):
    pass


def parse(text: str):
    if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
        raise ProtocolError("message too large")
    try:
        return _adapter.validate_python(json.loads(text))
    except (json.JSONDecodeError, ValidationError) as e:
        raise ProtocolError(f"invalid message: {str(e)[:300]}") from e
