# IRIS AI — Architecture

Listen continuously. Think ahead. Speak naturally. Respond instantly.

IRIS is a local-first voice assistant. The browser captures and plays audio. A local Python backend runs speech
recognition (Shruti), voice activity detection (Silero), speech synthesis (Paradee v1.2) and turn-taking. Google
Gemini is the only external inference dependency, and it receives **text only**.

```
Browser (React + AudioWorklets)                         Local backend (FastAPI / asyncio)
┌──────────────────────────────┐   binary 20 ms PCM16   ┌───────────────────────────────────────────────────────────────┐
│ mic → capture worklet         │ ─────────────────────▶ │ AudioCaptureManager → Silero VAD (32 ms) → TurnDetector        │
│  (48k → 16k, anti-aliased)    │                        │        │                    │                                  │
│                               │                        │        ▼                    ▼ pause ≥ 96 ms                    │
│                               │   JSON events          │  Shruti native stream   Shruti batch snapshot (≈50–150 ms)     │
│ UI: orb, transcript, panels ◀ │ ◀───────────────────── │  (partials, stable/     │                                      │
│                               │                        │   unstable)             ▼ looks complete?                      │
│                               │                        │                 SpeculativeResponseManager ──▶ Generation (gated)│
│                               │                        │                         │                    Gemini stream       │
│                               │                        │ endpoint (224/480/800 ms by completeness)     → PhraseSegmenter  │
│                               │                        │        ▼                                      → Paradee (thread) │
│                               │                        │ final transcript ─ validate ─▶ release / cancel+regenerate      │
│ playback worklet ◀ resample ◀ │ ◀───────────────────── │ PlaybackGate (held until release) → AudioQueueManager          │
│  (24k → device rate)          │  binary PCM16 frames   └───────────────────────────────────────────────────────────────┘
└──────────────────────────────┘
```

## Components (backend `app/`)

| Component | File | Responsibility |
|---|---|---|
| `AudioCaptureManager` | `audio/capture.py` | Decodes mic frames (`f64 capture-ms + int16 PCM`), keeps the 800 ms pre-roll ring, maps sample positions to the browser clock. Audio stays in memory and is never written to disk. |
| `VoiceActivityDetector` | `vad/silero.py` | Silero VAD v5.1.2 ONNX (MIT licence, SHA-256 pinned), 512-sample windows with 64-sample context and per-session recurrent state. |
| `ShrutiSTTAdapter` | `stt/shruti.py` | `shruti.cact` on cactus-compute 4.3.1, loaded once. **Native streaming** (`Whistle.stream` → `cactus_stream_transcribe_process`) for partials, plus batch `transcribe` for snapshots and final transcripts. Everything runs on one dedicated worker thread with a priority queue: batch jobs on the critical path jump ahead of stream chunks. |
| `TranscriptStabilityManager` | `stt/stability.py` | Committed words become the stable prefix; the engine's `pending` tail is the unstable suffix. Removes repeated words across pass boundaries and assigns revision ids. |
| text heuristics | `speculation/text.py` | Normalisation (case, punctuation, fillers, split contractions like `don t`), completeness verdicts (`complete` / `uncertain` / `incomplete`), correction cues, English and Hindi function words. |
| `SpeculativeResponseManager` | `speculation/manager.py` | Decides when speculation may start (stable text only, complete-looking, debounce, per-turn and per-minute budgets). Validation requires an exact normalised match with the final transcript. |
| `GeminiStreamingAdapter` | `llm/gemini.py` | google-genai async streaming, one client and pooled HTTP/2 connections for the process lifetime, keep-alive pings during sessions, minimal thinking, cancellation. Each model candidate is verified with a real request before it is used. |
| `PhraseSegmenter` | `tts/segmenter.py` | Streamed text becomes speakable phrases. The first phrase goes out at the first sentence end or clause boundary of 2+ words. It never splits numbers, abbreviations or initials, and cuts hard at 220 characters, inside Paradee's 510-phoneme limit. A max-wait flush releases text that has waited 350 ms without punctuation. |
| `ParadeeTTSAdapter` | `tts/paradee_tts.py` | Paradee model **v1.2** (HF revision `v1.2`), INT8 ONNX, CPU execution provider, 4 intra-op threads, misaki G2P. Edge silence is trimmed and controlled pauses added (see below). Runs in a dedicated thread. |
| `Generation` | `pipeline/generation.py` | One candidate response: a reader task (Gemini), a segmenter task and a speaker task (TTS), all concurrent. Holds ids and timings. Has a look-ahead budget while still speculative. |
| `PlaybackGate`, `AudioQueueManager` | `pipeline/playback.py` | Holds audio until release and drops it on cancel. Applies backpressure from the client's reported buffer. |
| `SessionManager` | `session/manager.py` | State machine, turn detection, pause snapshots, endpointing, validation, continuation merge, barge-in, history and metrics. |
| `LatencyTracker` | `metrics/latency.py` | Per-turn and aggregate measurements. Server stage durations and client-clock end-to-end values are never mixed. |
| `Engines` | `engines.py` | Loads all models once with real, ordered initialisation steps that are pushed to the UI. |

Providers sit behind small protocols (`stt/base.py`, `llm/base.py`), so another STT, LLM or TTS engine can be added
without touching the session logic.

## The speculative turn, step by step

1. **Speech start.** Silero reports speech for 96 ms, or 160 ms at a higher threshold while Iris is audible, so her own echo does not trigger it. The utterance starts with 200 ms of pre-roll. A native Shruti stream opens, and partials (`stt.partial`, stable plus unstable text) are shown live.
2. **Pause snapshot (96 ms of silence).** Buffered stream audio is flushed. The utterance so far is transcribed in one batch pass, about 50–150 ms on this CPU. Batch output is noticeably more accurate than streaming partials in our measurements.
3. **Speculation.** If that text looks complete, a speculative `Generation` starts at once: Gemini streams, phrases are segmented, and Paradee synthesises the first two phrases. Nothing is sent to the browser yet. Mid-speech speculation from committed stream text is also allowed, under stricter rules: no correction cues, at least 3 words, and an empty pending tail.
4. **Endpoint.** The wait depends on the snapshot's verdict: 224 ms for `complete`, 480 ms for `uncertain` (a lone greeting, or a trailing relational noun like "what is the capital"), and 800 ms for `incomplete` (a trailing conjunction, preposition or auxiliary, or a dangling correction such as "...actually"). If speech resumes, the snapshot and the candidate are cancelled.
5. **Final transcript.** If only silence followed the snapshot, the snapshot *is* the transcript of the same audio and is reused at 0 ms. Otherwise a batch pass runs.
6. **Validation.** If the candidate's request equals the final transcript after normalisation, it is released: `playback.release`, then held text and audio are flushed in order. Otherwise the candidate is cancelled and a new generation starts from the final transcript and is released immediately. A near match is never accepted.
7. **Playback.** The browser plays phrase chunks back to back in one AudioWorklet and reports `started`, `progress`, `ended` and `stopped` with clock-mapped timestamps.

### Why the speculative audio can never be heard
* The server sends no audio for a generation until `playback.release`. The gate holds it and drops it on cancel.
* `release()` snapshots the text and held frames and flips `released` with no `await` in between. The transport only enqueues, so concurrent output cannot overtake the flush.
* The browser drops every chunk whose generation id is not the released one, and the playback worklet drops it again.
* Tests (`assert_safe`) check on every scenario that each audio frame arrived after its generation's release.

## Turn-taking edge cases
* **Mid-sentence pause.** An `incomplete` or `uncertain` verdict waits longer and does not speculate. Speech that resumes cancels any candidate.
* **Continuation merge.** If the user speaks again before Iris is audible, or within 1.2 s of her starting, the response is cancelled and both utterances' audio is merged and transcribed as one request. This handles "Open the door. — Actually, don't open it." and comma pauses longer than the endpoint. History drops the superseded user message.
* **Barge-in.** Later speech while Iris is audible cancels her immediately: `playback.cancel`, a 6 ms fade, queue cleared, the Gemini stream cancelled and TTS tasks cancelled. History stores only what was actually heard, derived from the played-sample count reported by the browser and the per-phrase sample offsets, and marked `[interrupted]`.
* **Stop or disconnect.** All generations are cancelled, the STT stream ends, the microphone is released and no event follows.

## Measured TTS detail
Paradee v1.2 pads every phrase with about 290 ms of leading and 350 ms of trailing silence, measured on this
machine. Left as is, that adds about 0.3 s to every response and about 0.6 s gaps between phrases. The adapter trims
edges at an amplitude of 0.006, keeping 12 ms of onset and 45 ms of decay with 4 ms raised-cosine fades, then
appends 170 ms after a sentence, 90 ms after a clause and 40 ms after a hard cut.

## WebSocket protocol
* **Client → server binary.** `float64 capture-epoch-ms` followed by `int16[]` 16 kHz mono, 20 ms per frame. Frames over 16 KB are rejected; the rate is capped at 200 frames/s.
* **Server → client binary.** A 16-byte header `<u8 kind=1, u8 flags, u16 0, u32 gen_id, u32 seq, u32 rate=24000>` followed by `int16[]` PCM.
* **Client → server JSON** (pydantic-validated, 8 KB max): `session.start{config}`, `session.update`, `session.stop`, `microphone.mute|unmute`, `conversation.clear`, `playback.started|progress|ended|stopped|underrun`, `ping`, `system.retry_llm`.
* **Server → client JSON:** `system.status`, `session.ready`, `state`, `speech.started|ended|aborted`, `stt.partial`, `stt.final`, `speculation.started|cancelled`, `playback.release`, `llm.delta`, `llm.completed`, `tts.done`, `playback.cancel`, `response.interrupted`, `turn.completed`, `metrics.update`, `error`. Every event carries `session_id` and `seq`; response events also carry `turn_id`, `gen_id` and `revision`.

## Session states
`OFFLINE` (no connection), `INITIALIZING`, `READY` (models up, no session), `LISTENING`, `PROCESSING` (end of turn,
response not yet audible), `SPEAKING`, `INTERRUPTED` (shown for 350 ms after a barge-in), `MUTED`, `ERROR`. The STT, LLM and
TTS activity flags are published separately, because the stages overlap.

## Latency definitions
* **Primary:** first audible sample minus the actual end of user speech.
* **Secondary:** first audible sample minus the moment the browser received `speech.ended`.
* The browser stamps capture times in the AudioWorklet (hardware input latency is not exposed and not included), and
  audible times with `AudioContext.getOutputTimestamp()`, which includes the browser's output-latency estimate.
* The benchmark harness uses recorded utterances. Its "actual end of speech" comes from the recording's energy
  envelope, and its "audible" time is when software playback starts.

## Security and privacy
The API key is read from `.env` on the backend only and is never sent to the browser. The server binds to `127.0.0.1`
and checks WebSocket origins against `ALLOWED_ORIGINS`. Only one voice session runs at a time. Messages are validated
and size-limited, and audio frames are rate-limited. Audio is kept in memory only and never sent to Gemini; only
transcript text is. `conversation.clear` wipes history, transcripts and buffers. Cactus telemetry is off
(`CACTUS_TELEMETRY=0`), as is Hugging Face Hub telemetry. Use HTTPS/WSS (for example behind a reverse proxy) for
any non-local deployment.

## Threads and CPU
* Event loop: networking, VAD (under 1 ms per window), orchestration.
* `shruti-worker`: all Cactus calls, using the engine's own thread count (`STT_THREADS=0` means automatic).
* `paradee` executor: one thread with 4 ONNX intra-op threads (`TTS_THREADS`). On this 24-thread machine, 1, 2 and 4
  threads gave 40, 31 and 24 ms for a short phrase.
* Gemini: async HTTP/2, no thread.
