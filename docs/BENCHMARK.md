# IRIS AI — Benchmark report

Raw data: [`benchmark-results.json`](benchmark-results.json) (run 2, every turn with transcript, reply and stage
timings). Reproduce with `backend\.venv\Scripts\python.exe scripts\benchmark.py --turns 56`.

## What was measured, and what was not
| Class | Covered here? |
|---|---|
| **Simulated transport + software playback.** Real Shruti, Silero, Gemini and Paradee; the real server process; the real WebSocket protocol. Recorded 16 kHz utterances are streamed as 20 ms frames in real time. Received audio is "played" on a software clock: the first sample counts as audible when its chunk arrives, then the buffer drains in real time. | **Yes. All numbers below are this class.** |
| Browser software playback (AudioWorklet, `getOutputTimestamp`) | Functionally verified: a recorded question fed in as the microphone in the real UI was answered aloud and the session stayed connected. These turns were not timed for this report. The UI's Diagnostics panel shows these values live per turn. |
| Physical audible latency (microphone → speaker → ear) | **Not measured.** That needs a hardware loopback. It would add the device input and output latency (typically 10–40 ms each on Windows), which none of the numbers below include. |

Machine: Windows 11, Intel 24-thread CPU (family 6, model 198), 33.8 GB RAM, Python 3.12.10, CPU-only inference.
Models: Shruti `shruti.cact` on cactus-compute 4.3.1 · Paradee 8M **v1.2** (HF revision `ed2934d…`, INT8 ONNX, package
1.3.1) · Silero VAD v5.1.2 · Gemini **gemini-3.5-flash-lite** (auto-selected and verified, minimal thinking).

The workload was 56 turns: 24 English utterances and 4 Hindi/Hinglish ones in a cycle, a barge-in on every 10th turn, and
the hard cases included: a mid-sentence pause, "open the door — actually, don't open it", and a changed question.
Barge-in turns have no primary latency, because the measured reply is the one to the interrupting utterance.

## Latency definitions
* **Primary:** first audible sample minus the *actual* end of user speech, taken from the recording's energy
  envelope (not the VAD).
* **Secondary:** first audible sample minus the client's receipt of `speech.ended` (the confirmed end of turn).

## Results (run 2: current code)
| Metric | n | median | P90 | P95 | min | max |
|---|---|---|---|---|---|---|
| **Primary latency, warm** (speech end → first audible) | 50 | **899 ms** | 1227 | 1382 | 721 | 1694 |
| Primary, speculative hit | 47 | 886 ms | 1110 | 1210 | 721 | 1332 |
| Primary, no usable speculation | 3 | 1448 ms | — | — | 1423 | 1694 |
| Primary, English | 42 | 899 ms | 1218 | 1413 | 721 | 1694 |
| Primary, Hindi / Hinglish | 8 | 903 ms | 1220 | 1276 | 785 | 1332 |
| **Secondary latency** (end-of-turn event → first audible) | 51 | **614 ms** | 869 | 925 | 460 | 1100 |
| First turn after start-up (primary) | 1 | 987 ms | | | | |

Distribution of warm primary latency: 0 of 50 turns at ≤ 500 ms, 6 at ≤ 800 ms, 36 at ≤ 1000 ms.

**The 300–500 ms target was not reached.** Gemini's time to first token alone (median 538 ms, below) is longer than
the whole target.

### Where the time goes (server stage timings, median)
| Stage | median | P90 |
|---|---|---|
| End-of-turn silence wait (VAD endpoint) | 221 ms | 271 |
| Final transcript (pause snapshot reused) | 0 ms | 0 |
| Gemini time to first token, measured from request start | 538 ms | 737 |
| Gemini first speakable phrase | 600 ms | 817 |
| Paradee first phrase synthesis | 58 ms | 98 |
| Speculative head start (generation began before the endpoint) | 85 ms | 104 |
| Endpoint → first audio sent | 610 ms | 866 |

How a typical turn adds up:
1. About 96 ms of silence triggers the pause snapshot.
2. The snapshot transcription takes tens of milliseconds, and the speculative Gemini request starts.
3. The first phrase arrives about 600 ms later.
4. Paradee synthesises it in about 60 ms.
5. It is released as soon as the endpoint confirms the transcript, by which time it is already waiting.

The endpoint wait is hidden behind Gemini on speculative hits. **The cloud LLM's first-token latency is the
bottleneck**; local STT (snapshot reuse makes the final transcript free) and TTS (real-time factor about 0.026) are
not.

### Other metrics
| Metric | Value |
|---|---|
| Turns completed / timeouts | 56 / 0 |
| **Unreleased speculative audio delivered** (safety check on every audio frame) | **0** |
| Speculation: started / validated hits / cancelled | 64 / 61 / 3 (hit rate 95.3 %) |
| Gemini requests (of which speculative) | 73 (64) |
| Wasted speculative requests per useful request | 0.043 |
| Continuation merges (user resumed before or just after Iris started) | 9 |
| Barge-ins | 5 |
| Speech onset → playback stopped (barge-ins and merges, n=11) | median 151 ms, P95 168 ms, max 181 ms. This includes the deliberate 160 ms confirmation window that keeps Iris's own echo from interrupting her. |
| TTS real-time factor (synthesis time / audio time) | median 0.026, P95 0.038 |
| Software playback underruns | 0 |
| Cold start (process launch → all models loaded, warmed, Gemini verified; models already on disk) | 5.5 s (Paradee warm-up of both voices 2.0 s, Paradee load 1.0 s, Gemini verification 1.1 s, Shruti 0.4 s) |
| Server CPU (percent of one core, 0.5 s samples) | mean 15.6 %, P95 84 %, max 184 % |
| Server memory (RSS) | median 954 MB, max 1038 MB |

## Run 1 → run 2: what changed
Run 1 used the previous end-of-sentence heuristic. Its slowest turns all waited the full 800 ms "incomplete" endpoint
and got no speculation, because the transcript ended in a preposition or demonstrative ("what is python **used
for**", "…why it needs electricity **to do that**"). A narrow exception now treats a stranded preposition after a verb
or pronoun in a wh-question, and "do/like + that/this", as finished. "what is the capital of" still waits. Unit tests
cover both sides, and all 62 tests pass.

| | Run 1 | Run 2 |
|---|---|---|
| Primary median / P90 / P95 | 970 / 1490 / 1589 ms | **899 / 1227 / 1382 ms** |
| Speculative hit rate | 91.7 % | 95.3 % |
| Wasted speculative requests per useful request | 0.071 | 0.043 |
| "what is python used for" (two turns) | 1483, 1592 ms | 837, 828 ms |

Network conditions to Gemini differ between runs, so compare these within the run-to-run noise of a few tens of
milliseconds.

## Known limits and next levers
* **Gemini TTFT** (about 540 ms median) sets the floor. Options outside this build: a faster or regional endpoint, or
  a future faster Flash-Lite. Changing the model is a configuration change (`GEMINI_MODEL`).
* **Starting speculation earlier**, mid-speech from stable partials, could hide more of the first-token time. Shruti's
  streaming partials were less accurate than batch passes in our tests, so mid-speech speculation is deliberately
  strict. Loosening it trades extra Gemini requests for latency.
* "what is your name" ends on a relational noun ("name"). It gets the 480 ms "uncertain" wait and no speculation
  (1423 ms in run 2).
* "…actually, tell me a joke instead" is meant to be slow: the correction cue makes Iris wait for the full request.
* Physical audible latency has not been measured; see the first section.
