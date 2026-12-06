# IRIS AI

*Listen continuously. Think ahead. Speak naturally. Respond instantly.*

IRIS is a real-time, voice-first assistant that runs locally on Windows. You talk; Iris transcribes on your machine,
thinks with Google Gemini, and answers out loud with a local voice.

| Stage | Model | Where it runs |
|---|---|---|
| Speech-to-text | **Shruti** (`udgamlabs/Shruti`, `shruti.cact`) on the official Cactus engine (cactus-compute 4.3.1), English / Hindi / Hinglish | local CPU |
| Voice activity | Silero VAD v5.1.2 (ONNX) | local CPU |
| Language model | **Google Gemini** Flash-Lite / Flash via the official `google-genai` SDK, streamed, minimal thinking | Google API (text only) |
| Text-to-speech | **Paradee 8M v1.2**, INT8 ONNX on ONNX Runtime CPU, voices `af_heart` (default) and `bf_isabella` | local CPU |

How it fits together, including the speculative pipeline and why speculative audio can never be heard:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Measured latency: [docs/BENCHMARK.md](docs/BENCHMARK.md).

## Requirements
* Windows 10/11 (developed and tested on Windows 11), x64
* Python **3.12** (the cactus-compute and onnxruntime wheels used here target it)
* Node.js 20 or newer
* About 1.5 GB of disk for models and packages, and a microphone and speakers (headphones recommended)
* A Gemini API key from https://aistudio.google.com/apikey

## Install (once)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
```
The script creates `backend\.venv`, installs the pinned Python packages and builds the UI. It then downloads and
verifies the models into `models\` (each checked by SHA-256 or pinned revision) and creates `.env` from `.env.example`.

Then open `.env` and set:
```
GEMINI_API_KEY=your-key
```
The key is read only by the backend. It is never sent to the browser, and `.env` is ignored by Git.

## Start (one command)
```powershell
npm run dev
```
Run it in the project folder (or in `frontend`). It starts the Python backend on http://127.0.0.1:8765,
which auto-restarts when backend code changes, and the UI with hot reload on **http://127.0.0.1:5180**. It opens
the browser when Iris is up. The start screen shows real initialisation progress (models loading and warming,
Gemini verification). Press **Start**, allow microphone access, and talk. Ctrl+C stops everything.

* `npm start` builds the UI once and serves everything from http://127.0.0.1:8765, without reload.
* Without npm: `powershell -ExecutionPolicy Bypass -File scripts\start.ps1` does the same as `npm start`, and
  `-Dev` does the same as `npm run dev`.
* The UI port is fixed and strict, so it never moves to another port that the backend's origin check would refuse.
  To change it: `$env:IRIS_UI_PORT=5190; npm run dev`.

If the key is missing or wrong, the local models still load and the UI says what is wrong. Fix `.env` and press
**Retry Gemini**; there is no need to restart.

## Using Iris
* **Start / Stop**: begins or ends the voice session (the microphone is only open during a session).
* **Mute**: stops sending your microphone; Iris finishes what she is saying.
* **Interrupt**: just talk while Iris is speaking. She stops within a fraction of a second, and only the part you
  actually heard is kept in the conversation history.
* **Settings**: microphone, speaker (where the browser supports output selection), voice (`af_heart` / `bf_isabella`),
  speed, input language (Auto or English), VAD sensitivity, speculative generation, diagnostics, clear conversation.
* **Diagnostics** (hidden by default): live state, per-turn latency breakdown, speculation hit rate, TTS real-time
  factor, underruns, the selected Gemini model.

Iris understands English, Hindi and Hinglish, and **speaks English only**, because Paradee v1.2 is an English
voice. She answers Hindi questions in English.

### Voice tools

* **“Iris, what's the weather in Mumbai?”** (or **“Show me the weather report for Mumbai”**) opens current conditions and a five-day forecast popup. Say the city and its country or region when the name is ambiguous. Weather data comes from [Open-Meteo](https://open-meteo.com/).
* **“Iris, search Python tutorial on YouTube.”** (or **“Search on YouTube for …”**, **“Play … on YouTube”**) opens Google results filtered to YouTube in the default browser when Iris runs locally, and displays a result popup with a direct link.
* **“Iris, show me news about space.”** (or **“Show me the news report”**) opens a headline popup with links to the stories. Say **“Show me the latest news”** for a general roundup. Headlines come from [GDELT](https://www.gdeltproject.org/) or [Google News](https://news.google.com/) when GDELT is unavailable or has no matches.

Direct English commands match immediately without an LLM round-trip, while natural-language, Hindi, and Hinglish requests are routed through Gemini function calling using the `weather`, `news`, and `youtube` tool schemas. Tool execution only happens after Iris finalizes and releases the turn (never on speculative speech). The tools need internet access and use keyless providers; Open-Meteo's free API is for non-commercial use.

## Privacy
* Microphone audio is processed in memory on your machine and never recorded to disk.
* Conversational transcripts and their recent history are sent to Google Gemini. Tool commands send their
  search terms to the relevant provider. Raw audio is never sent.
* *Clear conversation* wipes history, transcripts and buffers on the server.
* Cactus and Hugging Face telemetry are disabled.
* The server binds to `127.0.0.1` and only accepts WebSocket connections from the origins in `ALLOWED_ORIGINS`.
  To use it from another machine, put it behind HTTPS/WSS (a reverse proxy) and set `HOST` and `ALLOWED_ORIGINS`
  accordingly.

## Configuration (`.env`)
| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_MODEL` | empty | Empty: the first model in the preference list (gemini-3.5-flash-lite, 3.1-flash-lite, …) that your key lists **and** that answers a real request is chosen at start-up. Set it to force one model. |
| `GEMINI_MAX_OUTPUT_TOKENS` | 400 | Response length cap (the prompt already asks for short spoken answers). |
| `GEMINI_HISTORY_TURNS` | 8 | Conversation turns sent as context. |
| `TTS_VOICE` / `TTS_SPEED` | `af_heart` / 1.0 | Default voice and speed (also changeable in the UI). |
| `TTS_THREADS` | 2 in the example (code default 4) | ONNX intra-op threads for Paradee. |
| `SPECULATIVE_GENERATION` | true | Start Gemini during the pause before the end of turn is confirmed. |
| `VAD_*` | see file | Speech confirmation, end-of-turn silence, pre-roll. |
| `HOST`, `PORT`, `ALLOWED_ORIGINS` | 127.0.0.1, 8765, localhost origins | Server binding and allowed browser origins. |

## Tests and benchmark
```powershell
powershell -ExecutionPolicy Bypass -File scripts\test.ps1
```
This runs unit tests, the real-model pipeline scenarios (real Shruti, Silero and Paradee driven through the real
session code by recorded utterances), WebSocket protocol tests, live Gemini tests (skipped without a key), and the
frontend type-check. Pipeline tests that do not test Gemini itself use a scripted LLM, so they are deterministic.

```powershell
backend\.venv\Scripts\python.exe scripts\benchmark.py --turns 56
```
The benchmark starts a fresh server, measures cold start, and runs 56 real turns (English, Hindi, Hinglish, a
barge-in every 10th turn) through the real WebSocket with real Gemini. It writes
`docs\benchmark-results.json`.

## Project Structure

```
Flowshift Jarvis/
├── backend
│   ├── app
│   │   ├── audio
│   │   │   ├── __init__.py
│   │   │   └── capture.py
│   │   ├── llm
│   │   │   ├── __init__.py
│   │   │   ├── base.py
│   │   │   ├── gemini.py
│   │   │   └── prompts.py
│   │   ├── metrics
│   │   │   ├── __init__.py
│   │   │   └── latency.py
│   │   ├── pipeline
│   │   │   ├── __init__.py
│   │   │   ├── generation.py
│   │   │   └── playback.py
│   │   ├── session
│   │   │   ├── __init__.py
│   │   │   └── manager.py
│   │   ├── speculation
│   │   │   ├── __init__.py
│   │   │   ├── manager.py
│   │   │   └── text.py
│   │   ├── stt
│   │   │   ├── __init__.py
│   │   │   ├── base.py
│   │   │   ├── shruti.py
│   │   │   └── stability.py
│   │   ├── tool_calling
│   │   │   ├── __init__.py
│   │   │   ├── controller.py
│   │   │   ├── schema.py
│   │   │   └── tool.py
│   │   ├── tts
│   │   │   ├── __init__.py
│   │   │   ├── paradee_tts.py
│   │   │   └── segmenter.py
│   │   ├── vad
│   │   │   ├── __init__.py
│   │   │   └── silero.py
│   │   ├── websocket
│   │   │   ├── __init__.py
│   │   │   ├── handler.py
│   │   │   └── protocol.py
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── engines.py
│   │   └── main.py
│   ├── tests
│   │   ├── fixtures
│   │   │   ├── changed.wav
│   │   │   ├── door.wav
│   │   │   ├── hello.wav
│   │   │   ├── hindi_joke.wav
│   │   │   ├── hindi.wav
│   │   │   ├── hinglish_weather.wav
│   │   │   ├── hinglish.wav
│   │   │   ├── joke.wav
│   │   │   ├── long.wav
│   │   │   ├── manifest.json
│   │   │   ├── midpause.wav
│   │   │   ├── q_add.wav
│   │   │   ├── q_book.wav
│   │   │   ├── q_climate.wav
│   │   │   ├── q_dinner.wav
│   │   │   ├── q_egg.wav
│   │   │   ├── q_france.wav
│   │   │   ├── q_leap.wav
│   │   │   ├── q_light.wav
│   │   │   ├── q_octopus.wav
│   │   │   ├── q_python.wav
│   │   │   ├── q_romeo.wav
│   │   │   ├── q_sleep.wav
│   │   │   ├── q_spanish.wav
│   │   │   ├── q_thanks.wav
│   │   │   ├── sapi_hello.wav
│   │   │   ├── sapi_math.wav
│   │   │   ├── sapi_name.wav
│   │   │   ├── sapi_photosynthesis.wav
│   │   │   └── time.wav
│   │   ├── __init__.py
│   │   ├── conftest.py
│   │   ├── harness.py
│   │   ├── stub_llm.py
│   │   ├── test_gemini_live.py
│   │   ├── test_pipeline.py
│   │   ├── test_tools.py
│   │   ├── test_units.py
│   │   └── test_websocket.py
│   ├── pytest.ini
│   └── requirements.txt
├── docs
│   ├── ARCHITECTURE.md
│   ├── benchmark-results.json
│   └── BENCHMARK.md
├── frontend
│   ├── public
│   │   ├── worklets
│   │   │   ├── capture-processor.js
│   │   │   └── playback-processor.js
│   │   └── favicon.svg
│   ├── src
│   │   ├── audio
│   │   │   ├── AudioEngine.ts
│   │   │   └── resample.ts
│   │   ├── components
│   │   │   ├── Controls.tsx
│   │   │   ├── ConversationPanel.tsx
│   │   │   ├── DiagnosticsPanel.tsx
│   │   │   ├── Header.tsx
│   │   │   ├── SettingsPanel.tsx
│   │   │   └── StatusBlock.tsx
│   │   ├── hooks
│   │   │   ├── useIris.ts
│   │   │   └── useSettings.ts
│   │   ├── services
│   │   │   └── socket.ts
│   │   ├── tool-calling
│   │   │   ├── controller.ts
│   │   │   ├── schema.ts
│   │   │   ├── tool-popup.css
│   │   │   ├── tool.ts
│   │   │   └── ToolPopup.tsx
│   │   ├── types
│   │   │   └── protocol.ts
│   │   ├── visualization
│   │   │   └── NeuralOrb.tsx
│   │   ├── App.tsx
│   │   ├── index.css
│   │   └── main.tsx
│   ├── index.html
│   ├── package-lock.json
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
├── scripts
│   ├── benchmark.py
│   ├── dev.mjs
│   ├── download_models.py
│   ├── install.ps1
│   ├── make_fixtures.py
│   ├── start.ps1
│   └── test.ps1
├── .env.example
├── package.json
└── README.md
```

## Troubleshooting
* **"Microphone permission denied"**: allow the microphone for 127.0.0.1 in the browser's site settings, then press Start.
* **No Gemini model answered**: the start screen lists each model tried and why it failed (for example "no longer
  available to new users" or "overloaded"). Check the key, or set `GEMINI_MODEL` to a model your key can use.
* **Iris hears herself**: use headphones, or lower the speaker volume. Barge-in requires stronger and longer speech
  while Iris is talking, and the browser's echo cancellation is on, but open speakers at high volume can still
  trigger it.
* **Port in use**: change `PORT` in `.env`, and add the new origin to `ALLOWED_ORIGINS`.
