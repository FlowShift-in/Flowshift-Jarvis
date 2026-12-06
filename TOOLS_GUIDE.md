# IRIS AI — Tool Calling & Custom Tools Guide

A practical guide for building, understanding, and extending voice tools in **IRIS AI**. Whether you are learning how real-time AI voice assistants work or following along with a tutorial to add your own capabilities, this guide walks through every piece of the tool-calling pipeline from voice input to the browser popup.

---

## Table of Contents

1. [How Tool Calling Works in IRIS](#1-how-tool-calling-works-in-iris)
2. [Architecture & Event Flow](#2-architecture--event-flow)
3. [Built-in Tools](#3-built-in-tools)
4. [Step-by-Step: Create Your Own Custom Tool](#4-step-by-step-create-your-own-custom-tool)
   - [Step 1: Define the Schema (`backend/app/tool_calling/schema.py`)](#step-1-define-the-schema-backendapptool_callingschemapy)
   - [Step 2: Implement the Controller (`backend/app/tool_calling/controller.py`)](#step-2-implement-the-controller-backendapptool_callingcontrollerpy)
   - [Step 3: Add Optional Fast-Path Voice Matching (`backend/app/tool_calling/tool.py`)](#step-3-add-optional-fast-path-voice-matching-backendapptool_callingtoolpy)
   - [Step 4: Update Prompt Guidance (`backend/app/llm/prompts.py`)](#step-4-update-prompt-guidance-backendappllmpromptspy)
   - [Step 5: Add Frontend Types & Popup UI (`frontend/src/tool-calling/`)](#step-5-add-frontend-types--popup-ui-frontendsrctool-calling)
   - [Step 6: Write Tests & Verify](#step-6-write-tests--verify)
5. [Best Practices for Voice-First AI Tools](#5-best-practices-for-voice-first-ai-tools)

---

## 1. How Tool Calling Works in IRIS

IRIS uses a **hybrid two-tier tool-calling design** built for low latency and conversational flexibility:

1. **Fast-path voice matching (`find_tool` in `backend/app/tool_calling/tool.py`)**
   - Clear, explicit English commands (such as *"Iris, what's the weather in Mumbai?"* or *"Search Python tutorial on YouTube"*) match immediately on the finalized transcript with zero LLM round-trip.
2. **Gemini Function Calling (`TOOL_SCHEMAS` in `backend/app/tool_calling/schema.py` + `GeminiStreamingAdapter.stream_with_tools` in `backend/app/llm/gemini.py`)**
   - Conversational, indirect, Hindi, or Hinglish requests (such as *"Is it going to rain in Pune today?"*, *"Tell me the latest news report about AI"*, or *"कल दिल्ली का मौसम कैसा रहेगा?"*) are handled by Gemini using JSON function-calling schemas.
   - Gemini emits a structured `ToolCall` instead of guessing or saying it lacks live data.

### Speculation Safety Rule

IRIS uses speculative generation during short speech pauses to reduce voice latency. However, **tools never execute speculatively**:

- `SessionManager._start_candidate()` skips regex-matched tools while the user might still be speaking.
- If Gemini emits a `ToolCall` during a speculative turn, `Generation._reader()` holds at `await self._released_evt.wait()`.
- Only after the turn is finalized and `Generation.release()` runs (`playback.release` sent to the browser) does `SessionManager._run_tool()` execute the tool. If the user keeps speaking and cancels speculation, the tool never runs.

---

## 2. Architecture & Event Flow

```text
User speaks ("Show me the weather report in Pune")
  │
  ▼
SessionManager._finalize()  [backend/app/session/manager.py]
  ├─ find_tool(text) matches? ──▶ Generation(reply=lambda: _run_tool(g, call))
  └─ else ──────────────────────▶ GeminiStreamingAdapter.stream_with_tools()
                                    └─ emits ToolCall(name="weather", query="Pune")
  │
  ▼ (after Generation.release() sends `playback.release`)
SessionManager._run_tool(gen, call)
  ├─ sends JSON: {"type": "tool.started", gen_id, tool, query}
  ├─ awaits run_tool(call, open_browser=self.open_browser)
  │    ├─ success ─▶ sends JSON: {"type": "tool.completed", gen_id, tool, query, data}
  │    │             returns result.speech ─▶ PhraseSegmenter ─▶ Paradee TTS ─▶ Audio
  │    └─ ToolError ─▶ sends JSON: {"type": "tool.failed", gen_id, tool, query, message}
  │                    returns error message ─▶ spoken via TTS
  │
  ▼
Browser [frontend/src/hooks/useIris.ts]
  └─ updateToolPanel() [frontend/src/tool-calling/controller.ts]
       └─ <ToolPopup /> [frontend/src/tool-calling/ToolPopup.tsx]
```

### Key Files

| Layer | File | Responsibility |
|---|---|---|
| Backend schema | `backend/app/tool_calling/schema.py` | `ToolName`, `ToolCall`, Pydantic payload models, `TOOL_SCHEMAS` (Gemini function declarations), `parse_tool_call` |
| Backend execution | `backend/app/tool_calling/controller.py` | `run_tool()`, external API calls, timeout/error handling (`ToolError`) |
| Fast-path matcher | `backend/app/tool_calling/tool.py` | `find_tool()` regex matcher + correction guard (`_CORRECTION`) |
| LLM adapter | `backend/app/llm/gemini.py` | Builds `types.FunctionDeclaration` list from `TOOL_SCHEMAS` and streams text or `ToolCall` |
| LLM instructions | `backend/app/llm/prompts.py` | `TECH_NOTE` and `TOOL_INSTRUCTION` guiding when to call tools vs. answer conversationally |
| Pipeline & session | `backend/app/pipeline/generation.py`, `backend/app/session/manager.py` | Release gating, `tool.started` / `tool.completed` / `tool.failed` events, TTS speech output |
| Frontend state | `frontend/src/tool-calling/schema.ts`, `frontend/src/tool-calling/controller.ts`, `frontend/src/hooks/useIris.ts` | WebSocket event types and `ToolPanel` state transitions (`loading` → `complete` / `error`) |
| Frontend popup UI | `frontend/src/tool-calling/ToolPopup.tsx`, `frontend/src/tool-calling/tool-popup.css` | Renders the floating popup card and per-tool report views |

---

## 3. Built-in Tools

| Tool Name | Provider | What It Returns |
|---|---|---|
| `weather` | Open-Meteo Geocoding + Forecast APIs | Current temperature, feels-like, humidity, wind speed, weather code, day/night flag, and 5-day forecast (`Weather`) |
| `news` | GDELT Doc API (with Google News RSS fallback) | Up to 8 deduplicated headlines with publisher, URL, and timestamp (`News`) |
| `youtube` | Google Search (`site:youtube.com`) / YouTube home | Search URL; opens the local default browser when connected over loopback and shows a link card (`YouTube`) |

---

## 4. Step-by-Step: Create Your Own Custom Tool

As an example, let's walk through adding a **`dictionary`** tool that looks up a word definition using a public dictionary API and shows a definition card in the UI.

### Step 1: Define the Schema (`backend/app/tool_calling/schema.py`)

1. Add the new tool name to `ToolName`.
2. Create a Pydantic model for the structured data sent to the frontend popup.
3. Add the model to `ToolResult.data`.
4. Add a schema entry to `TOOL_SCHEMAS` so Gemini knows when and how to call it.
5. Update `parse_tool_call()` to allow the new tool name.

```python
ToolName = Literal["weather", "youtube", "news", "dictionary"]


class Definition(BaseModel):
    word: str
    phonetic: str | None = None
    part_of_speech: str
    meaning: str
    example: str | None = None
```

Add the Gemini function schema to `TOOL_SCHEMAS`:

```python
    {
        "name": "dictionary",
        "description": "Look up the English definition of a word and display a definition popup.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The single English word to define.",
                },
            },
            "required": ["query"],
        },
    },
```

And update `parse_tool_call`:

```python
def parse_tool_call(name: str | None, args: dict[str, Any] | None) -> ToolCall | None:
    if name not in ("weather", "youtube", "news", "dictionary"):
        return None
    raw_query = (args or {}).get("query", "")
    query = str(raw_query if raw_query is not None else "").strip()[:160]
    return ToolCall(name=name, query=query)
```

> **Note:** `GeminiStreamingAdapter` in `backend/app/llm/gemini.py` automatically reads `TOOL_SCHEMAS` when building `types.Tool(function_declarations=...)`, so you do not need to edit `gemini.py` for new single-`query` tools.

---

### Step 2: Implement the Controller (`backend/app/tool_calling/controller.py`)

Write an async helper that:
- Validates inputs (raise `ToolError(...)` with a friendly spoken message if something is missing).
- Uses the shared `httpx.AsyncClient` (which already runs inside `asyncio.timeout(9)` in `run_tool`).
- Returns `ToolResult(speech=..., data=...)` where `speech` is concise, plain, speakable text (no markdown or raw URLs).

```python
async def _dictionary(client: httpx.AsyncClient, word: str) -> ToolResult:
    if not word:
        raise ToolError("Which word would you like me to define?")
    resp = await client.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}")
    if resp.status_code == 404:
        raise ToolError(f"I couldn't find a definition for {word}.")
    resp.raise_for_status()
    entry = resp.json()[0]
    meaning_block = entry["meanings"][0]
    defn = meaning_block["definitions"][0]
    data = Definition(
        word=entry.get("word", word),
        phonetic=entry.get("phonetic"),
        part_of_speech=meaning_block.get("partOfSpeech", ""),
        meaning=defn["definition"],
        example=defn.get("example"),
    )
    return ToolResult(f"{data.word} means: {data.meaning}", data)
```

Then dispatch `"dictionary"` inside `run_tool()`:

```python
async with httpx.AsyncClient(timeout=7) as client:
    if call.name == "weather":
        return await _weather(client, call.query)
    if call.name == "dictionary":
        return await _dictionary(client, call.query)
    return await _news(client, call.query)
```

---

### Step 3: Add Optional Fast-Path Voice Matching (`backend/app/tool_calling/tool.py`)

If you want explicit voice commands like *"Iris, define serendipity"* to bypass the LLM completely for instant execution, add a compiled regex in `backend/app/tool_calling/tool.py` and check it inside `find_tool()`:

```python
_DICTIONARY = re.compile(
    r"^(?:define|what(?:'s| is) the (?:definition|meaning) of)\s+([a-z-]+)$",
    re.I,
)
```

Inside `find_tool(transcript)`:

```python
    if match := _DICTIONARY.fullmatch(command):
        return ToolCall(name="dictionary", query=match[1].strip()[:160])
```

Even without a regex in `tool.py`, Gemini will still call your tool via `TOOL_SCHEMAS`!

---

### Step 4: Update Prompt Guidance (`backend/app/llm/prompts.py`)

Update `TECH_NOTE` and `TOOL_INSTRUCTION` in `backend/app/llm/prompts.py` to mention the new tool so Gemini knows when to invoke it versus answer conversationally.

---

### Step 5: Add Frontend Types & Popup UI (`frontend/src/tool-calling/`)

1. **`frontend/src/tool-calling/schema.ts`**:
   - Add `"dictionary"` to `ToolName`.
   - Define the `Definition` TypeScript interface matching your Pydantic model.
   - Add `{ tool: "dictionary"; data: Definition }` to `ToolPayload`.

2. **`frontend/src/tool-calling/ToolPopup.tsx`**:
   - Add an entry to the `tools` lookup object (`label`, `icon` from `lucide-react`, `loading` text).
   - Create a `<DictionaryReport definition={panel.data} />` component.
   - Render it in `ToolPopup` when `panel.status === "complete" && panel.tool === "dictionary"`.

3. **`frontend/src/tool-calling/tool-popup.css`**:
   - Optionally add `.tool-popup[data-tool="dictionary"] { --tool-accent: ...; }` and styling for your report card.

---

### Step 6: Write Tests & Verify

Add unit and session tests in `backend/tests/test_tools.py`:
- Test `parse_tool_call` and any new `find_tool` phrases.
- Test the controller handler with `httpx.MockTransport` (no live network flakiness in unit tests).
- Test `SessionManager` release gating (verifying `playback.release < tool.started < tool.completed`).

Run the full verification suite from the project root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\test.ps1
```

And if you are running production builds (`npm start`), rebuild the frontend bundle:

```powershell
cd frontend
npm run build
```

---

## 5. Best Practices for Voice-First AI Tools

- **Keep spoken output short and TTS-friendly:** Return 1–2 plain sentences in `ToolResult.speech` without markdown, emojis, or URLs. Put rich details, links, tables, and charts inside the popup `data`.
- **Always enforce timeouts:** External APIs can stall a voice assistant. Bound network requests inside `run_tool` so the user gets a quick fallback instead of dead air.
- **Give clear error messages:** Raise `ToolError("...")` with a sentence Iris can speak aloud cleanly (for example, *"Which city? Try saying weather in, followed by the city name."*).
- **Guard against false triggers:** Use `_CORRECTION` in `tool.py` and clear descriptions in `TOOL_SCHEMAS` so mid-sentence changes of mind (*"...actually, tell me a joke"*) or general questions (*"What is the difference between weather and climate?"*) are handled conversationally instead of firing a tool.
- **Never run side effects speculatively:** Keep all external HTTP requests, browser launches, or device actions gated behind `Generation.release()`.
