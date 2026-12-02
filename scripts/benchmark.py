"""IRIS AI end-to-end benchmark (real Shruti + Silero + Gemini + Paradee, real WebSocket transport).

    backend\\.venv\\Scripts\\python scripts\\benchmark.py --turns 56

What it does
 1. Starts a FRESH backend process on a spare port and measures cold start (process launch -> all components ready).
 2. Opens a WebSocket session as a simulated browser (tests/harness.py): recorded 16 kHz utterances are streamed as
    20 ms frames in real time, and received audio is "played" on a software clock exactly like the browser's
    playback worklet (first sample audible when the first chunk arrives; drained in real time).
 3. Runs N turns cycling through the fixture set, with a barge-in (talking over Iris) every 10th turn.
 4. Samples the server process CPU / RSS with psutil.
 5. Writes docs/benchmark-results.json (docs/BENCHMARK.md is the written analysis of a run).

Measurement classes (never mixed):
  * "simulated transport + software playback": everything here. Real models and network, real WebSocket, but no
    audio hardware: output-device latency and the acoustic path are not included.
  * physical audible latency needs a microphone/speaker loop and is measured separately in the browser.
Latency definitions:
  * primary   = first audible sample - actual end of user speech (from the recording's energy envelope)
  * secondary = first audible sample - client receipt of the confirmed end-of-turn event (speech.ended)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tests"))

import psutil  # noqa: E402
import websockets  # noqa: E402

from harness import MicFeeder, SimulatedPlayer  # noqa: E402
from app.metrics.latency import pct  # noqa: E402

ENGLISH = ["sapi_hello", "q_france", "q_leap", "q_sleep", "q_climate", "q_book", "q_spanish", "q_add", "q_romeo",
           "q_octopus", "q_egg", "q_thanks", "q_dinner", "q_light", "q_python", "time", "joke", "sapi_math",
           "sapi_photosynthesis", "sapi_name", "long", "door", "changed", "midpause"]
INDIC = ["hindi", "hinglish", "hindi_joke", "hinglish_weather"]


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def st(values, nd: int = 1):
    v = [x for x in values if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "min": round(min(v), nd), "median": round(statistics.median(v), nd),
            "p90": round(pct(v, .9), nd), "p95": round(pct(v, .95), nd), "max": round(max(v), nd),
            "mean": round(statistics.fmean(v), nd)}


async def wait_ready(port: int, proc, timeout=240) -> dict:
    import urllib.request
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("server exited during startup")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=1) as r:
                s = json.loads(r.read())
                if s["finished"]:
                    return s
        except Exception:  # noqa: BLE001
            pass
        await asyncio.sleep(0.1)
    raise TimeoutError("server not ready")


class Sampler:
    def __init__(self, pid: int):
        self.p = psutil.Process(pid)
        self.cpu, self.rss = [], []
        self.task = None

    async def run(self):
        procs = [self.p] + self.p.children(recursive=True)
        for p in procs:
            p.cpu_percent(None)
        while True:
            await asyncio.sleep(0.5)
            try:
                self.cpu.append(sum(p.cpu_percent(None) for p in procs))
                self.rss.append(sum(p.memory_info().rss for p in procs) / 1e6)
            except psutil.Error:
                return


async def run(turns: int, out_dir: Path, port: int | None, voice: str):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    cold = {}
    proc = None
    if port is None:
        port = free_port()
        env["ALLOWED_ORIGINS"] = f"http://127.0.0.1:{port}"
        (BACKEND / "scratch").mkdir(exist_ok=True)
        server_log = open(BACKEND / "scratch" / "benchmark-server.log", "wb")   # never an undrained PIPE
        t_launch = time.perf_counter()
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                                 "--port", str(port), "--log-level", "warning"], cwd=BACKEND, env=env,
                                stdout=server_log, stderr=subprocess.STDOUT)
        status = await wait_ready(port, proc)
        cold["process_launch_to_ready_ms"] = round((time.perf_counter() - t_launch) * 1000)
        cold["steps_ms"] = {s["key"]: s["ms"] for s in status["steps"]}
        if not status["ready"]:
            proc.terminate()
            raise SystemExit(f"Iris is not ready: {status['error']}")
    else:
        import urllib.request
        status = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status").read())
    pid = proc.pid if proc else next(c.pid for c in psutil.net_connections() if c.laddr and c.laddr.port == port and c.status == "LISTEN")
    sampler = Sampler(pid)
    stask = asyncio.create_task(sampler.run())

    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", origin=f"http://127.0.0.1:{port}", max_size=None) as ws:
        sendq: asyncio.Queue = asyncio.Queue()

        async def report(msg):
            await ws.send(json.dumps(msg))
        player = SimulatedPlayer(report)
        mic = MicFeeder(ws.send)

        async def reader():
            async for m in ws:
                if isinstance(m, bytes):
                    await player.on_bytes(m)
                else:
                    await player.on_json(json.loads(m))
        rtask = asyncio.create_task(reader())
        await ws.send(json.dumps({"type": "session.start", "config": {"voice": voice, "speculative": True}}))
        while not player.of_type("session.ready"):
            await asyncio.sleep(0.05)

        plan = []
        cycle = ENGLISH + INDIC
        for i in range(turns):
            plan.append(("barge" if i % 10 == 9 else "normal", cycle[i % len(cycle)]))
        records = []
        for i, (kind, name) in enumerate(plan, 1):
            done_before = len(player.of_type("turn.completed"))
            await mic.silence(0.6)
            fed = await mic.utterance(name)
            rec = {"i": i, "utterance": name, "kind": kind, "speech_end_ms": fed.speech_end_ms}
            if kind == "barge":
                # wait until Iris is audible for ~1 s, then talk over her with the next utterance
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 20 and len(player.audible) <= len(records) and not player.of_type("turn.completed")[done_before:]:
                    await mic.silence(0.05)
                await mic.silence(1.0)
                barge_name = cycle[(i + 7) % len(cycle)]
                rec["barge_with"] = barge_name
                inter_before = len(player.of_type("response.interrupted"))
                await mic.utterance(barge_name)
                rec["interrupted"] = len(player.of_type("response.interrupted")) > inter_before
                done_before = len(player.of_type("turn.completed"))
            t0 = time.perf_counter()
            while len(player.of_type("turn.completed")) <= done_before and time.perf_counter() - t0 < 30:
                await mic.silence(0.1)
            tc = player.of_type("turn.completed")
            if len(tc) <= done_before:
                rec["error"] = "timeout"
                records.append(rec)
                print(f"[{i:02d}] {name:20s} TIMEOUT")
                continue
            last = tc[-1]
            m = last["metrics"]
            gid = last["gen_id"]
            audible = player.audible.get(gid)
            finals = [e for e in player.of_type("stt.final") if e["turn_id"] == last["turn_id"]]
            reply = [e for e in player.of_type("llm.completed") if e["gen_id"] == gid]
            rec.update({
                "turn_id": last["turn_id"], "gen_id": gid,
                "transcript": finals[-1]["text"] if finals else None,
                "reply": reply[-1]["text"] if reply else None,
                "primary_ms": (audible - fed.speech_end_ms) if (audible and kind == "normal") else None,
                "server_e2e_ms": m.get("e2e_ms"), "secondary_ms": m.get("event_to_audio_ms"),
                "endpoint_delay_ms": m.get("endpoint_delay_ms"), "stt_final_ms": m.get("stt_final_ms"),
                "llm_ttft_ms": m.get("llm_ttft_ms"), "llm_first_phrase_ms": m.get("llm_first_phrase_ms"),
                "tts_first_ms": m.get("tts_first_ms"), "tts_rtf": m.get("tts_rtf"),
                "head_start_ms": m.get("head_start_ms"), "endpoint_to_send_ms": m.get("endpoint_to_send_ms"),
                "speculative_hit": m.get("speculative_hit"),
            })
            records.append(rec)
            print(f"[{i:02d}] {name:20s} primary={rec['primary_ms'] and round(rec['primary_ms'])!s:>5} ms "
                  f"ttft={m.get('llm_ttft_ms') and round(m['llm_ttft_ms'])!s:>4} hit={m.get('speculative_hit')!s:5} "
                  f"| {rec['transcript']!r} -> {(rec['reply'] or '')[:70]!r}")
            await mic.silence(0.4)
        summary_evt = [e for e in player.of_type("metrics.update")][-1]["summary"]
        await ws.send(json.dumps({"type": "session.stop"}))
        rtask.cancel()
        player.close()
        violations = player.violations
        underruns = player.underruns
    stask.cancel()
    if proc:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()

    ok = [r for r in records if "error" not in r]
    normal = [r for r in ok if r["kind"] == "normal"]
    warm = normal[1:]
    result = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "machine": {"platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": psutil.cpu_count(),
                    "ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "python": platform.python_version()},
        "models": status.get("models"),
        "measurement_class": "simulated transport + software playback (real models, real Gemini, real WebSocket; no audio hardware)",
        "turns_planned": turns, "turns_completed": len(ok), "timeouts": len(records) - len(ok),
        "cold_start": cold,
        "first_turn_primary_ms": normal[0]["primary_ms"] if normal else None,
        "primary_latency_ms_warm": st([r["primary_ms"] for r in warm]),
        "secondary_latency_ms": st([r["secondary_ms"] for r in normal]),
        "server_measured_e2e_ms": st([r["server_e2e_ms"] for r in normal]),
        "by_path": {
            "speculative_hit": st([r["primary_ms"] for r in warm if r["speculative_hit"]]),
            "speculative_miss_or_none": st([r["primary_ms"] for r in warm if r["speculative_hit"] is False]),
        },
        "stages_ms": {
            "endpoint_delay": st([r["endpoint_delay_ms"] for r in normal]),
            "stt_final": st([r["stt_final_ms"] for r in normal]),
            "llm_ttft": st([r["llm_ttft_ms"] for r in ok]),
            "llm_first_phrase": st([r["llm_first_phrase_ms"] for r in ok]),
            "tts_first_phrase": st([r["tts_first_ms"] for r in ok]),
            "speculative_head_start": st([r["head_start_ms"] for r in normal]),
            "endpoint_to_first_audio_sent": st([r["endpoint_to_send_ms"] for r in normal]),
        },
        "tts_rtf": st([r["tts_rtf"] for r in ok], 4),
        "speculation": summary_evt["speculation"],
        "gemini_requests": summary_evt["llm_requests"],
        "gemini_speculative_requests": summary_evt["llm_speculative_requests"],
        "speculative_request_overhead": round(summary_evt["speculation"]["cancelled"] / max(1, summary_evt["llm_requests"] - summary_evt["speculation"]["cancelled"]), 3),
        "continuations": summary_evt.get("continuations"),
        "interruptions": summary_evt["interruptions"],
        # user speech onset (VAD) -> playback stopped, for every time user speech stopped audible Iris:
        # barge-ins and continuation merges (talking again right after she started)
        "speech_to_stop_latency_ms": st(summary_evt["interruption_ms"].get("all", [])),
        "playback_underruns_software": underruns,
        "safety_violations": violations,
        "cpu_percent_of_one_core": st(sampler.cpu), "rss_mb": st(sampler.rss),
        "turns": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark-results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "turns"}, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=56)
    ap.add_argument("--port", type=int, default=None, help="use an already running server instead of launching one")
    ap.add_argument("--voice", default="af_heart")
    a = ap.parse_args()
    asyncio.run(run(a.turns, ROOT / "docs", a.port, a.voice))
