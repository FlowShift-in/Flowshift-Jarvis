"""Generate reproducible spoken test utterances (16 kHz mono WAV) for STT / pipeline tests and benchmarks.

English utterances are synthesised with Paradee v1.2 (af_heart / bf_isabella) and, when available, the Windows
SAPI voice (a different speaker, so STT is not only tested on the TTS's own voice). Hindi/Hinglish utterances are
synthesised with Paradee v1.3's Hindi voice (hf_alpha) -- used ONLY to create test audio; Iris itself speaks with
the pinned v1.2 English model. Pauses are real digital silence inserted between segments.
"""
import json, os, subprocess, sys, tempfile, wave
from pathlib import Path
import numpy as np, soxr

OUT = Path(__file__).resolve().parents[1] / "backend" / "tests" / "fixtures"
OUT.mkdir(parents=True, exist_ok=True)

# name -> list of segments; a segment is (text, voice) or a float pause in seconds
UTTERANCES = {
    "hello": [("Hello, how are you?", "af_heart")],
    "long": [("Can you explain in simple terms how a refrigerator keeps food cold, and why it needs electricity to do that?", "bf_isabella")],
    "midpause": [("What is the capital", "af_heart"), 0.9, ("of Australia?", "af_heart")],
    "changed": [("What is the weather like in", "af_heart"), 0.5, ("actually, tell me a joke instead.", "af_heart")],
    "door": [("Open the door.", "bf_isabella"), 0.35, ("Actually, don't open it.", "bf_isabella")],
    "time": [("What time is it in Tokyo right now?", "af_heart")],
    "joke": [("Tell me a short joke about computers.", "bf_isabella")],
    "q_france": [("What is the capital of France?", "af_heart")],
    "q_leap": [("How many days are there in a leap year?", "bf_isabella")],
    "q_sleep": [("Give me one tip for better sleep.", "af_heart")],
    "q_climate": [("What is the difference between weather and climate?", "bf_isabella")],
    "q_book": [("Can you recommend a good book about space?", "af_heart")],
    "q_spanish": [("How do you say good morning in Spanish?", "bf_isabella")],
    "q_add": [("What is two plus two?", "af_heart")],
    "q_romeo": [("Who wrote Romeo and Juliet?", "bf_isabella")],
    "q_octopus": [("Tell me something interesting about octopuses.", "af_heart")],
    "q_egg": [("How long should I boil an egg?", "bf_isabella")],
    "q_thanks": [("Thanks, that was helpful.", "af_heart")],
    "q_dinner": [("What should I cook for dinner tonight?", "bf_isabella")],
    "q_light": [("How fast does light travel?", "af_heart")],
    "q_python": [("What is Python used for?", "bf_isabella")],
    "hindi": [("आज मौसम कैसा है?", "hf_alpha")],
    "hindi_joke": [("मुझे एक चुटकुला सुनाओ।", "hf_alpha")],
    "hinglish_weather": [("कल का weather कैसा रहेगा?", "hf_alpha")],
    "hinglish": [("मुझे एक अच्छी movie suggest करो।", "hf_alpha")],
}
SAPI = {"sapi_hello": "Hello, how are you?", "sapi_photosynthesis": "Explain photosynthesis in one sentence.",
        "sapi_name": "What is your name?", "sapi_math": "What is twelve times eight?"}


def to16k(a, sr):
    return soxr.resample(np.asarray(a, np.float32), sr, 16000, quality="HQ").astype(np.float32)


def write(path, a):
    pcm = (np.clip(a, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm.tobytes())


def main():
    os.environ.setdefault("CACTUS_TELEMETRY", "0")
    from paradee import Paradee, SAMPLE_RATE
    models = {"1.2": Paradee(version="1.2"), "1.3": None}
    manifest = {}
    for name, segs in UTTERANCES.items():
        parts, text = [np.zeros(int(0.3 * 16000), np.float32)], []
        for s in segs:
            if isinstance(s, float):
                parts.append(np.zeros(int(s * 16000), np.float32)); continue
            t, v = s
            ver = "1.3" if v.startswith("h") else "1.2"
            if models[ver] is None:
                models[ver] = Paradee(version=ver)
            parts.append(to16k(models[ver](t, voice=v), SAMPLE_RATE)); text.append(t)
        parts.append(np.zeros(int(0.6 * 16000), np.float32))
        write(OUT / f"{name}.wav", np.concatenate(parts) * 0.9)
        manifest[name] = {"text": " ".join(text), "source": "paradee"}
    if sys.platform == "win32":
        for name, t in SAPI.items():
            tmp = Path(tempfile.gettempdir()) / f"iris_{name}.wav"
            ps = ("Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  f"$s.SetOutputToWaveFile('{tmp}'); $s.Speak('{t}'); $s.Dispose()")
            r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True)
            if r.returncode or not tmp.exists():
                continue
            with wave.open(str(tmp)) as w:
                sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
                a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
            a = a.reshape(-1, ch).mean(1)
            pad = np.zeros(int(0.3 * 16000), np.float32)
            write(OUT / f"{name}.wav", np.concatenate([pad, to16k(a, sr), pad, pad]))
            manifest[name] = {"text": t, "source": "windows-sapi"}
            tmp.unlink(missing_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(manifest)} fixtures to {OUT}")


if __name__ == "__main__":
    main()
