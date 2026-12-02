"""Download and verify every local model from its official source (idempotent; cached afterwards).

  * Shruti    udgamlabs/Shruti            shruti.cact (sha256 pinned to the released file)
  * Paradee   sahilmahendrakar/Paradee-8M-v1.2 @ revision v1.2: onnx/paradee_int8.onnx + config.json
  * misaki    English G2P data + spaCy en_core_web_sm (used by Paradee's official phonemiser)
  * Cactus    engine library for this platform (fetched by cactus-compute on first load)
  * Silero    VAD v5.1.2 ONNX (sha256 pinned)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("CACTUS_TELEMETRY", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from app.config import settings  # noqa: E402
from app.stt.shruti import ShrutiSTTAdapter  # noqa: E402
from app.tts.paradee_tts import ParadeeTTSAdapter  # noqa: E402
from app.vad.silero import ensure_silero  # noqa: E402


def main() -> int:
    ok = True
    try:
        stt = ShrutiSTTAdapter(settings.stt_model_id, settings.stt_model_file, settings.stt_model_sha256)
        print("Shruti  :", stt.download(), "(sha256 verified)")
        stt.load()
        print("Cactus  : engine library ready, cactus-compute", stt.engine_version)
    except Exception as e:  # noqa: BLE001
        ok = False
        print("Shruti  : FAILED -", e)
    try:
        tts = ParadeeTTSAdapter(settings.tts_model_id, settings.tts_version)
        tts.load()
        tts.warm_up()          # also downloads misaki / spaCy data for both voices
        print(f"Paradee : model v1.2 @ {tts.model_revision} (package {tts.package_version}), voices af_heart + bf_isabella OK")
    except Exception as e:  # noqa: BLE001
        ok = False
        print("Paradee : FAILED -", e)
    try:
        print("Silero  :", ensure_silero(settings.models_dir), "(sha256 verified)")
    except Exception as e:  # noqa: BLE001
        ok = False
        print("Silero  : FAILED -", e)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
