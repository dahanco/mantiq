"""Download a speech-to-text model into models_cfg/whisper/ (the dashboard's Models page does the same).

    python tools/download_whisper.py [large-v3-turbo-q5_0|large-v3-turbo]

The default (ggml-large-v3-turbo-q5_0.bin, ~574 MB) is the recommended speed/accuracy tradeoff; the
full-precision large-v3-turbo.bin is ~1.6 GB. serve/stt.py uses whatever is present here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.stt import MODELS, download_model  # noqa: E402


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "large-v3-turbo-q5_0"
    if name not in MODELS:
        print(f"unknown model {name!r}: choose one of {', '.join(MODELS)}")
        return 2

    def progress(done, total):
        if total:
            print(f"\r{name}: {done / total * 100:.0f}% ({done >> 20} / {total >> 20} MB)", end="", flush=True)

    path = download_model(name, progress)
    print(f"\n{path} ({path.stat().st_size >> 20} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
