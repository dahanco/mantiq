"""Local speech-to-text (whisper.cpp, CPU-only) behind POST /v1/audio/transcriptions and the dashboard's
mic button.

Zero VRAM by construction: whisper-cli is built without GPU backends (tools/build-whisper.ps1) and run as
a short-lived subprocess with a capped thread count and lowered priority, so it exits after each
transcription - nothing lingers in RAM either, and the engine's expert kernels are never competing with
a resident STT model. Audio arrives as WAV (the dashboard records straight to 16 kHz mono PCM); anything
else WAV-shaped is converted here with the stdlib wave module - no ffmpeg dependency.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name -> (file, approximate bytes): the two the Models page offers (ggml-large-v3-turbo-q5_0 is the
# recommended default: ~4x smaller than full precision at nearly the same quality)
MODELS = {
    "large-v3-turbo-q5_0": ("ggml-large-v3-turbo-q5_0.bin", 574_000_000),
    "large-v3-turbo": ("ggml-large-v3-turbo.bin", 1_624_000_000),
}
DEFAULT_MODEL = "large-v3-turbo-q5_0"
_HF = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/"

_active = 0
_active_lock = threading.Lock()


def _active_delta(n: int) -> None:
    global _active
    with _active_lock:
        _active = max(0, _active + n)


def cli_path() -> Path | None:
    """The whisper-cli binary: $MNTQ_WHISPER_CLI, tools/whisper/ (where the build script puts it), or PATH."""
    env = os.environ.get("MNTQ_WHISPER_CLI")
    if env:
        p = Path(env).expanduser()
        return p if p.is_file() else None
    names = ("whisper-cli.exe", "whisper-cli") if os.name == "nt" else ("whisper-cli",)
    for name in names:
        p = ROOT / "tools" / "whisper" / name
        if p.is_file():
            return p
    found = shutil.which("whisper-cli")
    return Path(found) if found else None


def model_dir() -> Path:
    env = os.environ.get("MNTQ_WHISPER_DIR")
    return Path(env).expanduser() if env else ROOT / "models_cfg" / "whisper"


def _model_name(model: str | None) -> str:
    """The offered model a request names (OpenAI's whisper-1 and friends map onto the default)."""
    m = str(model or "").strip().lower()
    if m in MODELS:
        return m
    if "large-v3-turbo" in m:
        return "large-v3-turbo-q5_0" if "q5" in m else "large-v3-turbo"
    return DEFAULT_MODEL


def model_path(model: str | None = None) -> tuple[Path, str]:
    name = _model_name(model)
    env = os.environ.get("MNTQ_WHISPER_MODEL")
    explicit = str(model or "").strip().lower() in MODELS or "large-v3-turbo" in str(model or "").lower()
    if env and not explicit:                     # (an env-chosen model unless a specific one was named)
        return Path(env).expanduser(), name
    p = model_dir() / MODELS[name][0]
    if p.is_file():
        return p, name
    for other, (fname, _size) in MODELS.items():   # (whichever offered model is actually downloaded:
        q = model_dir() / fname                    #  the mic prompt fetches q5_0, older pages asked full)
        if q.is_file():
            return q, other
    return p, name


def threads() -> int:
    """Whisper's thread cap: at most 4, at most half this PC's cores (the expert kernels keep theirs)."""
    try:
        n = int(os.environ.get("MNTQ_WHISPER_THREADS") or 0)
    except ValueError:
        n = 0
    return n if n > 0 else max(1, min(4, (os.cpu_count() or 4) // 2))


def status() -> dict:
    cli = cli_path()
    rows = []
    for name, (fname, size) in MODELS.items():
        p = model_dir() / fname
        rows.append({"name": name, "file": fname, "size": size, "present": p.is_file(),
                     "path": str(p)})
    default_path, default_name = model_path()
    with _active_lock:
        active = _active
    return {"ready": bool(cli and default_path.is_file()), "cli": str(cli) if cli else None,
            "model": default_name, "models": rows, "active": active}


# ------------------------------------------------------------------ multipart + WAV

def parse_multipart(body: bytes, content_type: str) -> tuple[dict, dict]:
    """(fields, files) from a multipart/form-data body: files[name] = (filename, bytes, content_type)."""
    boundary = None
    for part in (content_type or "").split(";"):
        part = part.strip()
        if part.startswith("boundary="):
            boundary = part[len("boundary="):].strip().strip('"')
    if not boundary:
        raise ValueError("expected multipart/form-data with a boundary")
    delim = b"--" + boundary.encode("utf-8", "replace")
    fields, files = {}, {}
    for chunk in body.split(delim)[1:]:
        if chunk in (b"--", b"--\r\n", b""):
            break
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        elif chunk.startswith(b"\n"):
            chunk = chunk[1:]
        head, sep, data = chunk.partition(b"\r\n\r\n")
        if not sep:
            head, sep, data = chunk.partition(b"\n\n")
        if not sep:
            continue
        if data.endswith(b"\r\n"):
            data = data[:-2]
        headers = {}
        for line in head.decode("utf-8", "replace").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        disp = headers.get("content-disposition", "")
        params = {}
        for piece in disp.split(";")[1:]:
            if "=" in piece:
                k, v = piece.split("=", 1)
                params[k.strip().lower()] = v.strip().strip('"')
        name = params.get("name")
        if not name:
            continue
        if "filename" in params:
            files[name] = (params.get("filename") or "audio.wav", data,
                           headers.get("content-type") or "application/octet-stream")
        else:
            fields[name] = data.decode("utf-8", "replace").strip()
    return fields, files


def wav_to_16k_mono(data: bytes) -> tuple[bytes, float]:
    """Any PCM WAV -> 16 kHz, mono, 16-bit WAV bytes (stdlib wave only), with its duration in seconds."""
    try:
        src = wave.open(io.BytesIO(data), "rb")
    except (wave.Error, EOFError, OSError) as e:
        raise ValueError(f"expected a WAV audio file ({e}); record with the dashboard's mic button") from None
    with src:
        ch, sw, rate, n = src.getnchannels(), src.getsampwidth(), src.getframerate(), src.getnframes()
        if rate <= 0 or n <= 0:
            raise ValueError("the audio file is empty")
        raw = src.readframes(n)
    if sw == 1:
        samples = array("h", ((b - 128) << 8 for b in raw))
    elif sw == 2:
        samples = array("h")
        samples.frombytes(raw[:len(raw) - len(raw) % 2])
        if sys.byteorder == "big":
            samples.byteswap()
    elif sw == 3:
        samples = array("h", (int.from_bytes(raw[i:i + 3], "little", signed=True) >> 8
                              for i in range(0, len(raw) - 2, 3)))
    elif sw == 4:
        words = array("i")
        words.frombytes(raw[:len(raw) - len(raw) % 4])
        if sys.byteorder == "big":
            words.byteswap()
        samples = array("h", (v >> 16 for v in words))
    else:
        raise ValueError(f"unsupported WAV sample width ({sw} bytes)")
    if ch > 1:                                       # downmix by averaging each frame's channels
        mono = array("h", bytes(2 * (len(samples) // ch)))
        for i in range(len(mono)):
            mono[i] = sum(samples[i * ch:(i + 1) * ch]) // ch
        samples = mono
    if rate != 16000:                                # linear resample to 16 kHz
        out_len = max(1, round(len(samples) * 16000 / rate))
        resampled = array("h", bytes(2 * out_len))
        for i in range(out_len):
            pos = i * rate / 16000
            lo = int(pos)
            frac = pos - lo
            a = samples[min(lo, len(samples) - 1)]
            b = samples[min(lo + 1, len(samples) - 1)]
            resampled[i] = int(a + (b - a) * frac)
        samples = resampled
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(samples.tobytes())
    return buf.getvalue(), len(samples) / 16000.0


# ------------------------------------------------------------------ transcription

def transcribe(data: bytes, model: str | None = None, language: str | None = None) -> dict:
    """{text, language, duration, model} for one WAV upload: a fresh whisper-cli subprocess per call,
    thread-capped and deprioritized, removed with its temp files when it exits (nothing lingers)."""
    cli = cli_path()
    if cli is None:
        raise FileNotFoundError("whisper-cli is not built yet: run tools/build-whisper.ps1 "
                                "(or set MNTQ_WHISPER_CLI)")
    mpath, mname = model_path(model)
    if not mpath.is_file():
        raise FileNotFoundError(f"the speech model is not downloaded ({mpath.name}): "
                                "click the mic button and choose Whisper Large-v3-Turbo to download it")
    wav_bytes, duration = wav_to_16k_mono(data)
    try:
        timeout = float(os.environ.get("MNTQ_WHISPER_TIMEOUT") or 600)
    except ValueError:
        timeout = 600.0
    with tempfile.TemporaryDirectory(prefix="mntq-stt-") as td:
        wav_path = os.path.join(td, "in.wav")
        prefix = os.path.join(td, "out")
        with open(wav_path, "wb") as f:
            f.write(wav_bytes)
        exe = [sys.executable, str(cli)] if cli.suffix.lower() == ".py" else [str(cli)]
        argv = [*exe, "-m", str(mpath), "-f", wav_path, "-t", str(threads()),
                "-oj", "-of", prefix, "-ng"]
        if language and language.strip().lower() not in ("", "auto"):
            argv += ["-l", language.strip()]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        _active_delta(1)
        try:
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", creationflags=flags)
            try:
                import psutil
                psutil.Process(proc.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS
                                              if os.name == "nt" else 10)
            except Exception:  # noqa: BLE001 - best effort: the thread cap already bounds contention
                pass
            try:
                out, _ = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise TimeoutError(f"transcription took longer than {timeout:.0f} s and was stopped") from None
        finally:
            _active_delta(-1)
        if proc.returncode != 0:
            tail = " ".join((out or "").strip().splitlines()[-3:])
            raise RuntimeError(f"whisper-cli failed ({tail or 'exit code ' + str(proc.returncode)})")
        with open(prefix + ".json", encoding="utf-8") as f:
            parsed = json.load(f)
    text = "".join(seg.get("text", "") for seg in parsed.get("transcription", [])).strip()
    detected = (parsed.get("result") or {}).get("language") or (language or "en")
    return {"text": text, "language": detected, "duration": round(duration, 2), "model": mname}


# ------------------------------------------------------------------ model download

def download_model(name: str, on_progress=None) -> Path:
    """Download one offered model into model_dir() (streamed, .part then rename); on_progress(done, total)."""
    name = _model_name(name)
    fname, _size = MODELS[name]
    dest = model_dir() / fname
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(_HF + fname, headers={"User-Agent": "Mantiq"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if on_progress:
                on_progress(done, total or _size)
    tmp.replace(dest)
    return dest


class WhisperDownload:
    """The one model download at a time (the Models page's Speech card follows it like an add)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.state = "idle"                        # idle, working, success, error
        self.name = None
        self.done = 0
        self.total = 0
        self.error = None
        self.started = None

    def busy(self) -> bool:
        return self.state == "working"

    def start(self, name: str | None) -> dict:
        name = _model_name(name)
        with self._lock:
            if self.state == "working":
                raise ValueError(f"{self.name} is still downloading")
            self.state, self.name = "working", name
            self.done, self.total, self.error = 0, MODELS[name][1], None
            self.started = time.time()
        threading.Thread(target=self._run, args=(name,), daemon=True).start()
        return self.snapshot()

    def _run(self, name: str):
        def progress(done, total):
            with self._lock:
                self.done, self.total = done, total or self.total
        try:
            download_model(name, progress)
            with self._lock:
                self.state, self.done = "success", self.total
        except Exception as e:  # noqa: BLE001 - the page shows the reason
            with self._lock:
                self.state, self.error = "error", str(e)

    def snapshot(self) -> dict:
        with self._lock:
            return {"state": self.state, "model": self.name, "done": self.done, "total": self.total,
                    "error": self.error, "started": self.started}
