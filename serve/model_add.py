"""Adding a model of the user's own from the Models page (/api/models/add-local).  The file is chosen in the server's
own native dialog (tkinter: the desktop session this server runs in), then the setup's own flow (mntq.py
--add-local-model <path>: the pack, the MTP drafter, the config and the start script) runs as a child process whose
output is read.  One add at a time."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# the MTP drafter's progress line (tools/mtp_from_gguf.py prints every 128 experts: "experts 128/256 (28 s)")
_EXPERTS = re.compile(r"experts (\d+)/(\d+)")

# The add's stages, for the dashboard's bar (the same bar as a model load's): their order through the setup's
# own flow (mntq.py's steps, then the pack, then the MTP drafter - the one step with a known total, whose
# experts count interpolates its band).  A stage's band is its percent range; done/total are set only where a
# line itself reports counts.
ADD_STAGE_PCT = {"starting": (2, 2), "setup": (5, 15), "compile": (18, 45), "pack": (50, 72),
                 "mtp": (75, 95), "finishing": (96, 99), "done": (100, 100)}


def _add_stage(text: str, stage: str):
    """(stage, label, done, total, unit) one setup output line moves the add to, or None to stay: the lines
    mntq.py and its tools print (the step headings, "Building the pack of ...", the MTP drafter's experts)."""
    m = _EXPERTS.search(text)
    if m:
        return ("mtp", "Building the MTP drafter", int(m.group(1)), int(m.group(2)), "experts")
    if "MTP drafter from" in text:
        return ("mtp", "Building the MTP drafter", None, None, None)
    if "=== Step 1:" in text:
        return ("setup", "Setting up Mantiq: checking this PC", None, None, None)
    if "=== Step 3:" in text:
        return ("setup", "Setting up Mantiq: Python packages and llama.cpp's source", None, None, None)
    if "=== Step 4:" in text:
        return ("compile", "Setting up Mantiq: compiling the engine", None, None, None)
    m = re.search(r"\[(\d+)/(\d+)\]", text)          # (a ninja build's own count, while compiling)
    if m and stage == "compile":
        return ("compile", "Setting up Mantiq: compiling the engine", int(m.group(1)), int(m.group(2)), "files")
    if ("=== Step 6:" in text or "Building the pack of" in text
            or "Writing the index of every tensor" in text or "unquantized tensors and the tokenizer" in text):
        return ("pack", "Building the pack", None, None, None)
    if "[ok] pack" in text or "[ok] config" in text:
        return ("finishing", "Finishing", None, None, None)
    return None


# The dialog run as the main thread of a child process: on macOS Tk must be built on the process's main thread, and
# building it in one of the server's threads hangs the whole server (the page's Add Local Model never gets an answer).
_TK_PICK = r'''
import json
import sys
try:
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:  # noqa: BLE001 - not every window manager knows it
        pass
    try:
        types = [tuple(t) for t in json.loads(sys.argv[2])] if len(sys.argv) > 2 else [("GGUF model", "*.gguf"), ("All files", "*.*")]
    except Exception:  # noqa: BLE001 - the caller's types did not parse: the GGUF default
        types = [("GGUF model", "*.gguf"), ("All files", "*.*")]
    sys.stdout.write(filedialog.askopenfilename(
        title=sys.argv[1] if len(sys.argv) > 1 else "Choose a model file (GGUF)",
        filetypes=types) or "")
    root.update()
    root.destroy()
except BaseException as e:  # noqa: BLE001 - no tkinter, or no desktop: the page is told
    sys.stderr.write(str(e))
    sys.exit(1)
'''


def pick_gguf(timeout: float = 900.0, title: str = "Choose a model file (GGUF)", filetypes=None) -> str | None:
    """The server's own file dialog to choose one file (a .gguf by default; `filetypes` - (label, pattern) pairs
    for the dialog's type dropdown - says otherwise, e.g. the DFlash2 picker's (.pack or .gguf)); the full path
    is returned, or None when it is cancelled. Tk is created, used and closed in one thread (the one that makes
    it is the one that closes it); on macOS that thread has to be the process's main one, so there the dialog
    runs in a child process of its own; a machine with no desktop to show it on raises ValueError, which the
    page reports."""
    types = filetypes or [("GGUF model", "*.gguf"), ("All files", "*.*")]
    if sys.platform == "darwin":
        try:
            r = subprocess.run([sys.executable, "-c", _TK_PICK, title, json.dumps(types)],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ValueError("the file dialog was left open too long")
        if r.returncode != 0:
            raise ValueError(f"the file dialog could not be shown: {r.stderr.strip() or 'it could not be started'}")
        return r.stdout.strip() or None
    out: dict = {}

    def pick():
        try:
            import tkinter
            from tkinter import filedialog
            root = tkinter.Tk()
            root.withdraw()
            try:
                root.attributes("-topmost", True)
            except Exception:  # noqa: BLE001 - not every window manager knows it
                pass
            out["path"] = filedialog.askopenfilename(
                title=title,
                filetypes=types) or None
            root.update()
            root.destroy()
        except Exception as e:  # noqa: BLE001 - no tkinter, or no desktop: the page is told
            out["error"] = str(e)

    t = threading.Thread(target=pick, daemon=True)
    t.start()
    t.join(timeout)
    if "error" in out:
        raise ValueError(f"the file dialog could not be shown: {out['error']}")
    return out.get("path")


def backend() -> str:
    """The engine backend this install runs: MANTIQ_BACKEND, which mntq.py puts in its server's environment (the CPU,
    Metal and Vulkan engines have their own, not build/mntq), else CUDA - the setup's own default when nothing is set
    up yet."""
    b = (os.environ.get("MANTIQ_BACKEND") or "").strip().lower()
    return b if b in ("cuda", "hip", "metal", "cpu", "vulkan") else "cuda"


def add_command(path: Path) -> list:
    """The setup run that adds the model file: its pack, its MTP drafter and its config (mntq.py --add-local-model)."""
    cmd = [sys.executable, str(ROOT / "mntq.py"), "--add-local-model", str(path), "--yes", "--no-start"]
    if backend() != "cuda":                            # (its engine is not build/mntq: add it to this install's own)
        cmd += ["--backend", backend()]
    return cmd


def setup_needed() -> bool:
    """Whether this PC has not been set up yet: llama.cpp's source (the pack builder's gguf-py, tools/_paths.py) and
    the engine mntq.py compiles (build/mntq, build-hip/mntq, build-metal/mntq-metal, build-cpu/mntq-cpu,
    build-vulkan/mntq-vulkan).  A fresh download has neither, and this page's "Add Local Model" is how its first model
    gets in: mntq.py's add_model_setup runs the setup's own steps 1, 3 and 4 inside that add, so the page shows them in
    a window of their own - the card below is about the model's pack."""
    if not (ROOT / "third_party" / "llama.cpp" / "gguf-py" / "gguf").is_dir():
        return True
    b = backend()
    if b == "cpu":
        return not any((ROOT / "build-cpu" / n).exists() for n in ("mntq-cpu.exe", "mntq-cpu"))
    if b == "vulkan":
        return not any((ROOT / "build-vulkan" / n).exists() for n in ("mntq-vulkan.exe", "mntq-vulkan"))
    if b == "metal":
        return not (ROOT / "build-metal" / ("mntq-metal.exe" if os.name == "nt" else "mntq-metal")).exists()
    names = ("mntq.exe", "mntq") if os.name == "nt" else ("mntq",)
    if any((ROOT / d / n).exists() for d in ("build", "build-hip") for n in names):
        return False
    return not (ROOT / "build-metal" / ("mntq-metal.exe" if os.name == "nt" else "mntq-metal")).exists()


class Add:
    """One model being added: its child process, its state and the last lines of the setup's output."""

    def __init__(self, path: Path, command: list, cwd: Path = ROOT):
        self.path = str(path)
        self.name = path.name
        self.started = time.time()
        self.setup = setup_needed()                    # this PC is not set up: the add runs the setup's own steps
        self.state = "starting"                        # starting, working, success, error, cancelled
        self.error = None
        self.stage = "starting"                        # (the bar's stage, _add_stage's: setup, pack, mtp, ...)
        self.label = "Setting up Mantiq first…" if self.setup else "Starting…"
        self.ended = None
        self.done = self.total = None                  # the current stage's counts (the MTP experts; None: none reported)
        self.unit = None
        self.log: list = []
        self._lock = threading.Lock()
        self.proc = subprocess.Popen(command, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        threading.Thread(target=self._read, daemon=True).start()

    def _line(self, text: str):
        text = text.strip()
        if not text:
            return
        with self._lock:
            self.log = (self.log + [text])[-60:]
            if self.state == "starting":
                self.state = "working"
            # the stage this line belongs to (the setup's steps, the pack, the MTP drafter's experts -
            # "experts 128/256 (28 s)", the one step with a known total: the same count the setup screen's
            # bar would read, so the page's bar can show a real share instead of a pulse)
            st = _add_stage(text, self.stage)
            if st:
                stage, label, done, total, unit = st
                if stage != self.stage:
                    self.done = self.total = self.unit = None
                self.stage, self.label = stage, label
                if done is not None:
                    self.done, self.total, self.unit = done, total, unit

    def _read(self):
        buf = b""
        while True:
            b = self.proc.stdout.read(1)               # (a progress line rewrites itself with \r)
            if not b:
                break
            if b in (b"\r", b"\n"):
                self._line(buf.decode("utf-8", "replace"))
                buf = b""
            else:
                buf += b
        self._line(buf.decode("utf-8", "replace"))
        rc = self.proc.wait()
        with self._lock:
            if self.state == "cancelled":
                return
            self.ended = time.time()
            if rc == 0:
                self.state = "success"
                self.stage, self.label = "done", "Done"
            else:
                self.state = "error"
                self.error = next((ln for ln in reversed(self.log) if ln.strip()), f"the setup stopped (code {rc})")

    def cancel(self):
        with self._lock:
            if self.state in ("success", "error", "cancelled"):
                return
            self.state = "cancelled"
            self.ended = time.time()
        self.proc.terminate()

    def snapshot(self) -> dict:
        with self._lock:
            lo, hi = ADD_STAGE_PCT.get(self.stage, (2, 90))
            pct = round(lo + (hi - lo) * self.done / self.total) if self.done and self.total else lo
            return {"file": self.name, "path": self.path, "state": self.state, "setup": self.setup, "error": self.error,
                    "started": self.started, "message": self.log[-1] if self.log else "",
                    "stage": self.stage, "label": self.label, "unit": self.unit, "pct": pct,
                    "elapsed_s": round(max(0.0, (self.ended or time.time()) - self.started), 1),
                    "done": self.done, "total": self.total, "log": list(self.log[-12:])}

    def active(self) -> bool:
        return self.state in ("starting", "working")


class Adder:
    """The server's one model-add slot."""

    def __init__(self, root: Path, command=None):
        self.root = Path(root)
        self.command = command                         # tests: a function (path) -> argv
        self.current: Add | None = None
        self._lock = threading.Lock()

    def start(self, path) -> Add:
        p = Path(str(path or "")).expanduser()
        if not p.is_file():
            raise ValueError(f"{p} is not a file")
        if p.suffix.lower() != ".gguf":
            raise ValueError(f"{p.name} is not a .gguf file")
        with self._lock:
            if self.current is not None and self.current.active():
                raise ValueError(f"{self.current.name} is being added; wait for it")
            self.current = Add(p, (self.command or add_command)(p))
            return self.current

    def snapshot(self) -> dict | None:
        return self.current.snapshot() if self.current is not None else None

    def busy(self) -> bool:
        return self.current is not None and self.current.active()

    def cancel(self) -> bool:
        if self.busy():
            self.current.cancel()
            return True
        return False
