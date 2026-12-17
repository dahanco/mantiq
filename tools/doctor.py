"""doctor: check model configs before launching anything. One line per problem, with its fix.

Adopted from Basalt's `basalt doctor`, scoped to what Mantiq configs need:
the engine exe, the tokenizer dir, every path in the engine args (packs,
GGUFs, profiles), split-GGUF shard completeness, and the config's cwd /
lib_dirs. It never launches the engine and never touches the GPU, so it
cannot affect decode or prefill speed. A busy-port check is opt-in (--ports).

    python tools/doctor.py                                  # every models_cfg/*.json
    python tools/doctor.py models_cfg/<model>.json --ports
    python tools/doctor.py --json models_cfg/<model>.json   # machine-readable

A config with no "exe" (e.g. token-savings.json) is reported as skipped.
A config with no "tokenizer" (llama.cpp-style) gets a warning, not an error.
Exit codes: 0 = no errors, 1 = at least one error, 2 = a config could not be read.
"""
import argparse
import json
import re
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mntq

_PATH_EXTS = (".gguf", ".bin", ".json", ".safetensors", ".txt", ".ggml")
_SHARD_RE = re.compile(r"-(\d+)-of-(\d+)\.gguf$", re.IGNORECASE)


def is_pathlike(tok):
    """True if an engine-arg token looks like a filesystem path (not a value)."""
    if not isinstance(tok, str) or not tok or tok.startswith("-"):
        return False
    if "://" in tok:
        return False
    if re.match(r"^[A-Za-z]:[\\/]", tok) or tok.startswith("\\\\"):
        return True
    if "/" in tok or "\\" in tok:
        return True
    return tok.lower().endswith(_PATH_EXTS)


def _resolve(tok, cfg):
    p = Path(tok)
    if p.is_absolute():
        return p
    base = Path(cfg.get("cwd") or ROOT)
    return base / p


def _problem(name, level, check, message, fix):
    return {"config": name, "level": level, "check": check,
            "message": message, "fix": fix}


def check_config(name, cfg, base=None):
    """problems for one config dict. Pure: cfg is read, never modified."""
    if not isinstance(cfg, dict) or "exe" not in cfg:
        return [_problem(name, "skip", "shape",
                         "not an engine config (no 'exe')", "nothing to check")]
    problems = []

    exe = Path(cfg["exe"])
    if not exe.exists():
        problems.append(_problem(name, "error", "exe",
                                 "engine exe not found: %s" % exe,
                                 "build it (build-mntq.bat) or fix \"exe\" in the config"))

    tok = cfg.get("tokenizer")
    if tok is None:
        problems.append(_problem(name, "warn", "tokenizer",
                                 "no tokenizer entry (llama.cpp-style config?)",
                                 "add \"tokenizer\" if this config should drive mntq serve"))
    elif not Path(tok).exists():
        problems.append(_problem(name, "error", "tokenizer",
                                 "tokenizer dir not found: %s" % tok,
                                 "re-export the pack or fix \"tokenizer\" in the config"))

    args = cfg.get("args") or []
    missing_shards = {}
    for tok_str in args:
        if not is_pathlike(tok_str):
            continue
        p = _resolve(tok_str, cfg)
        m = _SHARD_RE.search(tok_str)
        if m:
            width, total = len(m.group(1)), int(m.group(2))
            stem = tok_str[:m.start()]
            for i in range(1, total + 1):
                cand = _resolve("%s-%s-of-%s.gguf" % (stem, str(i).zfill(width), m.group(2)), cfg)
                if not cand.exists():
                    missing_shards[tok_str] = cand
            continue
        if not p.exists():
            problems.append(_problem(name, "error", "args",
                                     "arg path not found: %s" % tok_str,
                                     "download the model file or fix the path in the config"))
    for shard in sorted(missing_shards.values()):
        problems.append(_problem(name, "error", "shards",
                                 "missing GGUF shard: %s" % shard.name,
                                 "download the full split (%s) beside shard 1" % shard.parent))

    cwd = cfg.get("cwd")
    if cwd and not Path(cwd).exists():
        problems.append(_problem(name, "error", "cwd",
                                 "cwd not found: %s" % cwd,
                                 "fix \"cwd\" in the config"))
    for lib in cfg.get("lib_dirs") or []:
        if not Path(lib).is_dir():
            problems.append(_problem(name, "error", "lib_dirs",
                                     "lib dir not found: %s" % lib,
                                     "fix \"lib_dirs\" in the config (CUDA/cuBLAS DLLs live there)"))
    return problems


def check_port(name, cfg):
    """Warn if the config's port is already taken (a server may be running)."""
    port = cfg.get("port")
    if not port:
        return []
    try:
        num = int(port)
    except (TypeError, ValueError):
        return [_problem(name, "error", "port", "port is not a number: %r" % (port,),
                         "make \"port\" an integer between 1 and 65535")]
    if not 1 <= num <= 65535:
        return [_problem(name, "error", "port", "port %s is out of range" % port,
                         "make \"port\" an integer between 1 and 65535")]
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", num))
    except OSError:
        return [_problem(name, "warn", "port",
                         "port %s already in use" % port,
                         "stop the running server or change \"port\" (a running Mantiq is the usual cause)")]
    finally:
        sock.close()
    return []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("configs", nargs="*", type=Path,
                    help="config files (default: models_cfg/*.json)")
    ap.add_argument("--json", action="store_true", help="one JSON object for scripts")
    ap.add_argument("--ports", action="store_true", help="also check each config's port is free")
    args = ap.parse_args(argv)

    paths = args.configs or sorted((ROOT / "models_cfg").glob("*.json"))
    all_problems = []
    read_errors = 0
    for path in paths:
        name = path.name
        try:
            cfg = mntq.read_json(path.resolve())
        except Exception as exc:  # noqa: BLE001 - report and continue with the rest
            read_errors += 1
            all_problems.append(_problem(name, "error", "read",
                                         "cannot read config: %s" % exc,
                                         "fix or remove this file"))
            continue
        all_problems.extend(check_config(name, cfg))
        if args.ports:
            all_problems.extend(check_port(name, cfg))

    errors = sum(1 for p in all_problems if p["level"] == "error")
    warnings = sum(1 for p in all_problems if p["level"] == "warn")
    if args.json:
        print(json.dumps({"configs": len(paths), "errors": errors,
                          "warnings": warnings, "problems": all_problems}, indent=2))
    else:
        for p in all_problems:
            if p["level"] == "skip":
                print("skip [%s] %s: %s" % (p["check"], p["config"], p["message"]))
            else:
                print("%s [%s] %s: %s -- fix: %s" %
                      (p["level"].upper(), p["check"], p["config"], p["message"], p["fix"]))
        print("doctor: %d config(s), %d error(s), %d warning(s)" %
              (len(paths), errors, warnings))
    if read_errors:
        return 2
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
