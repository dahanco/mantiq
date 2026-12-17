"""Greedy-identity test: repeated temperature=0 generations must be bit-identical.

Adopted from Basalt's core correctness check (same prompt, same engine, fresh
decodes; any divergence means a token's output depends on something other than
its own context - cache state, batch composition, draft acceptance, ...).

Speed-neutral by construction:
  * This file is the only thing added. Nothing under src/ or serve/ changes,
    and the engine binary is never rebuilt or patched for this test.
  * The engine is launched with EXACTLY server.engine_args(cfg) and
    server.child_env(cfg) - the same flags and environment a normal serve
    launch uses. No flag is added, removed or altered, and no timing /
    profiling environment variable (STRATA_DECODE_TIMING, MNTQ_*_PROF, ...)
    is set. build_command() below must stay a verbatim passthrough; a unit
    test (tests/test_greedy_identity.py) pins that.
  * The test only reads tokens and the DONE line off the engine's stdout.
    prompt_ms / decode_ms are reported for information only - never asserted,
    so the test cannot perturb or gate on speed.
  * --fresh spawns a new engine process per repeat (cold expert placement,
    cold prompt cache); the default repeats inside one session. Both use the
    same verbatim launch.

Live run (needs a real model config, engine load takes a while):
    python tools/greedy_identity.py --config models_cfg/<model>.json
    python tools/greedy_identity.py --config models_cfg/<model>.json --fresh --repeats 3 --new 32

Offline check of two recorded runs (no engine, no GPU):
    python tools/greedy_identity.py --check run_a.json run_b.json

Exit codes: 0 = identical, 1 = divergence, 2 = error.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mntq
import serve.server as server
import strata_tokenizer

DEFAULT_PROMPT = "Reply with the word ready, then count from one to five."


def build_command(cfg):
    """(argv, env) for the engine: a verbatim normal-serve launch, nothing added."""
    return [cfg["exe"], "--serve"] + server.engine_args(cfg), server.child_env(cfg)


def compare_runs(runs):
    """runs: list of token-id lists. Returns the identity verdict dict."""
    if not runs:
        return {"identical": False, "runs": 0, "first_divergence": None, "agreement": 0.0}
    base = runs[0]
    divergence = None
    compared = 0
    agreed = 0
    for r, run in enumerate(runs[1:], start=1):
        for i, (a, b) in enumerate(zip(base, run)):
            compared += 1
            if a == b:
                agreed += 1
            elif divergence is None:
                divergence = {"run": r, "index": i, "expected": a, "got": b}
        if divergence is None and len(run) != len(base):
            divergence = {"run": r, "index": min(len(base), len(run)),
                          "expected": "len=%d" % len(base), "got": "len=%d" % len(run)}
    return {
        "identical": divergence is None and all(len(r) == len(base) for r in runs),
        "runs": len(runs),
        "lengths": [len(r) for r in runs],
        "first_divergence": divergence,
        "agreement": (agreed / compared) if compared else 1.0,
    }


def load_runs(path):
    """Normalise a results file to a list of token-id lists.

    Accepts this tool's own output ({"runs": [{"output_tokens": [...]}]}),
    a bare list of token lists, or a list of {"output_tokens": [...]} dicts.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = data["runs"] if isinstance(data, dict) else data
    out = []
    for r in runs:
        out.append(r["output_tokens"] if isinstance(r, dict) else list(r))
    return out


def _wait_ready(proc, log_path):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("engine stopped during load (log: %s)" % log_path)
        if line.startswith("READY"):
            return


def _gen_one(proc, turn, prompt_ids, new_tokens):
    proc.stdin.write("GEN %d temperature=0 %s\n" %
                     (new_tokens, ",".join(map(str, prompt_ids))))
    proc.stdin.flush()
    tokens = []
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("engine stopped during GEN (turn %d)" % turn)
        fields = line.split()
        if fields and fields[0] == "T":
            tokens.append(int(fields[1]))
        elif fields and fields[0] == "ERR":
            raise RuntimeError(line.strip())
        elif fields and fields[0] == "DONE":
            row = {"turn": turn, "output_tokens": tokens, "done": line.strip()}
            # Informational only - parsed if present, never asserted on.
            for key, idx in (("prompt_len", 2), ("prompt_ms", 3), ("decode_ms", 4), ("reused", 8)):
                try:
                    row[key] = float(fields[idx]) if key.endswith("_ms") else int(fields[idx])
                except (IndexError, ValueError):
                    pass
            return row


def _spawn(cfg, timeout, log_path):
    argv, env = build_command(cfg)
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(argv, cwd=cfg.get("cwd") or ROOT, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=log, text=True, bufsize=1)
    timer = threading.Timer(timeout, proc.kill)
    timer.start()
    return proc, timer, log


def _quit(proc, timer, log):
    timer.cancel()
    try:
        if proc.poll() is None:
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
            except OSError:
                pass
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            try:
                proc.stdout.close()
            except OSError:
                pass
    finally:
        log.close()


def run_engine(cfg, prompt_ids, new_tokens, repeats, timeout, fresh=False):
    """One result row per repeat of the same prompt.

    Default: all repeats in one engine session. fresh=True: a new engine
    process per repeat (cold placement and caches), same verbatim launch.
    Engine stderr goes to a temp log whose path is named in any error.
    """
    log_path = Path(tempfile.gettempdir()) / ("mntq-greedy-identity-%d.log" % os.getpid())
    rows = []
    if fresh:
        for turn in range(repeats):
            proc, timer, log = _spawn(cfg, timeout, log_path)
            try:
                _wait_ready(proc, log_path)
                rows.append(_gen_one(proc, turn, prompt_ids, new_tokens))
            finally:
                _quit(proc, timer, log)
        return rows
    proc, timer, log = _spawn(cfg, timeout, log_path)
    try:
        _wait_ready(proc, log_path)
        for turn in range(repeats):
            rows.append(_gen_one(proc, turn, prompt_ids, new_tokens))
    finally:
        _quit(proc, timer, log)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, help="model config JSON (live mode)")
    ap.add_argument("--check", type=Path, nargs=2, metavar=("A.json", "B.json"),
                    help="offline: compare two recorded results files, no engine")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt text (live mode)")
    ap.add_argument("--new", type=int, default=32, help="tokens per repeat")
    ap.add_argument("--repeats", type=int, default=3, help="identical decodes to compare")
    ap.add_argument("--fresh", action="store_true",
                    help="new engine process per repeat (cold placement/caches)")
    ap.add_argument("--timeout", type=int, default=900, help="per-session engine timeout, seconds")
    ap.add_argument("--output", type=Path, help="write results JSON here (live mode)")
    args = ap.parse_args(argv)

    if args.check:
        verdict = compare_runs(load_runs(args.check[0]) + load_runs(args.check[1]))
        print(json.dumps(verdict, indent=2))
        return 0 if verdict["identical"] else 1

    if not args.config:
        ap.error("--config is required for a live run (or use --check for offline)")
    if min(args.new, args.repeats, args.timeout) < 1:
        ap.error("--new, --repeats and --timeout must be positive")

    try:
        cfg = mntq.read_json(args.config.resolve())
        tokenizer = strata_tokenizer.Tokenizer.from_dir(Path(cfg["tokenizer"]))
        prompt_ids = list(tokenizer.encode(args.prompt))
        rows = run_engine(cfg, prompt_ids, args.new, args.repeats, args.timeout,
                          fresh=args.fresh)
    except Exception as exc:  # noqa: BLE001 - one clean line, exit 2
        print("error: %s" % exc, file=sys.stderr)
        return 2

    verdict = compare_runs([r["output_tokens"] for r in rows])
    print(json.dumps({"verdict": verdict, "fresh": args.fresh, "runs": rows}, indent=2))
    if args.output:
        args.output.write_text(json.dumps({"config": str(args.config), "fresh": args.fresh,
                                           "runs": rows}, indent=2), encoding="utf-8")
    return 0 if verdict["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
