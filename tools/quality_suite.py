"""Quality suite (agreement form): does config B answer like config A, token for token?

Basalt's suite scores KLD/top-1 against a stored BF16 vLLM reference. Mantiq
has no BF16 checkpoint or logprob path locally, so this adapts the method to
what the GEN protocol supports: run a fixed prompt set at temperature=0
through a baseline config and a test config (same model, different quant /
backend), and score greedy token agreement per prompt. Agreement below 1.0
measures quant/backend drift on those prompts - it is not a quality score
against ground truth, and last-bit placement variance (see greedy_identity)
can flip near-ties, so read it as an upper bound on drift, not a defect count.

Speed-neutral, same rules as tools/greedy_identity.py: engines launch via
greedy_identity.build_command (verbatim server.engine_args/child_env, pinned
by tests), in a separate process; timings in the output are informational
only and never asserted.

    python tools/quality_suite.py --baseline-config A.json --config B.json --new 16
    python tools/quality_suite.py --check suite_a.json suite_b.json

Prompt ids come from the baseline config's tokenizer and are fed to both
engines as ids, so baseline and test must share a vocabulary family.
Exit: 0 = suites identical, 1 = any divergence, 2 = error.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mntq
import strata_tokenizer
from tools.greedy_identity import _gen_one, _quit, _spawn, _wait_ready

DEFAULT_PROMPTS = {
    "counting": "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,",
    "capital": "The capital of France is",
    "code": "def fibonacci(n):\n    # return the nth fibonacci number\n",
    "translate": "Translate 'good morning' to French:",
    "story": "Once upon a time, in a small village, there lived",
    "math": "17 + 25 =",
}


def run_suite(cfg, prompts, new_tokens, timeout=600):
    """prompts: {name: token-id list}. Returns [{prompt, output_tokens, ...}] in order."""
    log_path = Path(tempfile.gettempdir()) / ("mntq-quality-suite-%d.log" % os.getpid())
    proc, timer, log = _spawn(cfg, timeout, log_path)
    rows = []
    try:
        _wait_ready(proc, log_path)
        for turn, (name, ids) in enumerate(prompts.items()):
            row = _gen_one(proc, turn, ids, new_tokens)
            row["prompt"] = name
            rows.append(row)
    finally:
        _quit(proc, timer, log)
    return rows


def score(baseline, test):
    """Greedy agreement of test vs baseline rows. Raises ValueError on prompt mismatch."""
    base = {r["prompt"]: r["output_tokens"] for r in baseline}
    cand = {r["prompt"]: r["output_tokens"] for r in test}
    if set(base) != set(cand):
        raise ValueError("prompt sets differ: baseline-only=%s test-only=%s" %
                         (sorted(set(base) - set(cand)), sorted(set(cand) - set(base))))
    per_prompt = []
    agreed = compared = exact = 0
    for name, btoks in base.items():
        ctoks = cand[name]
        div = None
        for i, (a, b) in enumerate(zip(btoks, ctoks)):
            compared += 1
            if a == b:
                agreed += 1
            elif div is None:
                div = i
        if div is None and len(btoks) != len(ctoks):
            div = min(len(btoks), len(ctoks))
        identical = div is None and len(btoks) == len(ctoks)
        exact += 1 if identical else 0
        per_prompt.append({"prompt": name, "identical": identical,
                           "first_divergence": div,
                           "lengths": [len(btoks), len(ctoks)]})
    return {"prompts": len(base), "exact_prompts": exact,
            "token_agreement": (agreed / compared) if compared else 1.0,
            "per_prompt": per_prompt}


def load_suite(path):
    """Normalise a recorded suite to its rows.

    Accepts this tool's --output shape ({baseline: [rows], test: [rows]} -> the
    baseline rows; or {"rows": [...]}) and a bare list of row dicts. For
    --check between two live outputs, point at files written with --output-one.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "rows" in data:
        return data["rows"]
    if isinstance(data, dict) and "baseline" in data:
        return data["baseline"]
    if isinstance(data, list):
        return data
    raise ValueError("unrecognised suite file shape: %s" % path)


def _encode_prompts(cfg, texts):
    tokenizer = strata_tokenizer.Tokenizer.from_dir(Path(cfg["tokenizer"]))
    return {name: list(tokenizer.encode(text)) for name, text in texts.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-config", type=Path, help="reference config (its tokenizer encodes the prompts)")
    ap.add_argument("--config", type=Path, help="test config")
    ap.add_argument("--check", type=Path, nargs=2, metavar=("A.json", "B.json"),
                    help="offline: score two recorded suite files, no engine")
    ap.add_argument("--prompts-file", type=Path, help="JSON {name: text} prompt set (default: built-in)")
    ap.add_argument("--new", type=int, default=16, help="tokens per prompt")
    ap.add_argument("--timeout", type=int, default=600, help="per-session engine timeout, seconds")
    ap.add_argument("--output", type=Path, help="write {baseline, test, score} JSON here")
    ap.add_argument("--output-one", type=Path,
                    help="with a single --config (no baseline): write just that config's rows")
    args = ap.parse_args(argv)

    if args.check:
        try:
            result = score(load_suite(args.check[0]), load_suite(args.check[1]))
        except Exception as exc:  # noqa: BLE001
            print("error: %s" % exc, file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
        return 0 if result["token_agreement"] == 1.0 else 1

    if args.prompts_file:
        texts = json.loads(args.prompts_file.read_text(encoding="utf-8"))
    else:
        texts = DEFAULT_PROMPTS

    try:
        if args.baseline_config and args.config:
            base_cfg = mntq.read_json(args.baseline_config.resolve())
            test_cfg = mntq.read_json(args.config.resolve())
            prompts = _encode_prompts(base_cfg, texts)
            base_rows = run_suite(base_cfg, prompts, args.new, args.timeout)
            test_rows = run_suite(test_cfg, prompts, args.new, args.timeout)
            result = score(base_rows, test_rows)
            print(json.dumps(result, indent=2))
            if args.output:
                args.output.write_text(json.dumps(
                    {"baseline": base_rows, "test": test_rows, "score": result}, indent=2),
                    encoding="utf-8")
            return 0 if result["token_agreement"] == 1.0 else 1
        if args.config and args.output_one:
            cfg = mntq.read_json(args.config.resolve())
            rows = run_suite(cfg, _encode_prompts(cfg, texts), args.new, args.timeout)
            args.output_one.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
            print(json.dumps({"prompts": len(rows), "written": str(args.output_one)}, indent=2))
            return 0
    except Exception as exc:  # noqa: BLE001
        print("error: %s" % exc, file=sys.stderr)
        return 2
    ap.error("give --baseline-config and --config, or --config with --output-one, or --check")
    return 2


if __name__ == "__main__":
    sys.exit(main())
