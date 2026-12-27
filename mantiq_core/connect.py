"""`mntq.py --connect <harness>`: write Mantiq's provider into OpenCode's, Pi's or Hermes' own config
file, and `--connect-check`: prove the saved config reaches this server and that a tool call comes back
shaped the way the harness sends it.  Adapted from Strata's `strata connect`
(terminal/strata_cli/launch/harness.py and check.py): same merge/backup discipline and probe shape,
scoped to the harnesses Mantiq presets (examples/harnesses/) and to Mantiq's own config conventions.

Hermes (`config.yaml` in the Hermes home) is YAML, the odd one out: it is read/written through PyYAML when
that is importable (the dashboard's bundled Python has it); without it, `--connect hermes` says so instead
of guessing at the file.  The home is resolved the way Hermes itself does (hermes_constants:
`$HERMES_HOME`, else the `hermes` folder under LOCALAPPDATA on Windows, else `~/.hermes`) - writing
`~/.hermes` on
Windows lands in a file the CLI never reads ("Unknown provider").  Everything else here is stdlib only.

Layering: depends on constants (ME, say/ok/warn) and utils (atomic_write_json, extract_flag_int) only.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .constants import ME, ok, say, warn
from .utils import atomic_write_json, extract_flag_int

__all__ = [
    "CheckResult",
    "ConnectTarget",
    "ConnectWriteResult",
    "SUPPORTED_HARNESSES",
    "audit_config",
    "config_path_for",
    "live_target",
    "merge_provider_config",
    "probe_server",
    "probe_tool_call",
    "provider_config",
    "resolve_target",
    "run_connect",
    "server_context",
    "write_connect_config",
]

SUPPORTED_HARNESSES = ("opencode", "pi", "hermes")
HARNESS_TITLES = {"opencode": "OpenCode", "pi": "Pi", "hermes": "Hermes"}
PLACEHOLDER_KEY = "mantiq-local"      # the key written when the server config names none (not a secret)
OUTPUT_CAP = 4096                     # the output cap the tested harness configs used
DEFAULT_CONTEXT = 32768
TOOL_NAME = "ping_workspace"
TOOL_PROMPT = 'Call the ping_workspace tool with the message "hello".'


@dataclass(frozen=True)
class ConnectTarget:
    """The running (or to-be-written) Mantiq server, as a harness config needs to know it."""

    base_url: str                     # http://127.0.0.1:7711/v1
    model: str
    context: int = DEFAULT_CONTEXT
    api_key: str = PLACEHOLDER_KEY

    @property
    def input_limit(self) -> int:
        """OpenCode's limit.input: compaction fires near the full window (a fixed 4,096 output reserve),
        independent of output_cap - with a full-context output cap the old `context - output_cap` would
        shrink this to almost nothing and compact far too early."""
        return max(4096, self.context - 4096)

    @property
    def output_cap(self) -> int:
        """The longest reply a config lets the app ask for: the full remaining context (less a 2,048
        reserve), so a large write/edit is not cut at an artificial eighth-of-the-window cap.  The
        server fits prompt + max_tokens into the context at runtime (its overflow clamp), so a generous
        cap here never 400s - the reply simply gets the room the prompt leaves."""
        return max(OUTPUT_CAP, self.context - 2048)


@dataclass(frozen=True)
class ConnectWriteResult:
    path: Path
    backup: Path | None
    action: str                       # created | merged | replaced | would_create | would_merge | would_replace | unchanged


@dataclass(frozen=True)
class CheckResult:
    name: str                         # "config" | "server" | "tool call"
    ok: bool
    detail: str


def _server_root(url: str) -> str:
    """The server root without a trailing /v1 (people paste the OpenAI-style base; configs store root+/v1)."""
    root = url.strip().rstrip("/")
    return root[:-3].rstrip("/") if root.lower().endswith("/v1") else root


def resolve_target(url: str | None = None, config_dicts: Sequence[dict] = ()) -> ConnectTarget:
    """The target from `--url`, else the most recent installed config (host/port/model/context/key), else
    the loopback default.  A 0.0.0.0 listen host connects via 127.0.0.1 from this machine."""
    cfg = next((c for c in config_dicts if isinstance(c, dict) and c), {})
    if url:
        root = _server_root(url)
    else:
        host = str(cfg.get("host") or "127.0.0.1")
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        port = cfg.get("port") or 7711
        root = f"http://{host}:{port}"
    model = str(cfg.get("model_name") or "qwen35moe")
    context = extract_flag_int(list(cfg.get("args") or []), "--max-context") or int(cfg.get("context") or 0) or DEFAULT_CONTEXT
    return ConnectTarget(base_url=root + "/v1", model=model, context=int(context),
                         api_key=str(cfg.get("api_key") or PLACEHOLDER_KEY))


def config_path_for(harness: str, *, home: Path | None = None, xdg_config_home: str | None = None,
                    hermes_home: str | Path | None = None) -> Path:
    """Where the harness keeps its user config: OpenCode under $XDG_CONFIG_HOME/opencode/ (or
    ~/.config/opencode/ on every platform, Windows included), Pi under ~/.pi/agent/, Hermes in its
    home ($HERMES_HOME, else %LOCALAPPDATA%\\hermes on Windows, else ~/.hermes - hermes_constants'
    _platform_default_hermes_home; ~/.hermes on Windows is a file the CLI never reads)."""
    home = Path(home) if home is not None else Path.home()
    if harness == "opencode":
        base = Path(xdg_config_home) if xdg_config_home else home / ".config"
        return base / "opencode" / "opencode.json"
    if harness == "pi":
        return home / ".pi" / "agent" / "models.json"
    if harness == "hermes":
        if hermes_home:
            return Path(hermes_home) / "config.yaml"
        env_home = os.environ.get("HERMES_HOME", "").strip()
        if env_home:
            return Path(os.path.expandvars(os.path.expanduser(env_home))) / "config.yaml"
        suffix = os.environ.get("HERMES_DATA_DIR_SUFFIX", "")
        if sys.platform == "win32":
            local = os.environ.get("LOCALAPPDATA", "").strip()
            base = Path(local) if local else home / "AppData" / "Local"
            return base / ("hermes" + suffix) / "config.yaml"
        return home / (".hermes" + suffix) / "config.yaml"
    raise ValueError(f"unknown harness {harness!r}: expected one of {', '.join(SUPPORTED_HARNESSES)}")


def _display_name(model: str) -> str:
    return f"{model} (Mantiq)"


def provider_config(harness: str, target: ConnectTarget) -> dict:
    """The config fragment to merge: only the `mantiq` provider entry (plus OpenCode's $schema marker)."""
    if harness == "opencode":
        return {
            "$schema": "https://opencode.ai/config.json",
            "provider": {"mantiq": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Mantiq (local)",
                "options": {"baseURL": target.base_url, "apiKey": target.api_key},
                "models": {target.model: {
                    "name": _display_name(target.model),
                    "limit": {"context": target.context, "input": target.input_limit,
                              "output": target.output_cap}}},
            }},
        }
    if harness == "pi":
        return {"providers": {"mantiq": {
            "api": "openai-completions",
            "baseUrl": target.base_url,
            "apiKey": target.api_key,
            "compat": {"supportsDeveloperRole": False, "supportsReasoningEffort": False},
            "models": [{
                "id": target.model,
                "name": _display_name(target.model),
                "reasoning": True,
                "input": ["text"],
                "contextWindow": target.context,
                "maxTokens": target.output_cap,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            }],
        }}}
    if harness == "hermes":
        # Hermes' providers.<key> shape (hermes_cli/config_providers.py): `api` is the base URL,
        # `api_key`/`default_model` are first-class keys, `models` is a list of ids (or objects).
        # The per-model object carries context_length: Hermes honors
        # custom_providers[].models.<id>.context_length over endpoint discovery/fallback
        # (hermes_cli/model_switch.py), so a bare [id] would show Hermes' guessed window -
        # the placeholder's 32768 while loading, or its fallback - not this server's context.
        return {"providers": {"mantiq": {
            "api": target.base_url,
            "api_key": target.api_key,
            "name": "Mantiq (local)",
            "default_model": target.model,
            # (Hermes sends a session-affinity header only when the entry declares one - this is the
            # name Mantiq's session ledger recognizes (serve/sessioncache.py), so a tool-paused
            # conversation's checkpoints stay pinned and its turns predict/mount as one session)
            "session_affinity_header": "x-opencode-session",
            "models": [{"id": target.model, "context_length": target.context}],
        }}}
    raise ValueError(f"unknown harness {harness!r}: expected one of {', '.join(SUPPORTED_HARNESSES)}")


def _merge(old, new):
    if isinstance(old, dict) and isinstance(new, dict):
        out = dict(old)
        for k, v in new.items():
            out[k] = _merge(old[k], v) if k in old else v
        return out
    return new


def _yaml_module():
    """PyYAML, imported lazily: only Hermes' config.yaml needs it, and the JSON harnesses must not
    depend on it.  The dashboard's bundled Python carries PyYAML; a bare `python mntq.py` may not."""
    try:
        import yaml
    except ImportError as e:
        raise RuntimeError(
            "Hermes keeps its config in YAML (~/.hermes/config.yaml), which Mantiq reads/writes "
            "through PyYAML - this Python has none: install it (`pip install pyyaml`) or run the "
            "bundled dashboard Python, then run the connect again") from e
    return yaml


def _load_harness_config(path: Path, harness: str):
    """The saved config as a dict, or None when the file is not a JSON/YAML object (the caller then
    replaces it, backed up).  An empty Hermes file reads as {} (nothing to preserve, nothing lost)."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if harness == "hermes":
        data = _yaml_module().safe_load(text) or {}
        return data if isinstance(data, dict) else None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _dump_harness_config(data: dict, harness: str) -> str:
    if harness == "hermes":
        return _yaml_module().safe_dump(data, sort_keys=False, default_flow_style=False)
    return json.dumps(data, indent=2) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def merge_provider_config(old: dict, harness: str, fragment: dict) -> dict:
    """Deep-merge the mantiq fragment into the user's config (new wins on the mantiq keys, everything
    else preserved).  OpenCode also gets a default model when none is set; Hermes gets the mantiq
    defaults filled into its `model:` section only where that section leaves them unset (an existing
    Ollama default keeps winning - `--provider mantiq` still selects this entry)."""
    merged = _merge(old, fragment)
    if harness == "opencode" and not merged.get("model"):
        model = next(iter((fragment.get("provider") or {}).get("mantiq", {}).get("models") or {}), None)
        if model:
            merged["model"] = f"mantiq/{model}"
    if harness == "hermes":
        entry = (fragment.get("providers") or {}).get("mantiq") or {}
        model = entry.get("default_model")
        if model:
            cur = merged.get("model")
            if cur is None:
                first = (entry.get("models") or [{}])[0]
                ctx = first.get("context_length") if isinstance(first, dict) else None
                merged["model"] = {"provider": "mantiq", "default": model,
                                   "base_url": entry.get("api"), "api_key": entry.get("api_key"),
                                   **({"context_length": ctx} if isinstance(ctx, int) else {})}
            elif isinstance(cur, dict):
                cur.setdefault("provider", "mantiq")
                cur.setdefault("default", model)
                if cur.get("provider") == "mantiq":
                    cur.setdefault("base_url", entry.get("api"))
                    cur.setdefault("api_key", entry.get("api_key"))
    return merged


def write_connect_config(harness: str, target: ConnectTarget, *, dry_run: bool = False,
                         home: Path | None = None, xdg_config_home: str | None = None,
                         hermes_home: str | Path | None = None,
                         now: str | None = None) -> ConnectWriteResult:
    """Write (or, dry-run, only plan) the merged config.  An existing file is copied to
    `<name>.bak.<YYYYMMDD-HHMMSS>` first; a file that is not JSON is replaced (still backed up)."""
    path = config_path_for(harness, home=home, xdg_config_home=xdg_config_home, hermes_home=hermes_home)
    fragment = provider_config(harness, target)
    existed = path.is_file()
    merged: dict[str, Any] = merge_provider_config({}, harness, fragment)
    if existed:
        try:
            old = _load_harness_config(path, harness)
        except (OSError, ValueError):
            old = None
        if isinstance(old, dict):
            merged = merge_provider_config(old, harness, fragment)
            action = "merged"
        else:
            action = "replaced"
    else:
        action = "created"
    text = _dump_harness_config(merged, harness)
    if existed and path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n") == text:
        return ConnectWriteResult(path, None, "unchanged")
    stamp = now or time.strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.name}.bak.{stamp}") if existed else None
    if dry_run:
        return ConnectWriteResult(path, backup, "would_" + action.rstrip("d") if action != "merged" else "would_merge")
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup is not None:
        shutil.copy2(path, backup)
    if harness == "hermes":
        _atomic_write_text(path, text)      # YAML (comments in the old file do not survive a rewrite;
                                            # the .bak copy above keeps them)
    else:
        atomic_write_json(path, merged, indent=2)
    try:
        os.chmod(path, 0o600)          # it can hold the API key (best effort, POSIX semantics)
    except OSError:
        pass
    return ConnectWriteResult(path, backup, action)


def audit_config(harness: str, path: Path, model: str | None = None) -> tuple[CheckResult, ConnectTarget | None]:
    """Step 1 of the check: the file exists, parses, and carries a usable mantiq provider.  On success
    the second element is the target *as saved* (base URL, model, key), so the probe proves the saved
    config, not a fresh guess.  A saved config can hold several models (one entry per model ever
    connected): `model` picks that model's entry when present, else the first - the dashboard passes
    the running model, so its card compares the entry that matches what is actually serving."""
    hint = f"run {ME} --connect {harness} to write it"
    if not path.is_file():
        return CheckResult("config", False, f"no config at {path}: {hint}"), None
    try:
        data = _load_harness_config(path, harness)
    except RuntimeError as e:
        return CheckResult("config", False, str(e)), None
    except (OSError, ValueError) as e:
        kind = "YAML" if harness == "hermes" else "JSON"
        return CheckResult("config", False, f"{path} is not valid {kind} ({e}): {hint}"), None
    if not isinstance(data, dict):
        kind = "YAML" if harness == "hermes" else "JSON"
        return CheckResult("config", False, f"{path} is not a {kind} object: {hint}"), None
    if harness == "opencode":
        provider = ((data.get("provider") or {}).get("mantiq") or {})
        options = provider.get("options") or {}
        models = provider.get("models") or {}
        base = options.get("baseURL")
        model = model if isinstance(models, dict) and model in models else (
            next(iter(models), None) if isinstance(models, dict) else None)
        if provider.get("npm") != "@ai-sdk/openai-compatible" or not base or not model:
            return CheckResult("config", False, f"{path}: no usable mantiq provider (npm/baseURL/models): {hint}"), None
        limit = (models.get(model) or {}).get("limit") or {}
        context = int(limit.get("context") or DEFAULT_CONTEXT)
        return (CheckResult("config", True, f"{path}: mantiq provider for {model} at {base}"),
                ConnectTarget(base_url=_server_root(str(base)) + "/v1", model=str(model), context=context,
                              api_key=str(options.get("apiKey") or PLACEHOLDER_KEY)))
    if harness == "hermes":
        provider = ((data.get("providers") or {}).get("mantiq") or {})
        if not isinstance(provider, dict):
            return CheckResult("config", False, f"{path}: no usable mantiq provider (api/models): {hint}"), None
        raw_models = provider.get("models") or []
        ids: list[str] = []
        ctx_by_id: dict[str, int] = {}
        for m in raw_models if isinstance(raw_models, list) else []:
            mid = m if isinstance(m, str) else (m.get("id") or m.get("name")) if isinstance(m, dict) else None
            if mid:
                ids.append(str(mid))
                if isinstance(m, dict) and isinstance(m.get("context_length"), int):
                    ctx_by_id[str(mid)] = m["context_length"]
        model = model if model in ids else (str(provider.get("default_model") or "") or (ids[0] if ids else None))
        base = provider.get("api") or provider.get("base_url") or provider.get("url")
        if not base or not model:
            return CheckResult("config", False, f"{path}: no usable mantiq provider (api/models): {hint}"), None
        top = data.get("model") if isinstance(data.get("model"), dict) else {}
        # The per-model context_length this entry saved (what Hermes honors) when there is one;
        # the top-level model.context_length pin only counts when this entry is the default route.
        context = ctx_by_id.get(str(model)) or (
            top.get("context_length") if top.get("provider") == "mantiq" and isinstance(top.get("context_length"), int)
            else DEFAULT_CONTEXT)
        return (CheckResult("config", True, f"{path}: mantiq provider for {model} at {base}"),
                ConnectTarget(base_url=_server_root(str(base)) + "/v1", model=str(model),
                              context=int(context),
                              api_key=str(provider.get("api_key") or top.get("api_key") or PLACEHOLDER_KEY)))
    provider = ((data.get("providers") or {}).get("mantiq") or {})
    models = provider.get("models") or []
    entries = [m for m in models if isinstance(m, dict)] if isinstance(models, list) else []
    first = next((m for m in entries if m.get("id") == model), entries[0] if entries else {})
    base, model = provider.get("baseUrl"), first.get("id")
    if not base or not model or provider.get("api") != "openai-completions":
        return CheckResult("config", False, f"{path}: no usable mantiq provider (baseUrl/api/models): {hint}"), None
    return (CheckResult("config", True, f"{path}: mantiq provider for {model} at {base}"),
            ConnectTarget(base_url=_server_root(str(base)) + "/v1", model=str(model),
                          context=int(first.get("contextWindow") or DEFAULT_CONTEXT),
                          api_key=str(provider.get("apiKey") or PLACEHOLDER_KEY)))


def _request(url: str, target: ConnectTarget, body: dict | None, timeout: float) -> dict:
    headers = {"Accept": "application/json", "User-Agent": f"mntq-connect-check/{target.model}"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    if target.api_key:
        headers["Authorization"] = "Bearer " + target.api_key
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _why(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        if e.code in (401, 403):
            return "the server refused the key: check apiKey in the harness config"
        if e.code == 404:
            return "the server answered 404: is this a Mantiq server at that address?"
        return f"the server answered HTTP {e.code}"
    if isinstance(e, (urllib.error.URLError, TimeoutError, OSError)):
        return f"could not reach the server ({e}): start it first ({ME}), then run the check again"
    return f"{type(e).__name__}: {e}"


def probe_server(target: ConnectTarget, *, timeout: float = 5.0) -> CheckResult:
    """Step 2: GET {base}/models answers (the discovery call both harnesses make first)."""
    try:
        data = _request(target.base_url + "/models", target, None, timeout)
    except Exception as e:  # noqa: BLE001 - a probe reports, it does not raise
        return CheckResult("server", False, _why(e))
    ids = [str(m.get("id") or "") for m in data.get("data") or [] if isinstance(m, dict)]
    ids = [i for i in ids if i]
    if not ids:
        # The early dashboard answers with its placeholder engine before any model is loaded (its
        # canned text then "calls" ping_workspace with {}): a failed check here must say to finish
        # the load, not blame the tool call.
        return CheckResult("server", False,
                           "the server answered but no model is loaded yet (the dashboard's placeholder "
                           "is serving) - finish the setup / load a model in the Mantiq window, then test again")
    detail = f"{target.base_url}/models answered (models: {', '.join(ids[:4])})"
    return CheckResult("server", True, detail)


def _n_ctx(props: dict) -> int:
    """The context in a /props answer (llama.cpp's default_generation_settings.n_ctx, else a bare n_ctx): 0 if absent."""
    sources: list[dict] = []
    if isinstance(props, dict):
        gen = props.get("default_generation_settings")
        if isinstance(gen, dict):
            sources.append(gen)
        sources.append(props)
    for src in sources:
        try:
            n = int(src.get("n_ctx") or 0)
        except (TypeError, ValueError):
            n = 0
        if n > 0:
            return n
    return 0


def _models_ctx(models: dict) -> int:
    """The context in a /v1/models answer (context_length, else meta.n_ctx): 0 if absent."""
    for m in (models.get("data") or []) if isinstance(models, dict) else []:
        if not isinstance(m, dict):
            continue
        for src in (m, m.get("meta") if isinstance(m.get("meta"), dict) else {}):
            try:
                n = int(src.get("context_length") or src.get("n_ctx") or 0)
            except (TypeError, ValueError):
                n = 0
            if n > 0:
                return n
    return 0


def server_context(target: ConnectTarget, *, timeout: float = 5.0) -> int:
    """The context the running server actually serves: /props (n_ctx), else /v1/models (context_length).  0 when it
    cannot be read (server off, or an unexpected shape) - the caller keeps whatever it guessed."""
    root = _server_root(target.base_url)
    for url, pick in ((root + "/props", _n_ctx), (target.base_url + "/models", _models_ctx)):
        try:
            n = pick(_request(url, target, None, timeout))
        except Exception:  # noqa: BLE001 - a probe reports, it does not raise
            n = 0
        if n > 0:
            return n
    return 0


def live_target(target: ConnectTarget, *, timeout: float = 5.0) -> ConnectTarget:
    """The target with the context the running server actually serves, when that can be read.  A fresh machine has
    no saved config, so resolve_target falls back to DEFAULT_CONTEXT (32768) - the harness would then compact far
    too early against a 65536 engine.  The server is the source of truth; unreadable (server off) leaves the guess."""
    n = server_context(target, timeout=timeout)
    return replace(target, context=n) if n > 0 and n != target.context else target


def probe_tool_call(harness: str, target: ConnectTarget, *, timeout: float = 240.0) -> CheckResult:
    """Step 3: one forced tool call, shaped as the harness sends it; the reply must call
    ping_workspace with the asked-for message."""
    body = {
        "model": target.model,
        "messages": [{"role": "user", "content": TOOL_PROMPT}],
        "tools": [{"type": "function", "function": {
            "name": TOOL_NAME, "description": "Acknowledge a message from the workspace",
            "parameters": {"type": "object", "properties": {"message": {"type": "string"}},
                           "required": ["message"]}}}],
        "tool_choice": "required",
        "max_tokens": 1024,
        "temperature": 0,
    }
    try:
        data = _request(target.base_url + "/chat/completions", target, body, timeout)
        message = (data.get("choices") or [{}])[0].get("message") or {}
        calls = message.get("tool_calls") or []
    except Exception as e:  # noqa: BLE001 - a probe reports, it does not raise
        return CheckResult("tool call", False, _why(e))
    for call in calls:
        fn = call.get("function") or {}
        if fn.get("name") != TOOL_NAME:
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            return CheckResult("tool call", False, f"called {TOOL_NAME} but its arguments are not valid JSON: {str(fn.get('arguments'))[:80]!r}")
        if isinstance(args, dict) and "hello" in json.dumps(args).lower():
            return CheckResult("tool call", True, f"called {TOOL_NAME} with {json.dumps(args)}")
        return CheckResult("tool call", False, f"called {TOOL_NAME} with {json.dumps(args)[:80]}, not the message asked for")
    asked = ", ".join(str(c.get("function", {}).get("name")) for c in calls if isinstance(c, dict)) or "nothing"
    text = str(message.get("content") or "")[:60]
    return CheckResult("tool call", False,
                       f"called {asked} instead of {TOOL_NAME}; answered: {text!r}" if calls else
                       f"the model answered in words ({text!r}) and did not call {TOOL_NAME}")


def run_connect(harness: str, *, check: bool = False, url: str | None = None, dry_run: bool = False,
                config_dicts: Sequence[dict] = (), home: Path | None = None,
                xdg_config_home: str | None = None, hermes_home: str | Path | None = None,
                timeout: float = 240.0) -> int:
    """`--connect` (write/merge the provider), `--connect-check` / `--connect --check` (audit + probe).
    Returns the process exit code: 0 only when the step(s) succeeded."""
    target = resolve_target(url, config_dicts)
    if check:
        path = config_path_for(harness, home=home, xdg_config_home=xdg_config_home, hermes_home=hermes_home)
        results: list[CheckResult] = []
        config_result, saved = audit_config(harness, path, target.model)
        results.append(config_result)
        probe_target = saved if saved is not None else target
        if saved is not None:
            server = probe_server(probe_target)
            results.append(server)
            results.append(probe_tool_call(harness, probe_target, timeout=timeout)
                           if server.ok else
                           CheckResult("tool call", False, "not attempted: the server did not answer"))
        for r in results:
            say(f"[{('OK' if r.ok else 'FAIL')}] {r.name}: {r.detail}")
        return 0 if all(r.ok for r in results) else 1
    # the running server is the source of truth for the context: a fresh machine has no saved config, so the
    # limits would otherwise be written from DEFAULT_CONTEXT and the harness would compact far too early.
    target = live_target(target)
    result = write_connect_config(harness, target, dry_run=dry_run, home=home,
                                  xdg_config_home=xdg_config_home, hermes_home=hermes_home)
    verb = {"created": "created", "merged": "merged into", "replaced": "replaced (not JSON) ",
            "would_create": "would create", "would_merge": "would merge into",
            "would_replace": "would replace (not JSON) ", "unchanged": "already up to date: "}[result.action]
    say(f"{verb} {result.path}" + (f"  (backup: {result.backup})" if result.backup else ""))
    if dry_run:
        lines = _dump_harness_config(provider_config(harness, target), harness).splitlines()
        say("Dry run: nothing was written. The mantiq entry:")
        for line in lines:
            say("  " + line)
    else:
        ok(f"restart {HARNESS_TITLES.get(harness, harness)} to pick it up" if result.action != "unchanged"
           else "the config already held exactly this entry")
        say(f"  then check it any time: {ME} --connect-check {harness}")
    return 0
