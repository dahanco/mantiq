# Local SearXNG for Mantiq's Web Search (native Python on Windows, no Docker)

An isolated SearXNG instance on `http://127.0.0.1:8888`, used by `serve/web_search.py`
as the top-priority search provider (`SEARXNG_URL`, Settings › Tools › Web Search).
Unlimited and keyless: no rate limits, no API keys. When it is not running, Mantiq
falls back to Tavily / Brave / `ddgs` / DuckDuckGo HTML automatically.

## Run it

```
tools\searxng\start-searxng.bat
```

Then check: `http://127.0.0.1:8888/search?q=test&format=json`

## Layout (all local, gitignored except the .bat / this file / .gitignore)

- `.venv\` — Python 3.12 virtual environment (never touches Mantiq's Python).
- `src\` — a shallow clone of https://github.com/searxng/searxng, sparse-checked-out
  without `utils/templates/etc/httpd/**` etc.: those deployment templates contain
  files like `searxng.conf:socket` whose colon is illegal on Windows/NTFS.
- `settings.yml` — this machine's settings (JSON format on, limiter and image proxy
  off, google/bing/duckduckgo/wikipedia enabled, random `secret_key`). Regenerate it
  rather than sharing it.
- `shims\pwd.py` — Windows shim for the Unix `pwd` module: SearXNG's
  `searx/valkeydb.py` imports it at top level (for a log line on Valkey failure),
  which otherwise kills the webapp on Windows even with the limiter off. The start
  script puts `shims\` first on `PYTHONPATH`. (That import is the one hard
  Linux-only spot found; everything else runs natively.)

## Recreate from scratch

```
py -3.12 -m venv tools\searxng\.venv
tools\searxng\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
git clone --depth 1 https://github.com/searxng/searxng.git tools\searxng\src
rem (on Windows: drop the *socket template files from the sparse checkout, see above)
tools\searxng\.venv\Scripts\python.exe -m pip install --no-build-isolation -r tools\searxng\src\requirements.txt
```

with `SEARXNG_SETTINGS_PATH` set to `tools\searxng\settings.yml` (the start script
does this) and `PYTHONPATH` including `tools\searxng\src`.

Verified on Windows 11 + Python 3.12.7: every pinned requirement installs from
wheels (`lxml`, `msgspec`, `curl_cffi`, `pyyaml`, …), and
`GET /search?format=json` returns results.
