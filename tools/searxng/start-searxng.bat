@echo off
rem Mantiq's local SearXNG (native Python on Windows, no Docker): http://127.0.0.1:8888
rem Serves the Web Search toggle's top-priority provider (serve/web_search.py, SEARXNG_URL).
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo SearXNG's virtual environment is missing: tools\searxng\.venv
  echo Create it with:  py -3.12 -m venv tools\searxng\.venv
  echo Then install:    tools\searxng\.venv\Scripts\python.exe -m pip install --no-build-isolation -r tools\searxng\src\requirements.txt
  pause
  exit /b 1
)
if not exist "settings.yml" (
  echo settings.yml is missing next to this script ^(see tools\searxng\README.md^).
  pause
  exit /b 1
)
if not exist "src\searx\webapp.py" (
  echo The SearXNG source clone is missing: tools\searxng\src
  echo Clone it with:  git clone --depth 1 https://github.com/searxng/searxng.git tools\searxng\src
  echo ^(on Windows, sparse-check out without utils\templates\etc\httpd etc.: see README.md^)
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
set "SEARXNG_SETTINGS_PATH=%~dp0settings.yml"
rem shims\ first: pwd.py stubs the Unix-only module SearXNG imports even with the limiter off
set "PYTHONPATH=%~dp0shims;%~dp0src;%PYTHONPATH%"
echo Starting SearXNG on http://127.0.0.1:8888  (Ctrl+C to stop)
python -m searx.webapp
endlocal
