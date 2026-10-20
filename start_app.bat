@echo off
rem Desktop launcher: starts the dubbing app in its own window (unless it is already running) and opens it.
cd /d "%~dp0"
curl -s -m 3 http://127.0.0.1:7860/api/health >nul 2>&1
if not errorlevel 1 goto open
start "Islam Dubbing server" /min cmd /c ""%~dp0run.bat""
echo Starting Islam Dubbing...
for /l %%i in (1,1,60) do (
  timeout /t 1 /nobreak >nul
  curl -s -m 2 http://127.0.0.1:7860/api/health >nul 2>&1 && goto open
)
:open
start "" http://127.0.0.1:7860
