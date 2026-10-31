@echo off
rem Islamic Talk Dubbing Studio. Opens http://127.0.0.1:7860
rem To reach it from your phone or another PC (e.g. over Tailscale), run:  set DUB_HOST=0.0.0.0  before this file.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo The studio isn't installed yet: run install.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe server.py
