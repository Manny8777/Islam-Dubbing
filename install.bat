@echo off
rem One-time setup for the Islamic Talk Dubbing Studio on Windows. Safe to run again: finished steps are skipped.
rem It checks this PC, picks a setup profile (see setup\profiles.py) and installs the engines and models into this folder.
rem Pass options through, e.g.:  install.bat --profile local8 --yes   or   install.bat --hf-token hf_xxx
setlocal
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
  echo Installing uv ^(Python manager^)...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
where uv >nul 2>nul || (echo Could not install uv. See https://docs.astral.sh/uv/ & pause & exit /b 1)

uv run --python 3.11 --no-project setup\detect.py
echo.
uv run --python 3.11 --no-project setup\install.py %*
set "CODE=%ERRORLEVEL%"
if "%CODE%"=="0" (
  echo.
  .venv\Scripts\python.exe setup\doctor.py --quick
)
pause
exit /b %CODE%
