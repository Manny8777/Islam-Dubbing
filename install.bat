@echo off
rem One-time setup for Islamic Talk Dubbing on Windows. Safe to run again (it skips what's already done).
rem Installs: uv (Python manager), the app, the speech engine (Whisper + Kokoro voices, GPU build of PyTorch),
rem and downloads the speech models. Translation runs through Ollama (ollama.com) or your own server.
setlocal
cd /d "%~dp0"

echo.
echo === 1/5  uv (Python manager) ===
where uv >nul 2>nul
if errorlevel 1 (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
where uv >nul 2>nul || (echo Could not install uv. See https://docs.astral.sh/uv/ & pause & exit /b 1)

echo.
echo === 2/5  App ===
if not exist .venv\Scripts\python.exe uv venv .venv --python 3.11 || goto :fail
uv pip install --python .venv\Scripts\python.exe -r requirements.txt || goto :fail

echo.
echo === 3/5  Speech engine (Whisper, Cohere, EgypTalk, Seamless, Kokoro, SILMA) ===
set "SP=services\speech"
set "SPY=%SP%\.venv\Scripts\python.exe"
if not exist %SPY% uv venv %SP%\.venv --python 3.11 || goto :fail
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo No NVIDIA GPU found: installing the CPU build of PyTorch. It works, but slowly.
  uv pip install --python %SPY% torch torchaudio torchvision || goto :fail
) else (
  uv pip install --python %SPY% torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :fail
)
uv pip install --python %SPY% -r %SP%\requirements.txt || goto :fail
rem SILMA voice cloning: its strict pins clash with the recognisers, so install it without them, plus what it needs.
uv pip install --python %SPY% --no-deps silma-tts==1.0.5 catt_tashkeel==1.0.2 || goto :fail
uv pip install --python %SPY% cached_path ema_pytorch hydra-core matplotlib pydub safetensors tomli torchdiffeq transformers_stream_generator unidecode vocos "x_transformers>=1.31.14" || goto :fail
xcopy /E /I /Y %SP%\stubs\nemo_text_processing %SP%\.venv\Lib\site-packages\nemo_text_processing >nul

echo.
echo === 4/5  ffmpeg ===
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo ffmpeg not found; installing it with winget...
  winget install -e --id Gyan.FFmpeg --accept-source-agreements --accept-package-agreements
  echo If ffmpeg is still not found, close this window and open a new one so PATH updates.
)

echo.
echo === 5/5  Speech models (about 3.5 GB, first time only) ===
%SP%\.venv\Scripts\python.exe %SP%\prefetch.py || echo Model download will be retried the first time you dub.

echo.
echo Done. Start the app with run.bat. The Setup page in the app checks everything and,
echo if you use Ollama, downloads the right translation model for your graphics card.
pause
exit /b 0

:fail
echo.
echo Setup stopped because a step failed (see above). Fix it and run install.bat again.
pause
exit /b 1
