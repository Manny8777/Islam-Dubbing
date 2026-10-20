#!/usr/bin/env bash
# One-time setup for Islamic Talk Dubbing on Linux/macOS. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"

echo "=== 1/5  uv (Python manager) ==="
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "=== 2/5  App ==="
[ -x .venv/bin/python ] || uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt

echo "=== 3/5  Speech engine (Whisper, Cohere, EgypTalk, Seamless, Kokoro, SILMA) ==="
SP=services/speech
SPY=$SP/.venv/bin/python
[ -x $SPY ] || uv venv $SP/.venv --python 3.11
if command -v nvidia-smi >/dev/null; then
  uv pip install --python $SPY torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu128
else
  echo "No NVIDIA GPU found: CPU build of PyTorch (works, but slowly)."
  uv pip install --python $SPY torch torchaudio torchvision
fi
uv pip install --python $SPY -r $SP/requirements.txt
# SILMA voice cloning without its clashing pins, plus what it needs
uv pip install --python $SPY --no-deps silma-tts==1.0.5 catt_tashkeel==1.0.2
uv pip install --python $SPY cached_path ema_pytorch hydra-core matplotlib pydub safetensors tomli torchdiffeq \
  transformers_stream_generator unidecode vocos "x_transformers>=1.31.14"
cp -r $SP/stubs/nemo_text_processing "$($SPY -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')/"

echo "=== 4/5  ffmpeg ==="
command -v ffmpeg >/dev/null || echo "Please install ffmpeg (e.g. 'sudo apt install ffmpeg' or 'brew install ffmpeg')."

echo "=== 5/5  Speech models (about 3.5 GB, first time only) ==="
$SP/.venv/bin/python $SP/prefetch.py || echo "Model download will be retried the first time you dub."

echo "Done. Start the app with:  .venv/bin/python server.py   (then open http://127.0.0.1:7860)"
