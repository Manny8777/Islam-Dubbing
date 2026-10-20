// Pinokio install script: same steps as install.bat / install.sh, using Pinokio's own Python, uv and ffmpeg.
module.exports = {
  run: [
    { method: "shell.run", params: { venv: ".venv", message: ["uv pip install -r requirements.txt"] } },
    {
      method: "shell.run",
      params: {
        venv: "services/speech/.venv",
        message: [
          "{{gpu === 'nvidia' ? 'uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128' : 'uv pip install torch torchaudio'}}",
          "uv pip install -r services/speech/requirements.txt",
          "python services/speech/prefetch.py",
        ],
      },
    },
    { method: "notify", params: { html: "Installed. Click <b>Start</b>, then open the app; its Setup page checks everything else." } },
  ],
}
