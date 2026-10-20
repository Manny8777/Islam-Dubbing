// Pinokio start script: runs the web app (which starts its own speech engine) and opens it.
module.exports = {
  daemon: true,
  run: [
    {
      method: "shell.run",
      params: {
        venv: ".venv",
        env: { DUB_NO_BROWSER: "1", PYTHONIOENCODING: "utf-8" },
        message: ["python server.py"],
        on: [{ event: "/http:\\/\\/[0-9.:]+/", done: true }],
      },
    },
    { method: "local.set", params: { url: "{{input.event[0]}}" } },
  ],
}
