// Pinokio launcher menu: https://pinokio.co  (one-click install for local AI apps)
module.exports = {
  version: "3.0",
  title: "Islamic Talk Dubbing",
  description: "Dub Arabic Islamic talks into English on your own GPU, with a human review step before anything is voiced.",
  menu: async (kernel, info) => {
    const installed = info.exists("services/speech/.venv") && info.exists(".venv")
    const running = { install: info.running("install.js"), start: info.running("start.js") }
    if (running.install) return [{ default: true, icon: "fa-solid fa-plug", text: "Installing", href: "install.js" }]
    if (!installed) return [{ default: true, icon: "fa-solid fa-plug", text: "Install", href: "install.js" }]
    if (running.start) {
      const local = info.local("start.js")
      return local && local.url
        ? [{ default: true, icon: "fa-solid fa-rocket", text: "Open app", href: local.url },
           { icon: "fa-solid fa-terminal", text: "Terminal", href: "start.js" }]
        : [{ default: true, icon: "fa-solid fa-terminal", text: "Starting…", href: "start.js" }]
    }
    return [
      { default: true, icon: "fa-solid fa-power-off", text: "Start", href: "start.js" },
      { icon: "fa-solid fa-plug", text: "Update / reinstall", href: "install.js" },
    ]
  },
}
