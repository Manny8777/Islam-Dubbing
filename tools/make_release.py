"""Check the project before a public push: no API keys, tokens or private files in what git would publish.

    python tools/make_release.py      # (--check is accepted too; CI runs it on every push)

Looks at the files git tracks plus new files git doesn't ignore (so workspace/, engines/, models/, settings.json and
logs are left out by .gitignore), then checks every file for API keys and tokens. Exit code 1 when anything is found.
"""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
FORBIDDEN = re.compile(r"(^|/)(settings\.json|settings\.backup[^/]*|\.env|[^/]*\.env|\.deendub-publish\.json|"
                       r"\.deendub-publish-state/.*|workspace/.*|engines/.*|models/.*)$")
SECRETS = [
    ("Anthropic key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("Google key", re.compile(r"AIza[0-9A-Za-z_\-]{30,}")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9]{32,}")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}")),
    # a filled-in key field ("ANTHROPIC_API_KEY"-style environment variable names are fine)
    ("key in JSON", re.compile(r'"(?:[a-z_]*api_key|admin_token|submission_token|hf_token|access_token|refresh_token|id_token)"\s*:\s*"(?![A-Z_]+")[^"]{8,}"')),
    ("DeenDub studio key", re.compile(r'dd_studio_[a-f0-9]{64}')),
]


def files():
    out = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, text=True)
    return [p for p in out.splitlines() if p and (ROOT / p).is_file()]


def scan(paths):
    problems = []
    for p in paths:
        if FORBIDDEN.search(p):
            problems.append(f"{p}: must never be published")
            continue
        try:
            text = (ROOT / p).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for name, rx in SECRETS:
            if rx.search(text):
                problems.append(f"{p}: looks like it contains a {name}")
    return problems


def main():
    paths = files()
    problems = scan(paths)
    if problems:
        print("Stop: secrets or private files found\n  " + "\n  ".join(problems))
        return 1
    print(f"{len(paths)} files, no secrets found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
