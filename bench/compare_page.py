"""Side-by-side page of the proofread and translate benchmarks: the reference model next to each other model, line by
line (results written by proof_bench.py / mt_bench.py).

usage: python bench/compare_page.py <out.html> --jobs <job> [<job> ...] --models <reference> <model> [...]
       [--results bench/results] [--notes notes.json]
notes.json (optional): {"<job>|<step>|<model>|<line id>": "Error: …" / "Minor: …"} shown under that cell, and
"_summary": "…" at the top.
"""
import argparse
import html
import json
import pathlib

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--jobs", nargs="+", required=True)
ap.add_argument("--models", nargs="+", required=True, help="the first is the reference")
ap.add_argument("--results", default=str(pathlib.Path(__file__).resolve().parent / "results"))
ap.add_argument("--notes", default="")
args = ap.parse_args()
BENCH = pathlib.Path(args.results)
JOBS = {j: j for j in args.jobs}
REF = args.models[0]
MODELS = args.models
SHORT = {m: m + (" (reference)" if m == REF else "") for m in MODELS}
out = pathlib.Path(args.out)
notes = json.loads(pathlib.Path(args.notes).read_text(encoding="utf-8")) if args.notes else {}
esc = html.escape


def load(step, job, model):
    f = BENCH / step / f"{job}__{model}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def cell(text, note, rtl=False):
    n = f'<div class="note {note.split(":")[0].lower()}">{esc(note)}</div>' if note else ""
    return f'<td{" dir=rtl class=ar" if rtl else ""}>{esc(text or "—")}{n}</td>'


def table(step, job):
    runs = {m: load(step, job, m) for m in MODELS}
    have = [m for m in MODELS if runs[m]]
    if not have:
        return "<p class=faint>No results yet.</p>"
    head = "".join(f"<th>{SHORT[m]}<span>{runs[m]['seconds']:.0f}s{' · ' + esc(runs[m]['error'][:60]) if runs[m]['error'] else ''}</span></th>" for m in have)
    rows = []
    if step == "mt":                          # every model translated the same lines
        ref = runs[have[0]]["lines"]
        for k, line in enumerate(ref):
            tds = [cell(line["ar"], "", True)]
            for m in have:
                ls = runs[m]["lines"]
                x = ls[k] if k < len(ls) else {}
                tds.append(cell(x.get("en", ""), notes.get(f"{job}|mt|{m}|{line['id']}", "")))
            rows.append(f"<tr><td class=id>{line['id']}</td>{''.join(tds)}</tr>")
        return f"<table><tr><th>#</th><th>Arabic</th>{head}</tr>{''.join(rows)}</table>"
    # proofread: models may group the pauses differently, so each model is its own list of lines
    cols = []
    for m in have:
        items = "".join(
            f'<div class=line><b>{x["id"]}</b> <span dir=rtl class=ar>{esc(x["ar"])}</span>'
            + (f'<div class=note {"" if not x.get("note") else ""}>{esc(x["note"])}</div>' if x.get("note") else "")
            + (f'<div class="note {notes[k].split(":")[0].lower()}">{esc(notes[k])}</div>' if (k := f"{job}|proof|{m}|{x["id"]}") in notes else "")
            + "</div>" for x in runs[m]["lines"])
        cols.append(f"<div class=col><h4>{SHORT[m]} <span>{runs[m]['seconds']:.0f}s · {len(runs[m]['lines'])} lines</span></h4>{items}</div>")
    raw = " ".join(x["ar_in"] for x in runs[have[0]]["lines"])
    return f'<div class=raw><b>Transcript before proofreading</b><div dir=rtl class=ar>{esc(raw)}</div></div><div class=cols>{"".join(cols)}</div>'


summary = notes.get("_summary", "")
sections = []
for step, title in (("mt", "Translate"), ("proof", "Proofread")):
    body = "".join(f"<h3>{JOBS[j]} <span class=faint>{j}</span></h3>{table(step, j)}" for j in JOBS)
    sections.append(f'<section id={step}><h2>{title}</h2>{body}</section>')
page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Local models vs Sonnet</title><style>
:root{{--bg:#fff;--fg:#1d1d1f;--mut:#6b6b70;--line:#e3e3e6;--card:#f6f6f8;--bad:#c62828;--minor:#b26a00;--ok:#2e7d32}}
@media (prefers-color-scheme:dark){{:root{{--bg:#16171a;--fg:#e8e8ea;--mut:#9a9aa0;--line:#2c2d31;--card:#1e1f23;--bad:#ff6b6b;--minor:#ffb84d;--ok:#6fcf74}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif;margin:0;padding:16px;max-width:1500px;margin:auto}}
h2{{border-bottom:2px solid var(--line);padding-bottom:4px;margin-top:32px}} h3{{margin:24px 0 8px}} h3 .faint,.faint{{color:var(--mut);font-weight:400;font-size:12px}}
nav a{{margin-right:16px;color:inherit}} .summary{{background:var(--card);padding:12px 16px;border-radius:8px;white-space:pre-wrap}}
.wrap{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;min-width:900px}} td,th{{border:1px solid var(--line);padding:6px 8px;vertical-align:top;text-align:left}}
th span,h4 span{{display:block;font-weight:400;font-size:11px;color:var(--mut)}} td.id{{color:var(--mut);width:24px}}
.ar{{font-size:16px;font-family:"Noto Naskh Arabic","Amiri",serif}} td.ar{{width:24%}}
.note{{margin-top:4px;font-size:12px;color:var(--mut)}} .note.error{{color:var(--bad);font-weight:600}} .note.minor{{color:var(--minor)}} .note.ok{{color:var(--ok)}}
.cols{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}} .col{{background:var(--card);border-radius:8px;padding:8px 12px}}
.line{{border-top:1px solid var(--line);padding:6px 0}} .raw{{background:var(--card);border-radius:8px;padding:8px 12px;margin-bottom:12px}}
</style></head><body><h1>Local models vs Sonnet</h1><nav><a href="#mt">Translate</a><a href="#proof">Proofread</a></nav>
{f'<div class=summary>{esc(summary)}</div>' if summary else ''}
<p class=faint>Same input for every model: translation starts from the same proofread Arabic; proofreading from the same raw transcript.
Notes: <b style="color:var(--bad)">Error</b> = meaning wrong · <b style="color:var(--minor)">Minor</b> = awkward or slightly off · no note = fine (wording may differ from Sonnet).</p>
{''.join(s.replace('<table', '<div class=wrap><table').replace('</table>', '</table></div>') for s in sections)}
</body></html>"""
out.write_text(page, encoding="utf-8")
print("wrote", out)
