#!/usr/bin/env python3
"""SPN JSON (Lean2SPN `#spn` 출력) → 기호 위주 HTML.

usage: spn_render.py IN.json [--meta META.json] [-o OUT.html]

META.json (선택, 사람이 채우는 메타층):
  {"class": "Π⁰₁", "min_theory": "IΣ₁", "ordinal": "ω^ω",
   "chain": [["Con(IΣ₁)", "φ", "EA ⊢ Con(T) ↔ RFN_Π₁(T)"], ...],
   "walls": ["IΣ₁ ⊬ Con(IΣ₁)", ...]}
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

BADGE_CLS = {"I": "i", "C": "c", "AC": "x", "✗": "x"}
LAYER_ORDER = ["L1", "L2", "L3", "L4"]

CSS = """
:root{--bg:#07080c;--card:#0d0f17;--ink:#ebe7df;--dim:#a39d93;--faint:#5f5950;
--gold:#d4af37;--cool:#7fa9c4;--red:#c25454;--green:#6fae86;--ln:rgba(127,169,196,.18);color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.6 "IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;padding:32px max(16px,env(safe-area-inset-left,0px))}
main{max-width:980px;margin:0 auto}h1{font-size:20px;color:var(--gold);letter-spacing:.08em}
h2{font-size:12px;letter-spacing:.3em;color:var(--cool);margin:36px 0 10px;text-transform:uppercase}
.tw{overflow-x:auto;border:1px solid var(--ln);border-radius:4px;margin:8px 0 18px}
table{border-collapse:collapse;width:100%}td,th{padding:7px 10px;border-bottom:1px solid var(--ln);text-align:left;vertical-align:top}
th{color:var(--cool);font-weight:400;font-size:11px;letter-spacing:.14em}td.n{color:var(--gold);white-space:nowrap}
td.d{color:var(--dim);font-size:13px}.b{border:1px solid;border-radius:9px;padding:0 6px;font-size:11px}
.b.i{color:var(--green)}.b.c{color:var(--gold)}.b.x{color:var(--red)}.doc{color:var(--faint);font-size:12px}
"""


def esc(s: object) -> str:
    return html.escape(str(s))


def badge(b: str) -> str:
    return f'<span class="b {BADGE_CLS.get(b, "c")}">{esc(b)}</span>'


def table(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(rows_i) + "</tr>" for rows_i in rows)
    return f'<div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def render(spn: dict, meta: dict | None) -> str:
    decls = spn["decls"]
    m = spn["meta"]
    out = [f"<h1>SPN · {esc(spn['target'])}</h1>"]

    # ── M: 메타층 ─────────────────────────────────────────────
    mrows = [
        ['<td class="n">M0</td>', "<td>kernel</td>", f"<td>{esc(m['kernel'])}</td>"],
        ['<td class="n">M0</td>', "<td>axioms</td>", f"<td>{esc(', '.join(m['axioms']) or '∅')}</td>"],
        ['<td class="n">M0</td>', "<td>badge</td>", f"<td>{badge(m['badge'])}</td>"],
    ]
    if meta:
        for k, lab in (("class", "M1 class"), ("min_theory", "M2 min T"), ("ordinal", "M2 |T|")):
            if k in meta:
                mrows.append([f'<td class="n">{lab.split()[0]}</td>', f"<td>{lab.split(' ', 1)[1]}</td>",
                              f"<td>{esc(meta[k])}</td>"])
        for a, b, why in meta.get("chain", []):
            mrows.append(['<td class="n">M3</td>', f"<td>{esc(a)} ⟹ {esc(b)}</td>", f'<td class="d">{esc(why)}</td>'])
        for w in meta.get("walls", []):
            mrows.append(['<td class="n">M4</td>', "<td>wall</td>", f"<td>{esc(w)}</td>"])
        if "vector" in meta:
            mrows.append(['<td class="n">M5</td>', "<td>vector</td>", f"<td>{esc(meta['vector'])}</td>"])
        for u in meta.get("inductions", []):
            mrows.append(['<td class="n">M2·Ind</td>', f"<td>{esc(u['decl'].split('.')[-1])}</td>",
                          f'<td class="d">{esc(u["cls"])} : {esc(u["motive"])}</td>'])
        for c in meta.get("caveats", []):
            mrows.append(['<td class="n">!</td>', "<td>caveat</td>", f'<td class="d">{esc(c)}</td>'])
    out += ["<h2>M · meta</h2>", table(["#", "key", "value"], mrows)]

    # ── L1–L4 ────────────────────────────────────────────────
    by_layer: dict[str, list[dict]] = {}
    for d in decls:
        by_layer.setdefault(d["layer"], []).append(d)
    for layer in LAYER_ORDER:
        ds = by_layer.get(layer, [])
        if layer == "L2":
            rows = [[f'<td class="n">A{i}</td>', f"<td>{esc(a)}</td>"] for i, a in enumerate(m["axioms"], 1)]
            rows += [[f'<td class="n">{esc(d["name"])}</td>', f"<td>{esc(d['stmt'])}</td>"] for d in ds]
            out += ["<h2>L2 · axioms</h2>", table(["id", "axiom"], rows or [['<td>∅</td>', '<td></td>']])]
            continue
        if not ds:
            continue
        rows = []
        for d in ds:
            doc = f'<div class="doc">{esc(d["doc"].strip())}</div>' if d.get("doc") else ""
            rows.append([f'<td class="n">{esc(d["name"].split(".")[-1])}</td>',
                         f"<td>{esc(d['stmt'])}{doc}</td>",
                         f"<td>{badge(d['badge'])}</td>",
                         f'<td class="d">{esc(", ".join(u.split(".")[-1] for u in d["uses"]) or "—")}</td>'])
        out += [f"<h2>{layer}</h2>", table(["id", "statement", "str", "uses"], rows)]

    # ── L5: 각 정리의 유도 ─────────────────────────────────────
    for d in decls:
        if not d["steps"]:
            continue
        rows = []
        for i, s in enumerate(d["steps"], 1):
            rule = {"var": "Var", "hyp": "Hyp", "let": "Def", "have": "⊢", "qed": "∎"}[s["kind"]]
            rows.append([f'<td class="n">[{i}]</td>',
                         f'<td>{esc(s["name"])} : {esc(s["stmt"])}</td>',
                         f'<td class="d">{rule} ; {esc(", ".join(s["deps"]) or "—")}</td>',
                         f'<td class="d">{esc(", ".join(s["rules"]) or "—")}</td>'])
        out += [f"<h2>L5 · {esc(d['name'].split('.')[-1])}</h2>",
                table(["#", "judgment", "rule ; deps", "lib"], rows)]

    body = "\n".join(out)
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>SPN {esc(spn['target'])}</title><style>{CSS}</style></head>"
            f"<body><main>{body}</main></body></html>")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--meta", type=Path)
    ap.add_argument("-o", "--output", type=Path)
    a = ap.parse_args()
    spn = json.loads(a.input.read_text(encoding="utf-8"))
    meta = dict(spn["meta"].get("auto", {}))
    if a.meta:  # 사람이 채운 값이 자동값을 덮어쓴다
        meta.update(json.loads(a.meta.read_text(encoding="utf-8")))
    doc = render(spn, meta)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(doc, encoding="utf-8")
    else:
        sys.stdout.write(doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
