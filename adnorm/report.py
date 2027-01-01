"""HTML reports: one self-contained page per dataset and one index page. No scripts and no files from the web."""
from __future__ import annotations

import json
from html import escape

import numpy as np

from .rules import feature_aucs

MARK = {"usable": ("good", "&#10003;", "Clean, large enough and not trivial."), "too trivial": ("critical", "&#10005;", "A simple rule already solves it: leave it out of any comparison."),
        "too small": ("warning", "!", "Too few distinct normals or anomalies are left to measure on."), "broken": ("critical", "&#10005;", "A guarantee failed the final check."),
        "not processed": ("critical", "&#10005;", "The file could not be read or cleaned.")}
# (key in report["removed"], text, 0: removes normals, 1: removes anomalies), in the order in which they happen
STEPS = [("copied_normals", "Copies of normal rows", 0), ("normals_over_limit", "Normals over the size limit", 0), ("label_conflicts", "Anomalies identical to a normal row", 1), ("repeated_anomalies", "Repeated anomalies", 1),
         ("subject_in_training", "Anomalies of subjects in training", 1), ("before_test_period", "Anomalies before the test period", 1), ("easy_anomalies", "Easy anomalies", 1), ("easy_normals", "Normals flagged by the same rule", 0), ("by_rate_cap", "Anomalies over the rate limit", 1)]
CSS = """
:root{color-scheme:light;--page:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--normal:#257de0;--anomaly:#f47230;--good:#0aac23;--warning:#fbb315;--critical:#dc3c3d}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--normal:#338ced;--anomaly:#e76624}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:920px;margin:0 auto;padding:24px 16px 48px}h1{font-size:24px;margin:4px 0 12px;overflow-wrap:anywhere}h2{font-size:17px;margin:0 0 4px}p{margin:4px 0 12px}
section{background:var(--card);border:1px solid var(--grid);border-radius:8px;padding:16px;margin:16px 0}.sub{color:var(--ink2)}a{color:var(--normal)}ul{margin:4px 0;padding-left:20px}li{overflow-wrap:anywhere}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:6px 12px 6px 0;border-bottom:1px solid var(--grid);vertical-align:top}th{color:var(--ink2);font-weight:500}.n{text-align:right}td:first-child{min-width:150px}.why{min-width:240px}.wide svg{min-width:640px}
.chip{display:inline-flex;gap:6px;align-items:center;white-space:nowrap}.chip i{font-style:normal;font-weight:700;width:18px;height:18px;border-radius:9px;display:inline-grid;place-items:center;font-size:12px;color:#fff}.good i{background:var(--good)}.warning i{background:var(--warning);color:#0b0b0b}.critical i{background:var(--critical)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px}.tile b{display:block;font-size:24px;font-weight:600}.key{display:flex;gap:16px;color:var(--ink2);margin:4px 0 8px}.key span::before{content:"";display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;background:var(--c)}
.multi{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:20px}.multi h3{font-size:14px;font-weight:600;margin:0;overflow-wrap:anywhere}svg{display:block;width:100%;height:auto}svg text{fill:var(--ink2);font-size:12px}details{margin-top:12px}summary{cursor:pointer;color:var(--ink2)}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}
"""


def _page(title, body):
    return f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{CSS}</style></head><body><main>{body}</main></body></html>\n'


def _chip(v):
    c, i, _ = MARK[v]; return f'<span class="chip {c}"><i aria-hidden="true">{i}</i>{escape(v)}</span>'


def _list(q): return "<ul>" + "".join(f"<li>{escape(str(s))}</li>" for s in q) + "</ul>" if q else ""


def _table(head, rows, num=()):
    c = lambda j: ' class="n"' if j in num else ""
    return '<div class="scroll"><table><thead><tr>' + "".join(f"<th{c(j)}>{h}</th>" for j, h in enumerate(head)) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td{c(j)}>{v}</td>" for j, v in enumerate(r)) + "</tr>" for r in rows) + "</tbody></table></div>"


KEY = '<div class="key"><span style="--c:var(--normal)">normals</span><span style="--c:var(--anomaly)">anomalies</span></div>'


def _num(v):
    return f"{v:,.0f}" if abs(v) >= 1000 and abs(v) < 1e7 else f"{v:.3g}"


def _bars(counts, color, x0, base, w, h, tips):
    """Columns that show shares of one class, with a 2 px gap; the tallest fills the height h."""
    s = np.asarray(counts, float); s = s / max(s.sum(), 1); top = max(s.max(), 1e-12); b = w / len(s); out = []
    for k, v in enumerate(s):
        if v > 0:
            t = max(v / top * h, 1.0); g = max(b - 2, 1); r = min(3, t, g / 2); x = x0 + k * b + 1
            out.append(f'<path fill="var(--{color})" d="M{x:.1f} {base}V{base - t + r:.1f}q0 {-r:.1f} {r:.1f} {-r:.1f}h{g - 2 * r:.1f}q{r:.1f} 0 {r:.1f} {r:.1f}V{base}z"><title>{escape(tips[k])}: {v:.1%} of the {color == "normal" and "normals" or "anomalies"}</title></path>')
    return "".join(out)


def _pair(edges, normals, anomalies, width, h, ticks, cut=None, label=""):
    """Two histograms on one horizontal axis: normals above, anomalies below."""
    n = len(normals); x0, w = 4, width - 8; top = 18 if cut is not None else 4; b1, b2 = top + h, top + 2 * h + 12; tip = [f"{_num(edges[k])} to {_num(edges[k + 1])}" for k in range(n)]; X = lambda v: x0 + (v - edges[0]) / (edges[-1] - edges[0]) * w
    s = _bars(normals, "normal", x0, b1, w, h, tip) + _bars(anomalies, "anomaly", x0, b2, w, h, tip)
    s += "".join(f'<line x1="{x0}" x2="{x0 + w}" y1="{b}" y2="{b}" stroke="var(--axis)"/>' for b in (b1, b2))
    if cut is not None: s += f'<line x1="{X(cut):.1f}" x2="{X(cut):.1f}" y1="{top - 2}" y2="{b2}" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="6 4"/><text x="{X(cut) + 6:.1f}" y="12">cutoff: easy to the right</text>'
    for v, t in ticks: q = X(v); s += f'<text x="{q:.1f}" y="{b2 + 16}" text-anchor="{"start" if q < 12 else "end" if q > width - 12 else "middle"}">{escape(t)}</text>'
    return f'<svg viewBox="0 0 {width} {b2 + 22}" role="img" aria-label="{escape(label, quote=True)}">{s}</svg>'


def _steps(R):
    n, a = R["source"]["normals"], R["source"]["anomalies"]; rows = [("In the file", "", f"{n:,}", "", f"{a:,}")]
    for k, t, cls in STEPS:
        q = R["removed"].get(k, 0)
        if not q: continue
        if cls: a -= q
        else: n -= q
        rows.append((t, "" if cls else f"&minus;{q:,}", f"{n:,}", f"&minus;{q:,}" if cls else "", f"{a:,}"))
    return _table(["Step", "Normals removed", "Normals left", "Anomalies removed", "Anomalies left"], rows, (1, 2, 3, 4)), n, a


def _rare(R):
    p, t = R["rarity"], R["triviality"]; e = p["edges"]; lo, hi = t["easy_share_at_half_and_double_cutoff"]; N, A = (np.array(p[k]) / max(sum(p[k]), 1) for k in ("normals", "anomalies"))
    if not p["measured"]: return '<section><h2>Easy anomalies were not measured</h2><p class="sub">The data is too small or has too few distinct values for the rarity rule, so it cannot flag any row.</p></section>'
    what = {"drop": "They were removed.", "drop-both": "They were removed, with the normals that the rule flags.", "keep": "They were kept."}[R["options"]["easy"]] if t["easy_share"] else "Here it catches none."
    return (f'<section><h2>{t["easy_share"]:.0%} of the anomalies are easy</h2><p class="sub">{"A simple rarity rule catches them without labels." if t["easy_share"] else "Easy means that a simple rarity rule catches the anomaly without labels."} {what} At half the allowed false alarms the share is {lo:.0%}, at double {hi:.0%}.</p>{KEY}'
            + '<div class="scroll wide">' + _pair(e, p["normals"], p["anomalies"], 860, 90, [(v, f"{v:g}" + ("+" if v == e[-1] else "")) for v in e if v == int(v)], 1.0, "Rarity of held-out normals and of anomalies") + "</div>"
            + '<p class="sub">Rarity of a row in units of the cutoff. Each class is drawn to its own height.</p><details><summary>Show the numbers</summary>'
            + _table(["Rarity", "Share of normals", "Share of anomalies"], [(f"{e[k]:.3g} to {e[k + 1]:.3g}", f"{N[k]:.1%}", f"{A[k]:.1%}") for k in range(len(N)) if N[k] or A[k]], (1, 2)) + "</details></section>")


def _columns(task, top=6):
    R = task.report; n, a = np.vstack([task.X_val, task.test_normals]), task.test_anomalies; q = sorted(feature_aucs(n, a).items(), key=lambda v: -v[1])[:top]
    if not q: return ""
    out, names = [], R["features"]
    for j, v in q:
        x, z = n[:, j], a[:, j]; lo, hi = np.quantile(np.r_[x, z], [0.005, 0.995]); lo, hi = (lo, hi) if hi > lo else (min(x.min(), z.min()), max(x.max(), z.max()))
        e = np.linspace(lo, hi, 21); c, d = (np.histogram(np.clip(u, lo, hi), e)[0] for u in (x, z))
        out.append(f'<div><h3>{escape(names[j])}</h3><div class="sub">ROC-AUC {v:.2f}</div>{_pair(e, c, d, 260, 36, [(lo, _num(lo)), (hi, _num(hi))], None, f"Values of {names[j]} for normals and anomalies")}</div>')
    lim = R["options"]["max_one_feature_auc"]
    return (f'<section><h2>The columns that say most about the label</h2><p class="sub">Measured on the cleaned test data: 0.5 means nothing, 1 means that the column alone separates the anomalies.' + (f" From {lim:g} on, a dataset is too trivial." if lim else "")
            + f' The outer 0.5% of the values are drawn at the edge.</p>{KEY}<div class="multi">{"".join(out)}</div></section>')


def html_report(task, name="dataset", removed=None, back=None):
    """One page about one dataset: verdict, reasons, warnings, what was removed step by step, the easy anomalies, and the columns that
    say most about the label. removed: link to the list of removed rows. back: link to an index page."""
    R = task.report; t = R["task"]; steps, _, _ = _steps(R); lab = R.get("label"); own = R.get("own_split"); d = R["diversity"]
    s = (f'<p><a href="{escape(back, quote=True)}">All datasets</a></p>' if back else "") + f"<h1>{escape(name)}</h1><section><h2>{_chip(R['verdict'])}</h2><p>{MARK[R['verdict']][2]}</p>{_list(R['reasons'])}"
    if lab: s += f"<p class=\"sub\">Label: <b>{escape(lab['column'])} = {escape(lab['anomaly'])}</b> against " + escape(", ".join(f"{k} ({v:.0%})" for k, v in lab["normal"].items())) + (", and others" if lab["normal_values"] > len(lab["normal"]) else "") + "</p>"
    s += "</section>"
    if R["warnings"]: s += f"<section><h2>Check before you use it</h2>{_list(R['warnings'])}</section>"
    if own:
        from .cli import split_findings
        s += f"<section><h2>The file's own training and test split</h2>{_list(split_findings(own) or ['No problem found.'])}</section>"
    e = R["errors"]
    s += f'<section><h2>Errors in the data: {e["share"]:.0%}</h2><p class="sub">The largest of three shares, measured on the data as it came.</p>' + _table(["Error", "Share"], [("Test normals with a copy in training, after a plain random split", f"{e['leak']:.1%}"), ("Anomalies identical to a normal row", f"{e['conflict']:.1%}"), ("Anomalies that repeat another anomaly", f"{e['repeat']:.1%}")], (1,)) + "</section>"
    s += f'<section><h2>What was removed</h2>{steps}' + (f"<p>{R['removed']['other_labels']:,} rows with other labels were left out before.</p>" if R["removed"].get("other_labels") else "") + (f'<p><a href="{escape(removed, quote=True)}">List of the removed rows</a></p>' if removed else "")
    drop = [("constant", "constant_columns"), ("copies of another column", "copied_columns"), ("identifiers", "id_columns"), ("give the label away", "leak_columns"), ("used for the split", "split_column")]; cols = R.get("columns") or []
    drop = [f"{w}: " + ", ".join(cols[j] if j < len(cols) else f"column {j}" for j in R["removed"][k][:20]) + (f" and {len(R['removed'][k]) - 20} more" if len(R["removed"][k]) > 20 else "") for w, k in drop if R["removed"].get(k)]
    s += (f"<p>Columns removed</p>{_list(drop)}" if drop else "") + "</section>"
    if R["rarity"]: s += _rare(R)
    s += _columns(task)
    how = {"random": "at random, with identical rows kept together", "group": f"by subject ({R['split'].get('subjects', 0):,} subjects)", "time": "by time"}[R["split"]["by"]]
    s += f'<section><h2>The cleaned dataset</h2><p class="sub">Split {how}. Training and validation hold normals only.</p><div class="tiles">' + "".join(f'<div class="tile"><b>{t[k]:,}</b><span class="sub">{w}</span></div>' for k, w in (("train", "training normals"), ("validation", "validation normals"), ("test_normals", "test normals"), ("test_anomalies", "test anomalies"), ("features", "columns"))) + "</div>"
    if d["spread"] is not None: s += f"<p>The anomalies are spread {d['spread']:.2f} times as widely as the normals and form about {d['groups']:g} group{'s' if d['groups'] != 1 else ''}.</p>"
    s += f"<details><summary>Options and fingerprint</summary><pre>{escape(json.dumps(R['options'], indent=1))}\nadnorm {R['adnorm']}\nfingerprint {R['fingerprint']}</pre></details></section>"
    return _page(f"{name}: {R['verdict']}", s)


def html_index(reports, same_data=(), same_columns=(), folder="reports"):
    """The index page for many datasets. reports: name -> report, as in report.json."""
    from urllib.parse import quote
    n = len(reports); use = sum(r["verdict"] == "usable" for r in reports.values()); s = f"<h1>{use} of {n} datasets are usable</h1><section><div class=\"tiles\">"
    s += "".join(f'<div class="tile"><b>{sum(r["verdict"] == v for r in reports.values())}</b>{_chip(v)}</div>' for v in MARK if any(r["verdict"] == v for r in reports.values())) + "</div></section>"
    order = sorted(reports, key=lambda k: list(MARK).index(reports[k]["verdict"])); rows = []
    for k in order:
        r = reports[k]; done = "task" in r; t = r.get("task", {}); e = r.get("triviality", {}).get("easy_share")
        rows.append((f'<a href="{folder}/{quote(k)}.html">{escape(k)}</a>' if done else escape(k), _chip(r["verdict"]), f"{t['test_normals']:,}" if done else "", f"{t['test_anomalies']:,}" if done else "", f"{e:.0%}" if e is not None else "", f'<div class="why">{_list(r["reasons"])}</div>' + (f"<span class=\"sub\">{len(r['warnings'])} warning{'s' if len(r['warnings']) != 1 else ''}</span>" if r["warnings"] else "")))
    s += "<section>" + _table(["Dataset", "Verdict", "Test normals", "Test anomalies", "Easy", "Why"], rows, (2, 3, 4)) + "</section>"
    pairs = [f"{a} and {b} share {v:.0%} of the smaller table's rows" for a, b, v in same_data] + [f"{a} and {b}: {v:.0%} of {c} columns hold the same values; probably one source" for a, b, v, c in same_columns]
    if pairs: s += f"<section><h2>Datasets that are not independent</h2>{_list(pairs)}</section>"
    return _page(f"adnorm: {use} of {n} usable", s)
