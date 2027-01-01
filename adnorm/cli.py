"""adnorm DATA_OR_FOLDER --out DIR : normalize one table or every supported file in a folder."""
import argparse
import csv
import inspect
import json
import os
import sys
from urllib.parse import quote

from .core import OPTIONS, PRESETS, __version__, check_split, normalize
from .flags import same_columns
from .io import FORMATS, ending, normalize_table, read_table, stem
from .report import html_index, html_report
from .rules import same_data


def parser():
    p = argparse.ArgumentParser(prog="adnorm", description="Normalize anomaly-detection datasets: remove duplicates, label conflicts, leakage and trivial "
                                "anomalies, and say which datasets are fit for conclusions.")
    p.add_argument("data", help=f"a file, or a folder of files ({', '.join(e for e in FORMATS if e.count('.') == 1)}; .csv and .tsv also compressed)")
    p.add_argument("--version", action="version", version=__version__)
    g = p.add_argument_group("reading"); a = g.add_argument
    a("--test", metavar="FILE", help="a second file with the test rows, when training and test data come separately")
    a("--label", default="label", help="label column (default: label)")
    a("--anomaly", action="append", metavar="VALUE", help="label value of an anomaly (default: 1); repeat it for several values")
    a("--normal", action="append", metavar="VALUE", help="label value of a normal row; alone, every other value is an anomaly; with --anomaly, rows with other values are left out")
    a("--drop", default="", metavar="COLUMNS", help="comma-separated columns to ignore, for example row ids")
    g = p.add_argument_group("cleaning"); a = g.add_argument
    a("--group", metavar="COLUMN", help="split by subject: all rows with one value of this column land in one part")
    a("--time", metavar="COLUMN", help="split by time: train on the earliest rows, test on the latest")
    a("--drop-ids", action="store_true", help="remove the columns that look like identifiers")
    a("--drop-leaks", action="store_true", help="remove the columns that give the label away")
    a("--preset", default="default", choices=sorted(PRESETS))
    a("--set", action="append", default=[], metavar="OPTION=VALUE", help="any option of normalize(), for example --set easy=keep")
    g = p.add_argument_group("writing"); a = g.add_argument
    a("--out", help="folder for tasks and reports; without it nothing is written")
    a("--format", default="npz", choices=["npz", "csv", "parquet"], help="file type of the cleaned datasets (default: npz)")
    a("--write-all", action="store_true", help="also write datasets that are not usable")
    a("--audit", action="store_true", help="only report: write no cleaned dataset, and check the file's own split if it has one")
    a("--no-html", action="store_true", help="write no HTML report")
    return p


def options(a, p):
    opt = {}
    for s in a.set:
        k, _, v = s.partition("=")
        try: opt[k] = json.loads(v.replace("None", "null").replace("True", "true").replace("False", "false"))
        except ValueError: opt[k] = v
    if a.drop_ids: opt["id_columns"] = "drop"
    if a.drop_leaks: opt["leaks"] = "drop"
    return opt


def meaning(lab):
    if not lab: return ""
    return f"{lab['column']} = {lab['anomaly']} against " + ", ".join(f"{k} ({v:.0%})" for k, v in lab["normal"].items()) + (", ..." if lab["normal_values"] > len(lab["normal"]) else "")


def split_findings(c):
    """The problems of a benchmark's own split, in words."""
    say = [("test_normals_also_in_training", "test normals also occur in training"), ("test_anomalies_also_in_training", "test anomalies also occur in training"), ("anomalies_in_training", "training rows are anomalies"),
           ("anomalies_equal_to_a_normal", "test anomalies equal a normal row"), ("repeated_test_anomalies", "test anomalies are repeats")]
    return [f"{c[k]:,} {t}" for k, t in say if c[k]]


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f: f.write(text)


def names(files):
    """One name per file, unique also where upper and lower case do not count."""
    out, used = [], set()
    for f in files:
        n = next(q for q in (stem(f), os.path.basename(f), *(f"{os.path.basename(f)}_{i}" for i in range(2, len(files) + 2))) if q.casefold() not in used); used.add(n.casefold()); out.append(n)
    return out


def clash(files, ns, out, form):
    """The first input file that the output would overwrite, or None."""
    same = lambda q: os.path.normcase(os.path.realpath(q)); own = {same(f): f for f in files}
    new = [os.path.join(out, q) for q in ("index.html", "report.json", "summary.csv")] + [os.path.join(out, *q) for n in ns for q in ((f"{n}.{form}",), ("removed", n + ".csv"), ("reports", n + ".html"))]
    return next((own[same(q)] for q in new if same(q) in own), None)


def main(argv=None):
    for q in (sys.stdout, sys.stderr):                                       # a console that cannot show a letter must not stop the run
        if hasattr(q, "reconfigure"): q.reconfigure(errors="replace")
    p = parser(); a = p.parse_args(argv); opt = options(a, p)
    if not os.path.exists(a.data): p.error(f"not found: {a.data}")
    files = [a.data] if os.path.isfile(a.data) else [os.path.join(a.data, f) for f in sorted(os.listdir(a.data)) if ending(f) and os.path.isfile(os.path.join(a.data, f))]
    if not files: p.error(f"no supported file found ({', '.join(FORMATS)})")
    if a.test and len(files) > 1: p.error("--test goes with one data file, not with a folder")
    if a.group and a.time: p.error("--group and --time exclude each other")
    unknown = set(opt) - set(inspect.signature(normalize).parameters) - set(OPTIONS)
    if unknown: p.error(f"unknown option: {', '.join(sorted(unknown))}")
    ns = names(files); hit = clash(files + [a.test] * bool(a.test), ns, a.out, a.format) if a.out else None
    if hit: p.error(f"the output would overwrite the input file {hit}; choose another folder with --out")
    if a.out: os.makedirs(a.out, exist_ok=True)
    rows, tables, reports, written = [], {}, {}, []
    for f, name in zip(files, ns):
        try:
            t = read_table(f, a.label, a.anomaly, a.normal, [c for c in a.drop.split(",") if c], a.group, a.time, a.test); k = normalize_table(t, preset=a.preset, **opt); R = k.report
            if a.audit and t.is_train is not None: R["own_split"] = check_split(t.X[t.is_train], t.X[~t.is_train], t.y[~t.is_train], t.y[t.is_train])
        except Exception as e: R, k = {"verdict": "not processed", "reasons": [str(e) or type(e).__name__], "warnings": []}, None
        else:
            if len(files) > 1: tables[name] = t.X[:20000].copy()
            if a.out:
                if not a.audit and (k.usable or a.write_all): k.export(os.path.join(a.out, f"{name}.{a.format}")); written.append(f"{name}.{a.format}")
                os.makedirs(os.path.join(a.out, "removed"), exist_ok=True); k.removed_frame().to_csv(os.path.join(a.out, "removed", name + ".csv"), index=False)
                if not a.no_html: write(os.path.join(a.out, "reports", name + ".html"), html_report(k, name, removed=f"../removed/{quote(name)}.csv", back="../index.html"))
        reports[name] = R; print(f"{R['verdict']:14s}{name}" + "".join(f"\n              - {q}" for q in R["reasons"] + R["warnings"]), flush=True)
        if R.get("label"): print(f"              label: {meaning(R['label'])}", flush=True)
        if "own_split" in R: print("              its own split: " + ("; ".join(split_findings(R["own_split"])) or "no problem found"), flush=True)
        rows.append({"dataset": name, "verdict": R["verdict"], "reasons": "; ".join(R["reasons"]), "warnings": "; ".join(R["warnings"]), "label": meaning(R.get("label")),
                     **{f"{g}_{q}": v for g in ("source", "errors", "removed", "triviality", "diversity", "task", "own_split") for q, v in R.get(g, {}).items()}, "fingerprint": R.get("fingerprint", "")})
    pairs = same_data(tables) if len(tables) > 1 else []
    for x, z, s in pairs: print(f"SAME DATA     {x} and {z} share {s:.0%} of the smaller table's rows")
    known = {q[:2] for q in pairs}; similar = [q for q in same_columns(tables) if q[:2] not in known and q[1::-1] not in known] if len(tables) > 1 else []
    for x, z, s, n in similar: print(f"SIMILAR       {x} and {z}: {s:.0%} of {n} columns hold the same values; probably one source")
    if a.out:
        write(os.path.join(a.out, "report.json"), json.dumps({"adnorm": __version__, "same_data": pairs, "same_columns": similar, "written": written, "datasets": reports}, indent=1))
        with open(os.path.join(a.out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(dict.fromkeys(q for r in rows for q in r))); w.writeheader(); w.writerows(rows)
        if not a.no_html: write(os.path.join(a.out, "index.html"), html_index(reports, pairs, similar))
        for q in (f"{n}.{e}" for n in ns for e in ("npz", "csv", "parquet")):
            if q not in written and os.path.exists(os.path.join(a.out, q)): print(f"OLD FILE      {q} was not written by this run")
    n = sum(r["verdict"] == "usable" for r in rows); print(f"{n} of {len(rows)} usable" + (f"; report: {os.path.join(a.out, 'index.html')}" if a.out and not a.no_html else ""))
    return 0 if n == len(rows) or (a.audit and not any(r["verdict"] == "not processed" for r in rows)) else 1


if __name__ == "__main__":
    sys.exit(main())
