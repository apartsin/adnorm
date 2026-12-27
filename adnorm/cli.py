"""adnorm DATA_OR_FOLDER --out DIR : normalize one table or every .npz/.csv in a folder."""
import argparse
import csv
import json
import os
import sys

from .core import PRESETS, __version__, normalize
from .io import load_table
from .rules import same_data


def main(argv=None):
    p = argparse.ArgumentParser(prog="adnorm", description="Normalize anomaly-detection datasets: remove duplicates, label conflicts, leakage and trivial "
                                "anomalies, and say which datasets are fit for conclusions.")
    p.add_argument("data", help=".npz or .csv file, or a folder of them"); p.add_argument("--out", help="folder for tasks and reports; without it nothing is written")
    p.add_argument("--label", default="label", help="label column of a .csv (default: label)"); p.add_argument("--anomaly", default="1", help="label value of an anomaly (default: 1)")
    p.add_argument("--drop", default="", help="comma-separated .csv columns to ignore, for example row ids"); p.add_argument("--preset", default="default", choices=sorted(PRESETS))
    p.add_argument("--set", action="append", default=[], metavar="OPTION=VALUE", help="any option of normalize(), for example --set easy=keep")
    p.add_argument("--write-all", action="store_true", help="also write tasks that are not usable"); p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args(argv); opt = {}
    for s in a.set:
        k, _, v = s.partition("=")
        try: opt[k] = json.loads(v.replace("None", "null").replace("True", "true").replace("False", "false"))
        except ValueError: opt[k] = v
    if not os.path.exists(a.data): p.error(f"not found: {a.data}")
    files = [a.data] if os.path.isfile(a.data) else [os.path.join(a.data, f) for f in sorted(os.listdir(a.data)) if f.endswith((".npz", ".csv"))]
    if not files: p.error("no .npz or .csv file found")
    if a.out: os.makedirs(a.out, exist_ok=True)
    rows, tables, reports = [], {}, {}
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        if name in reports: name = os.path.basename(f)
        try:
            X, y, cols = load_table(f, a.label, a.anomaly, [c for c in a.drop.split(",") if c]); t = normalize(X, y, preset=a.preset, **opt); R = t.report; R["columns"] = cols
        except TypeError as e: p.error(str(e))
        except Exception as e: R, t = {"verdict": "not processed", "reasons": [str(e) or type(e).__name__], "warnings": []}, None
        else:
            if len(files) > 1: tables[name] = X[:20000].copy()
            if a.out and (t.usable or a.write_all): t.save(os.path.join(a.out, name + ".npz"))
        reports[name] = R; print(f"{R['verdict']:14s}{name}" + "".join(f"\n              - {q}" for q in R["reasons"] + R["warnings"]), flush=True)
        rows.append({"dataset": name, "verdict": R["verdict"], "reasons": "; ".join(R["reasons"]), "warnings": "; ".join(R["warnings"]),
                     **{f"{g}_{k}": v for g in ("source", "removed", "triviality", "task") for k, v in R.get(g, {}).items()}, "fingerprint": R.get("fingerprint", "")})
    pairs = same_data(tables) if len(tables) > 1 else []
    for x, z, s in pairs: print(f"SAME DATA     {x} and {z} share {s:.0%} of the smaller table's rows")
    if a.out:
        json.dump({"adnorm": __version__, "same_data": pairs, "datasets": reports}, open(os.path.join(a.out, "report.json"), "w", encoding="utf-8"), indent=1)
        with open(os.path.join(a.out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
    n = sum(r["verdict"] == "usable" for r in rows); print(f"{n} of {len(rows)} usable")
    return 0 if n == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
