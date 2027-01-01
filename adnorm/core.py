"""normalize: from a raw labeled table to a checked anomaly-detection task, before any method is measured."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from .flags import anomaly_diversity, id_columns, leak_columns, subject_columns
from .rules import EasyRule, cap_copies, first_rows, group_split, grouped_split, largest_share, marker_share, one_feature_auc, row_ids, time_split, useless_columns
from .values import subjects, times, to_array

__version__ = "0.6.3"
VERDICTS = ("usable", "too trivial", "too small", "broken")
# why a row is not in the task: reason -> (label of the row, meaning)
REASONS = {
    "copied_normal": (0, "copy of another normal row"),
    "normal_over_limit": (0, "left out at random because of max_normals"),
    "label_conflict": (1, "anomaly identical to a normal row"),
    "repeated_anomaly": (1, "copy of another anomaly"),
    "subject_in_training": (1, "anomaly of a subject whose normal rows are in training or validation"),
    "before_test_period": (1, "anomaly from before the test period"),
    "easy_anomaly": (1, "caught by a simple rarity rule"),
    "easy_normal": (0, "flagged by the same rarity rule (easy='drop-both')"),
    "over_rate_cap": (1, "left out at random because of max_rate"),
    "other_label": (-1, "its label is neither named normal nor named anomaly"),
}


@dataclass
class Task:
    """Train and validation hold normals only; the test part holds normals (0) and anomalies (1). rows_*: where each row stood in the
    input, counted from 0. removed_*: every row that is not in the task, its reason, and the row it equals (-1: none)."""
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    report: dict = field(default_factory=dict)
    rows_train: np.ndarray | None = None
    rows_val: np.ndarray | None = None
    rows_test: np.ndarray | None = None
    removed_rows: np.ndarray | None = None
    removed_reason: np.ndarray | None = None
    removed_same_as: np.ndarray | None = None

    @property
    def verdict(self): return self.report["verdict"]

    @property
    def usable(self): return self.verdict == "usable"

    @property
    def test_normals(self): return self.X_test[self.y_test == 0]

    @property
    def test_anomalies(self): return self.X_test[self.y_test == 1]

    def fingerprint(self):
        h = hashlib.sha256()                                                 # labels as int64: with NumPy 1 on Windows an int has 32 bits
        for a in (self.X_train, self.X_val, self.X_test, np.asarray(self.y_test, np.int64)): h.update(str(a.shape).encode()); h.update(np.ascontiguousarray(a))
        return h.hexdigest()

    def save(self, path):
        np.savez_compressed(path, X_train=self.X_train, X_val=self.X_val, X_test=self.X_test, y_test=self.y_test, report=json.dumps(self.report),
                            **{k: getattr(self, k) for k in ROWS if getattr(self, k) is not None})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z: return cls(z["X_train"], z["X_val"], z["X_test"], z["y_test"], json.loads(str(z["report"])), **{k: z[k] for k in ROWS if k in z.files})

    def to_frame(self):
        """One table with all kept rows: the features, `part` (train, validation, test), `label` (0, 1) and `source_row`."""
        import pandas as pd
        P = [self.X_train, self.X_val, self.X_test]; f = pd.DataFrame(np.vstack(P), columns=self.report.get("features") or [f"column {j}" for j in range(P[0].shape[1])])
        add = {"part": np.repeat(["train", "validation", "test"], [len(p) for p in P]), "label": np.r_[np.zeros(len(P[0]) + len(P[1]), int), self.y_test]}
        if self.rows_train is not None: add["source_row"] = np.r_[self.rows_train, self.rows_val, self.rows_test]
        for k, v in add.items(): f[k if k not in f else f"adnorm_{k}"] = v
        return f

    def removed_frame(self):
        """Every row that is not in the task: its place in the input, its label, the reason, and the row it equals."""
        import pandas as pd
        if self.removed_rows is None: raise ValueError("this task was saved by a version before 0.5.0, which did not list the removed rows")
        same = pd.array(self.removed_same_as, dtype="Int64"); same[self.removed_same_as < 0] = pd.NA
        return pd.DataFrame({"source_row": self.removed_rows, "label": [{0: "normal", 1: "anomaly"}.get(REASONS[r][0], "") for r in self.removed_reason], "reason": self.removed_reason,
                             "meaning": [REASONS[r][1] for r in self.removed_reason], "same_as_row": same}).sort_values("source_row", ignore_index=True)

    def export(self, path):
        """Write the task by the ending of the name: .npz (for Task.load), .csv, .csv.gz or .parquet (one table, see to_frame)."""
        p = str(path).lower()
        if p.endswith(".npz"): self.save(path)
        elif p.endswith((".csv", ".csv.gz")): self.to_frame().to_csv(path, index=False)
        elif p.endswith(".parquet"): self.to_frame().to_parquet(path, index=False)
        else: raise ValueError("export to .npz, .csv, .csv.gz or .parquet")


ROWS = ("rows_train", "rows_val", "rows_test", "removed_rows", "removed_reason", "removed_same_as")


def verify(task, max_rate=0.5, match="exact"):
    """Check a finished task from its arrays alone. Returns the broken guarantees; an empty list means that all hold."""
    P = [task.X_train, task.X_val, task.test_normals, task.test_anomalies]; bad = []
    if not all(np.isfinite(p).all() for p in P): bad.append("missing or infinite values")
    tr, va, te, an = (set(i.tolist()) for i in row_ids(*P, match=match))
    if (tr & va) or (tr & te) or (va & te): bad.append("a normal row occurs in two parts")
    if an & (tr | va | te): bad.append("an anomaly equals a normal row")
    if len(an) < len(P[3]): bad.append("repeated anomalies")
    if len(P[3]) > max_rate * (len(P[3]) + len(P[2])) + 1e-9: bad.append("anomaly rate above the cap")
    return bad


# the options of normalize() and their defaults
OPTIONS = dict(match="exact", missing="median", drop_columns=True, normal_copies="collapse", max_row_share=0.01, easy="drop", easy_fpr=0.05, max_easy=0.9,
               max_one_feature_auc=0.95, max_normals=6000, max_rate=0.5, min_normals=800, min_anomalies=100, seed=0, cap_seed=1, conflicts_in="source",
               id_columns="warn", leaks="warn", diversity=True)

PRESETS = {
    "default": {},
    # the released ADReal benchmark, bit for bit: float32 identity, copies of normals kept, conflicts checked after subsampling
    "adreal": dict(match="adreal", normal_copies="keep", missing="zero", drop_columns=False, conflicts_in="sample", max_one_feature_auc=None),
}


def _key(v, columns, X, what):
    """groups= or time=: one value per row, or the name of a column. Returns (values, position of the column or None)."""
    if isinstance(v, str):
        if columns is None or v not in columns: raise ValueError(f"{what}: no column '{v}'")
        j = list(columns).index(v); return (X.iloc[:, j].to_numpy() if hasattr(X, "iloc") else np.asarray(X)[:, j]), j
    v = np.asarray(v).ravel()
    if len(v) != len(X): raise ValueError(f"{what} needs one value per row")
    return v, None


def _without(X, j):
    """X with column j set to zero: the column that only names the subject or the time."""
    if j is None: return X
    X = X.copy()
    if hasattr(X, "columns"): X.isetitem(j, 0.0)
    else: X[:, j] = 0
    return X


def normalize(X, y, preset="default", columns=None, groups=None, time=None, **options):
    """Clean, split and judge one dataset. Returns a Task; `task.verdict` says whether to use it, `task.report` why.

    X: numeric table. y: 0 = normal, 1 = anomaly. columns: names of the columns, used only for warnings and for id_columns.
    groups           split by subject: one value per row (a customer, a patient), or the name of a column. All rows of a subject land in one
                     part; anomalies of a subject that is in training or validation are left out. A column named here is not a feature
    time             split by time: one value per row (numbers or dates), or the name of a column. The earliest normals train, the latest test;
                     anomalies from before the test period are left out. A column named here is not a feature
    match            'exact' (default) or 'adreal' (float32, six decimals): when two rows count as identical
    missing          'median' (default), 'zero' or 'error': NaN and infinity
    drop_columns     True: drop constant columns and exact copies of a column
    id_columns       'warn' (default): name the columns that look like identifiers; 'drop': also remove them, before rows are compared
    leaks            'warn' (default): name columns that give the label away, because each of their values belongs to one subject with one
                     label, or because two of them together compute it; 'drop': also remove them, before rows are compared; 'ignore'
    diversity        True: describe how varied the remaining anomalies are (report only)
    normal_copies    'collapse' (default): one row per distinct normal; 'cap': no row above max_row_share; 'keep'
    easy             'drop' (default): remove anomalies that a simple rarity rule flags; 'drop-both': the same rule also
                     removes held-out normals (two-stage setting); 'keep': only report them
    easy_fpr         0.05: share of held-out normals the rarity rule may flag, per space
    max_easy         0.9: 'too trivial' when at least this share of the anomalies is easy
    max_one_feature_auc  0.95: 'too trivial' when one column, or one axis after a PCA rotation, still separates the
                     remaining test set this well (None: off)
    max_normals      6000 (None: all); max_rate 0.5: cap on the test anomaly rate
    min_normals      800 held-out normals and min_anomalies 100 test anomalies, otherwise 'too small'
    seed             split and subsampling of normals; cap_seed: subsampling of anomalies
    """
    o = dict(OPTIONS)
    if preset not in PRESETS: raise ValueError(f"preset must be one of {sorted(PRESETS)}")
    o.update(PRESETS[preset]); unknown = set(options) - set(o)
    if unknown: raise TypeError(f"unknown option: {', '.join(sorted(unknown))}")
    o.update(options)
    for k, v in dict(match=("exact", "adreal"), missing=("median", "zero", "error"), normal_copies=("collapse", "cap", "keep"), easy=("drop", "drop-both", "keep"),
                     conflicts_in=("source", "sample"), id_columns=("warn", "drop"), leaks=("warn", "drop", "ignore")).items():
        if o[k] not in v: raise ValueError(f"{k} must be one of {v}")
    if columns is None and hasattr(X, "columns"): columns = list(X.columns)
    if groups is not None and time is not None: raise ValueError("split by groups or by time, not both")
    kind = "group" if groups is not None else "time" if time is not None else "random"; key = own = None
    if kind != "random":
        if o["normal_copies"] != "collapse": raise ValueError("a split by groups or time needs normal_copies='collapse'")
        key, own = _key(groups if kind == "group" else time, columns, X, "groups" if kind == "group" else "time")
        import pandas as pd
        if pd.isna(key).any(): raise ValueError(f"missing values in {'groups' if kind == 'group' else 'time'}")
        key = pd.factorize(subjects(key))[0] if kind == "group" else times(key)
        X = _without(X, own)
    X, notes = to_array(X); y = np.asarray(y).ravel()
    if X.ndim != 2 or len(X) != len(y): raise ValueError("X must be a table with one label per row")
    if columns is not None and len(columns) != X.shape[1]: raise ValueError("columns must name every column of X")
    if not set(np.unique(y).tolist()) <= {0, 1}: raise ValueError("labels must be 0 (normal) and 1 (anomaly)")
    if not 0 < o["max_rate"] <= 1: raise ValueError("max_rate must lie above 0 and at most 1")
    y = y.astype(int); rem, warn, trivial, small = {}, notes, [], []
    src = {"rows": len(X), "features": X.shape[1], "normals": int((y == 0).sum()), "anomalies": int((y == 1).sum())}
    if min(src["normals"], src["anomalies"]) == 0: raise ValueError("the data needs both normals and anomalies")

    # 1. values and columns
    fin = np.isfinite(X); src["missing_values"] = int(fin.size - fin.sum())
    if src["missing_values"]:
        if o["missing"] == "error": raise ValueError(f"{src['missing_values']} missing or infinite values")
        if o["missing"] == "zero": X = np.nan_to_num(X)                          # as in ADReal: infinity becomes the largest float
        else:
            X = np.where(fin, X, np.nan)
            for j in np.flatnonzero(~fin.all(axis=0)): c = X[:, j]; c[np.isnan(c)] = np.nanmedian(c) if fin[:, j].any() else 0.0
    del fin
    cname = (lambda j: f"column {j}") if columns is None else (lambda j: f"'{columns[j]}'"); ids_ = id_columns(X, columns); subj = subject_columns(*_distinct(X, y), ids_)
    if src["anomalies"] > src["normals"]: warn.append(f"more anomalies ({src['anomalies']}) than normals ({src['normals']}): check that the label is read the right way round")
    dropped = ids_ if o["id_columns"] == "drop" else []
    if ids_: warn.append(f"{', '.join(map(cname, ids_[:8]))}{' and others' if len(ids_) > 8 else ''} {'looks like an identifier' if len(ids_) == 1 else 'look like identifiers'}" + (" and was removed" if len(ids_) == 1 else " and were removed") * bool(dropped))
    for j, a, b in subj: warn.append(f"rows with the same value of {cname(j)} mostly carry one label ({a:.0%}, by chance {b:.0%}): records of one subject can land in training and test")
    ent, pairs, leaky = leak_columns(*_distinct(X, y, ids_)) if o["leaks"] != "ignore" else ([], [], []); gone = " (removed)" if o["leaks"] == "drop" else ""; named = {j for j, _, _ in subj}
    leaky = sorted({*leaky, *named}) if o["leaks"] == "drop" else []; dropped_leaks = leaky
    for j, a, b in ent:
        if j not in named: warn.append(f"rows with the same value of {cname(j)} carry one label ({a:.0%}, by chance {b:.0%}): the value names the subject behind the row{gone}")
    for i, j, op, a in pairs: warn.append(f"the {op} of {cname(i)} and {cname(j)} gives the label away (AUC {a:.3f}): the label may be computed from them" + (f" ({cname(i if i in leaky else j)} removed)" if gone else ""))
    const, cop = useless_columns(X) if o["drop_columns"] else ([], []); const = [j for j in const if j != own]
    rem["constant_columns"], rem["copied_columns"] = const, cop
    out = sorted({*const, *cop, *dropped, *dropped_leaks, *([own] if own is not None else [])}); rem["split_column"] = [own] if own is not None else []; rem["id_columns"], rem["leak_columns"] = dropped, dropped_leaks
    if len(out) == X.shape[1]: raise ValueError("no column is left" if dropped or dropped_leaks else "every column is constant")
    if out: X = np.delete(X, out, axis=1)

    # 2. label conflicts, 3. repeated anomalies, 4. copies of normals and size
    pn, pa = np.flatnonzero(y == 0), np.flatnonzero(y == 1); ids = row_ids(X, match=o["match"])[0]; idn, ida = ids[pn], ids[pa]   # positions first: only kept rows are copied
    err = error_shares(idn, ida, o["max_normals"], o["seed"])
    src["copied_normal_rows"] = int(len(idn) - len(np.unique(idn))); src["largest_normal_row_share"] = round(largest_share(idn), 4)
    k = {"collapse": lambda: first_rows(idn), "cap": lambda: cap_copies(idn, o["max_row_share"]), "keep": lambda: np.arange(len(idn))}[o["normal_copies"]]()
    if kind == "time": q = np.argsort(key[pn], kind="stable"); k = np.sort(q[first_rows(idn[q])])                        # keep the earliest copy
    gone_, rep = [], np.full(int(ids.max()) + 1, -1)

    def out_(reason, rows, same=None): gone_.append((np.asarray(rows, int), reason, np.full(len(rows), -1) if same is None else same))
    rep[idn[k][::-1]] = pn[k][::-1]; c = np.setdiff1d(np.arange(len(idn)), k); out_("copied_normal", pn[c], rep[idn[c]])
    rem["copied_normals"] = len(idn) - len(k); alln = np.unique(idn); r = np.random.default_rng(o["seed"])
    rem["normals_over_limit"] = max(0, len(k) - o["max_normals"]) if o["max_normals"] else 0
    if o["max_normals"] and len(k) > o["max_normals"]: a_ = k; k = k[r.choice(len(k), o["max_normals"], replace=False)]; out_("normal_over_limit", pn[np.setdiff1d(a_, k)])
    pn, idn = pn[k], idn[k]
    ok = ~np.isin(ida, alln if o["conflicts_in"] == "source" else idn); rem["label_conflicts"] = int((~ok).sum()); out_("label_conflict", pa[~ok], rep[ida[~ok]]); pa, ida = pa[ok], ida[ok]
    k = first_rows(ida) if len(ida) else np.arange(0)
    if kind == "time" and len(ida): q = np.argsort(key[pa], kind="stable")[::-1]; k = np.sort(q[first_rows(ida[q])])      # keep the latest copy
    rep[ida[k]] = pa[k]; c = np.setdiff1d(np.arange(len(ida)), k); out_("repeated_anomaly", pa[c], rep[ida[c]])
    rem["repeated_anomalies"] = len(ida) - len(k); ra = pa[k]; Xn = X[pn]
    if len(np.unique(idn)) < 10: raise ValueError("fewer than 10 distinct normal rows")

    # 5. split
    if kind == "random": p = grouped_split(Xn, idn, seed=o["seed"])
    else:
        p, m = group_split(key[pn], key[ra], o["seed"]) if kind == "group" else time_split(key[pn], key[ra]); why = "subject_in_training" if kind == "group" else "before_test_period"
        rem[why] = int((~m).sum()); out_(why, ra[~m]); ra = ra[m]
    Xa = X[ra]; del X; rtr, rval, rtn = (pn[i] for i in p); Xtr, Xval, Xtn = (Xn[i] for i in p); idp = [idn[i] for i in p]
    if len(Xtr) < 2 or len(Xval) + len(Xtn) < 2: raise ValueError("too few distinct normals to split")

    # 6. triviality
    tri = {"marker_share": round(marker_share(Xn, Xa), 4)}; prof = None
    if len(Xa):
        if np.abs(Xtr).max(initial=0) > 1e150: raise ValueError("the training normals hold infinite or extremely large values that missing='zero' keeps; use missing='median' or replace them first")
        rule = EasyRule(Xtr, np.vstack([Xval, Xtn]), o["easy_fpr"], constants=o["match"] == "exact"); s = rule.score(Xa); m = rule.flag(s); tri["easy_share"] = round(float(m.mean()), 4); prof = _rarity(rule, s)
        lo, hi = (float(rule.flag(s, o["easy_fpr"] * f).mean()) for f in (0.5, 2)); tri["easy_share_at_half_and_double_cutoff"] = [round(lo, 4), round(hi, 4)]
        if rule.blind: warn.append("the rarity rule cannot flag anything here (small or discrete data); easy anomalies are not measured")
        if hi - lo > 0.5: warn.append(f"the easy share depends on the cutoff: {lo:.0%} at half, {hi:.0%} at double")
        if m.mean() >= o["max_easy"]: trivial.append(f"{m.mean():.0%} of the anomalies are caught by a simple rarity rule")
        if o["easy"] != "keep": rem["easy_anomalies"] = int(m.sum()); out_("easy_anomaly", ra[m]); Xa, ra = Xa[~m], ra[~m]
        if o["easy"] == "drop-both":
            mh = rule.flag(rule.held); rem["easy_normals"] = int(mh.sum()); nv = len(Xval); out_("easy_normal", np.r_[rval, rtn][mh]); rval, rtn = rval[~mh[:nv]], rtn[~mh[nv:]]
            Xval, Xtn, idp[1], idp[2] = Xval[~mh[:nv]], Xtn[~mh[nv:]], idp[1][~mh[:nv]], idp[2][~mh[nv:]]

    # 7. anomaly rate
    cap = int(len(Xtn) * o["max_rate"] / (1 - o["max_rate"])) if o["max_rate"] < 1 else len(Xa); rem["by_rate_cap"] = max(0, len(Xa) - cap)
    if len(Xa) > cap: c = np.random.default_rng(o["cap_seed"]).choice(len(Xa), cap, replace=False); out_("over_rate_cap", np.delete(ra, c)); Xa, ra = Xa[c], ra[c]
    auc, j = one_feature_auc(np.vstack([Xval, Xtn]), Xa); keep = [c for c in range(src["features"]) if c not in set(out)]
    tri["one_feature_auc"] = None if np.isnan(auc) else round(auc, 4); tri["best_feature"] = keep[j] if j >= 0 else None
    if len(Xa) and rule.proj:                                            # the same check on the axes of the PCA rotation
        ax, a = one_feature_auc(rule.proj(np.vstack([Xval, Xtn])), rule.proj(Xa)); tri["one_axis_auc"] = None if np.isnan(ax) else round(ax, 4)
        if o["max_one_feature_auc"] and ax >= o["max_one_feature_auc"]: trivial.append(f"principal component {a} alone separates the remaining anomalies (AUC {ax:.2f})")
    if o["max_one_feature_auc"] and auc >= o["max_one_feature_auc"]: trivial.append(f"{cname(keep[j]) if columns is None else 'column ' + cname(keep[j])} alone separates the remaining anomalies (AUC {auc:.2f})")

    div = anomaly_diversity(Xtr, Xa) if o["diversity"] else {"spread": None, "groups": None}
    if div["spread"] is not None and div["spread"] < 0.5: warn.append(f"the anomalies form one tight cluster (spread {div['spread']:.2f} of that of the normals): results speak for one kind of anomaly")

    # 8. verdict
    if len(Xval) + len(Xtn) < o["min_normals"]: small.append(f"{len(Xval) + len(Xtn)} held-out normals (needs {o['min_normals']})")
    if len(Xa) < o["min_anomalies"]: small.append(f"{len(Xa)} test anomalies (needs {o['min_anomalies']})")
    for n, i in zip(("training", "validation", "test"), idp):
        if largest_share(i) > max(0.05, 1.5 / max(len(i), 1)): warn.append(f"one row makes up {largest_share(i):.0%} of the {n} normals")
    if rem["label_conflicts"] >= 0.5 * src["anomalies"]: warn.append(f"{rem['label_conflicts'] / src['anomalies']:.0%} of the anomalies equal a normal row: these columns cannot tell the classes apart")
    if tri["marker_share"] >= 0.5: warn.append(f"{tri['marker_share']:.0%} of the anomalies carry a category value that no normal has")
    if o["match"] == "exact":                                            # many models and files use float32: do different rows stay different?
        with np.errstate(over="ignore"): a, b, c, d = row_ids(*(np.asarray(q, np.float32) for q in (Xtr, Xval, Xtn, Xa)))
        n32, m32 = int(np.isin(d, np.r_[a, b, c]).sum()), int(np.isin(b, a).sum() + np.isin(c, np.r_[a, b]).sum()) if o["normal_copies"] == "collapse" else 0
        if n32 or m32: warn.append(f"stored as float32, {n32} anomalies would equal a normal row and {m32} validation or test normals a row of an earlier part; shift or scale the long numbers first")
    task = Task(Xtr, Xval, np.vstack([Xtn, Xa]), np.r_[np.zeros(len(Xtn), np.int64), np.ones(len(Xa), np.int64)], {}, rtr, rval, np.r_[rtn, ra],
                np.concatenate([q[0] for q in gone_]), np.repeat([q[1] for q in gone_], [len(q[0]) for q in gone_]), np.concatenate([q[2] for q in gone_]))
    broken = verify(task, o["max_rate"], o["match"])
    if len(np.unique(np.r_[rtr, rval, task.rows_test, task.removed_rows])) != src["rows"] or len(rtr) + len(rval) + len(task.rows_test) + len(task.removed_rows) != src["rows"]: broken.append("the list of rows does not add up")
    if kind == "group" and {*key[rtr]} & {*key[rval]} | ({*key[rtr]} | {*key[rval]}) & {*key[task.rows_test]}: broken.append("a subject occurs in two parts")
    if kind == "time" and not key[rtr].max() < key[rval].min() <= key[rval].max() < key[task.rows_test].min(): broken.append("the parts overlap in time")
    verdict = "broken" if broken else "too trivial" if trivial else "too small" if small else "usable"
    task.report = {"verdict": verdict, "reasons": broken + trivial + small, "warnings": warn, "source": src, "errors": err, "removed": rem, "triviality": tri, "diversity": div,
                   "identifiers": {"columns": ids_, "one_label_per_value": [j for j, _, _ in subj]},
                   "leaks": {"one_label_columns": [j for j, _, _ in ent], "pairs": [list(q) for q in pairs]},
                   "task": {"train": len(Xtr), "validation": len(Xval), "test_normals": len(Xtn), "test_anomalies": len(Xa), "features": Xtr.shape[1]},
                   "features": [f"column {j}" if columns is None else str(columns[j]) for j in keep], "split": {"by": kind, **({"subjects": int(len(np.unique(key)))} if kind == "group" else {})}, "rarity": prof,
                   "options": {"preset": preset, **o}, "adnorm": __version__, "fingerprint": task.fingerprint()}
    return task


def error_shares(normals, anomalies, max_normals=6000, seed=0):
    """Shares of wrong rows in the data as it came, from the row ids of both classes. `leak`: test normals with an exact copy in training after a
    plain random 60/20/20 split of at most `max_normals` normals; `conflict`: anomalies identical to a normal row; `repeat`: anomalies that
    repeat another anomaly; `share`: the largest of the three."""
    p = normals[np.random.default_rng(seed).permutation(len(normals))[:max_normals or None]]; t, v = int(0.6 * len(p)), int(0.8 * len(p))
    e = {"leak": np.isin(p[v:], p[:t]).mean(), "conflict": np.isin(anomalies, normals).mean(), "repeat": 1 - len(np.unique(anomalies)) / len(anomalies)}
    e = {k: float(q) for k, q in e.items()}; return {"share": round(max(e.values()), 4), **{k: round(q, 4) for k, q in e.items()}}


def _rarity(rule, s, top=4.0, bins=32):
    """How rare the rows are, in units of the cutoff (above 1: easy): histograms of the held-out normals and of the anomalies."""
    q = [max(float(np.quantile(h, 1 - rule.fpr)), 1e-12) for h in rule.held]; e = np.linspace(0, top, bins + 1)
    n, a = (np.minimum(np.maximum.reduce([v / c for v, c in zip(x, q)]), top) for x in (rule.held, s))
    h = lambda v: np.histogram(-v, -e[::-1])[0][::-1].tolist()               # a row exactly at the cutoff is not easy: it belongs to the bin below
    return {"edges": [round(float(v), 4) for v in e], "normals": h(n), "anomalies": h(a), "measured": not rule.blind}


def _distinct(X, y, without=()):
    """One row for every different pair of row and label, so that plain copies do not look like repeated subjects. `without`: columns that do
    not count as a difference (row numbers); they stay in the result."""
    Z = np.delete(X, list(without), axis=1) if 0 < len(without) < X.shape[1] else X
    k = first_rows(row_ids(Z)[0] * 2 + y)
    return (X, y) if len(k) == len(X) else (X[k], y[k])


def audit(X, y, is_train=None, **options):
    """What would normalize() do? Returns its report and changes nothing. With `is_train` (True for the training rows of a benchmark's own
    split) the report also says under "own_split" what is wrong with that split. Takes every option of normalize()."""
    R = normalize(X, y, **options).report
    if is_train is not None:
        m = np.asarray(is_train, bool).ravel(); y = np.asarray(y).ravel(); c = options.get("columns"); c = list(X.columns) if c is None and hasattr(X, "columns") else c
        for q in ("groups", "time"):
            if isinstance(options.get(q), str): X = _without(X, list(c).index(options[q]))
        X = to_array(X)[0]; R["own_split"] = check_split(X[m], X[~m], y[~m], y[m])
    return R


def _filled(X):
    """Missing values as the column median, as in normalize()."""
    m = np.isnan(X)
    if not m.any(): return X
    X = X.copy()
    for j in np.flatnonzero(m.any(0)): X[m[:, j], j] = 0.0 if m[:, j].all() else np.median(X[~m[:, j], j])
    return X


def check_split(X_train, X_test, y_test, y_train=None):
    """Audit a benchmark's own split without changing it: counts of leaked rows, conflicts, repeats and dominant rows."""
    n = len(X_train)
    if hasattr(X_train, "columns") and hasattr(X_test, "columns"):
        import pandas as pd
        if list(X_train.columns) != list(X_test.columns): raise ValueError("training and test data have different columns")
        X = pd.concat([X_train, X_test], ignore_index=True)
    else: X = np.concatenate([np.asarray(X_train), np.asarray(X_test)])
    X = to_array(X)[0]; X_train, X_test = X[:n], X[n:]; y_test = np.asarray(y_test).ravel(); y_train = np.zeros(n, int) if y_train is None else np.asarray(y_train).ravel()
    if len(y_test) != len(X_test) or len(y_train) != n: raise ValueError("one label per row is needed")
    for v in (y_test, y_train):
        if not set(np.unique(v).tolist()) <= {0, 1}: raise ValueError("the labels must be 0 (normal) and 1 (anomaly)")
    y_test, y_train = y_test.astype(int), y_train.astype(int)
    a, b = row_ids(X_train, X_test); n, an = b[y_test == 0], b[y_test == 1]; normals = np.r_[a[y_train == 0], n]
    return {"test_normals": len(n), "test_anomalies": len(an), "anomalies_in_training": int((y_train == 1).sum()),
            "test_normals_also_in_training": int(np.isin(n, a).sum()), "test_anomalies_also_in_training": int(np.isin(an, a).sum()),
            "anomalies_equal_to_a_normal": int(np.isin(an, normals).sum()), "repeated_test_anomalies": len(an) - len(np.unique(an)),
            "largest_row_share_train": round(largest_share(a), 4), "largest_row_share_test_normals": round(largest_share(n), 4),
            "one_feature_auc": None if np.isnan(auc := one_feature_auc(*(lambda Z: (Z[y_test == 0], Z[y_test == 1]))(_filled(X_test)))[0]) else round(auc, 4)}
