"""Read a labeled table from a file: .npz, .csv, .tsv, .parquet, .xlsx, .arff or .mat."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .values import GONE, SAFE, exact, numbers

TEXT = (".csv", ".tsv")
PACKED = ("", ".gz", ".bz2", ".xz", ".zip")
FORMATS = (".npz", *(t + p for t in TEXT for p in PACKED), ".parquet", ".xlsx", ".arff", ".mat")


@dataclass
class Table:
    """A labeled table. rows: where each row stood in the file, counted from 0 without the header and without blank lines (rows of a second file follow those of the first).
    notes: what the reader had to decide about a column. codes: the text values of a text column, in the order of their codes.
    is_train: rows of the training part, when the file or a second file says so. left_out: rows whose label was not asked for."""
    X: np.ndarray
    y: np.ndarray
    columns: list
    rows: np.ndarray
    is_train: np.ndarray | None = None
    groups: np.ndarray | None = None
    time: np.ndarray | None = None
    left_out: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    label: dict | None = None
    notes: list = field(default_factory=list)
    codes: dict = field(default_factory=dict)


def ending(path):
    """The supported ending of a file name, or None."""
    p = str(path).lower(); return max((e for e in FORMATS if p.endswith(e)), key=len, default=None)


def stem(path):
    n = os.path.basename(str(path)); e = ending(n); return n[:-len(e)] if e else n


def _need(package, what):
    raise ValueError(f"reading {what} needs the package '{package}': pip install {package}")


def _arrays(z, names):
    """(X, y, column names, is_train) from a dict of arrays: X and y, or train / test with train_labels / test_labels."""
    if any(hasattr(v, "toarray") for v in z.values()): z = {k: v.toarray() if hasattr(v, "toarray") else v for k, v in z.items()}
    if "X" in z and "y" in z: X, y, tr = np.asarray(z["X"]), np.asarray(z["y"]).ravel(), None
    elif all(k in z for k in ("train", "test", "train_labels", "test_labels")):
        a, b = np.asarray(z["train"]), np.asarray(z["test"]); u, w = np.asarray(z["train_labels"]).ravel(), np.asarray(z["test_labels"]).ravel()
        if len(a) != len(u) or len(b) != len(w): raise ValueError(f"{len(a)} training and {len(b)} test rows, but {len(u)} and {len(w)} labels")
        X, y = np.vstack([a, b]), np.concatenate([u, w]); tr = np.arange(len(X)) < len(a)
    else: raise ValueError(f"needs the arrays X and y, or train, test, train_labels and test_labels; found: {', '.join(sorted(z)[:12]) or 'none'}")
    if X.ndim != 2: raise ValueError("X must have two dimensions: rows and columns")
    if len(X) != len(y): raise ValueError(f"{len(X)} rows but {len(y)} labels")
    if y.dtype.kind == "f" and np.isnan(y).any(): raise ValueError(f"missing labels: {int(np.isnan(y).sum())} rows")
    if len(set(names)) < len(names): raise ValueError(f"two columns are called '{next(q for q in names if names.count(q) > 1)}'")
    return X, y, names if len(names) == X.shape[1] else [f"column {j}" for j in range(X.shape[1])], tr


def _npz(path):
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files if k in ("X", "y", "train", "test", "train_labels", "test_labels")}
        try: names = [str(q) for q in f["feature_names"].ravel()] if "feature_names" in f.files else []
        except ValueError: names = []                                        # names stored as Python objects are not loaded
    return _arrays(z, names)


def _mat(path):
    from scipy.io import loadmat
    try: z = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
    except NotImplementedError:                                              # MATLAB 7.3 files are HDF5, with rows and columns swapped
        try: import h5py
        except ImportError: _need("h5py", "a MATLAB 7.3 file")
        with h5py.File(path, "r") as f: z = {k: np.asarray(v).T for k, v in f.items() if isinstance(v, h5py.Dataset)}
    return _arrays(z, [])


def _text(path, sep):
    """A text table. Only an empty cell is missing; a column of long whole numbers with gaps keeps every digit."""
    import pandas as pd
    o = dict(sep=sep, low_memory=False, keep_default_na=False, na_values=[""], float_precision="round_trip")
    try: h = [str(c).strip() for c in pd.read_csv(path, sep=sep, header=None, nrows=1, dtype=str, keep_default_na=False).iloc[0]]
    except pd.errors.EmptyDataError: raise ValueError("the file is empty") from None
    two = [q for q in dict.fromkeys(h) if q and h.count(q) > 1]
    if two: raise ValueError(f"two columns are called '{two[0]}'")
    f = pd.read_csv(path, **o)
    if not isinstance(f.index, pd.RangeIndex): raise ValueError(f"the rows have more fields than the {len(h)} names in the first line; remove the separator at the end of each row or name every column")
    long = [c for c in f if f[c].dtype.kind == "f" and f[c].isna().any() and (f[c].abs() >= SAFE).any()]
    if long: f[long] = pd.read_csv(path, **o, usecols=long, dtype=str)[long]
    return f


def _frame(path):
    import pandas as pd
    e = ending(path)
    if e.startswith(TEXT):
        try: return _text(path, "\t" if e.startswith(".tsv") else ",")
        except UnicodeDecodeError: raise ValueError("the file is not stored as UTF-8 text; save it as UTF-8") from None
    if e == ".parquet":
        try: return pd.read_parquet(path)
        except ImportError: _need("pyarrow", "a .parquet file")
    if e == ".xlsx":
        try: f = pd.read_excel(path, sheet_name=None, keep_default_na=False, na_values=[""])
        except ImportError: _need("openpyxl", "an .xlsx file")
        full = [k for k, v in f.items() if len(v.columns)]
        if len(full) > 1: raise ValueError(f"the file has {len(full)} sheets with data ({', '.join(full[:5])}); keep one sheet per file")
        if not full: raise ValueError("the file is empty")
        return f[full[0]]
    from scipy.io import arff
    try: d, m = arff.loadarff(path)
    except NotImplementedError as x: raise ValueError(f"this .arff file uses a feature that scipy cannot read: {x}") from None
    f = pd.DataFrame(d)
    for c in f:                                                              # categories arrive as bytes, '?' means missing
        if f[c].dtype == object: f[c] = [None if v == b"?" else v.decode("utf-8", "replace") if isinstance(v, bytes) else v for v in f[c]]
    return f


def _word(v):
    """A label as text: 1, 1.0 and '1' are the same label, and spaces around it do not count."""
    t = str(v).strip(); a, _, b = t.partition("."); return a if b and not b.strip("0") and a.lstrip("+-").isdigit() else t


def _is(y, values):
    """Which labels equal one of the values? Numbers are compared as numbers when the whole column is numeric."""
    import pandas as pd
    num = pd.to_numeric(y, errors="coerce"); hit = np.zeros(len(y), bool); s = pd.Series([_word(q) for q in y], index=y.index, dtype=object)
    for v in values:
        want = pd.to_numeric(pd.Series([v]), errors="coerce")[0]; h = ((num == want) if num.notna().all() and want == want else (s == _word(v))).to_numpy(bool)
        if not h.any(): raise ValueError(f"no row has the label '{v}'; labels: {', '.join(map(str, s.value_counts().index[:8]))}")
        hit |= h
    return hit


def _read_as_missing(y, files, label, named):
    """Labels such as 'None' or 'NA' are read as missing. They count when the caller names them; otherwise the file is refused."""
    import pandas as pd
    if all(ending(f).startswith(TEXT) for f in files):
        s = pd.concat([pd.read_csv(f, sep="\t" if ending(f).startswith(".tsv") else ",", usecols=lambda c: str(c) == label, dtype=str, keep_default_na=False) for f in files], ignore_index=True)[label]
        if len(s) == len(y):
            t = sorted(set(s[y.isna()].str.strip()))
            if "" not in t and set(t) <= set(named): return y.astype(object).where(y.notna(), s)
            say = [q for q in t if q]
            raise ValueError(f"missing labels: {int(y.isna().sum())} rows" + (f" (read as missing: {', '.join(say)}; name such a value as anomaly or normal if it is a label)" if say else ""))
    raise ValueError(f"missing labels: {int(y.isna().sum())} rows")


def _list(v): return [] if v is None else [str(v)] if np.ndim(v) == 0 else [str(q) for q in v]


def _split_labels(y, anomaly, normal):
    a, n = _is(y, _list(anomaly)), _is(y, _list(normal))
    if normal is None: n = ~a
    elif anomaly is None: a = ~n
    if (a & n).any(): raise ValueError("a label value is named both normal and anomaly")
    return a, n


def read_table(path, label="label", anomaly=None, normal=None, drop=(), groups=None, time=None, test=None):
    """Read a file into a Table.

    label      the label column of a table file. .npz and .mat hold arrays and need none (see the README)
    anomaly    the label value, or a list of values, that mark an anomaly (1 when neither anomaly nor normal is given)
    normal     the label value, or a list of values, of the normals. Alone: every other row is an anomaly. With `anomaly`: rows
               with any other label are left out
    drop       columns to ignore
    groups, time   the column that names the subject or the time of a row; it is not a feature
    test       a second file with the test rows, when training and test data come separately
    """
    if ending(path) is None: raise ValueError(f"cannot read '{os.path.basename(str(path))}'; supported: {', '.join(e for e in FORMATS)}")
    if test is not None and ending(test) is None: raise ValueError(f"cannot read '{os.path.basename(str(test))}'; supported: {', '.join(e for e in FORMATS)}")
    default = anomaly is None and normal is None
    if default: anomaly = "1"
    import pandas as pd
    if ending(path) in (".npz", ".mat"):
        if groups or time: raise ValueError("a column for groups or time needs a table file such as .csv or .parquet")
        X, y, c, tr = (_npz if ending(path) == ".npz" else _mat)(path); plain = normal is None and _list(anomaly) == ["1"]
        for d in drop:
            if d not in c: raise ValueError(f"no drop column '{d}'; columns: {', '.join(c[:12])}")
        if test is not None:
            X2, y2, c2, tr2 = (_npz if ending(test) == ".npz" else _mat)(test)
            if tr is not None or tr2 is not None or X.shape[1] != X2.shape[1] or sorted(c) != sorted(c2): raise ValueError("the two files need X and y with the same columns")
            X2 = X2[:, [c2.index(q) for q in c]]; tr = np.arange(len(X) + len(X2)) < len(X); X, y = np.vstack([X, X2]), np.r_[y, y2]
        if plain:
            if not set(np.unique(y).tolist()) <= {0, 1}: raise ValueError(f"the labels must be 0 (normal) and 1 (anomaly), or named with anomaly and normal; found: {', '.join(map(str, np.unique(y)[:6]))}")
            a, n = y == 1, y == 0
        else: a, n = _split_labels(pd.Series(y), anomaly, normal)
        keep = a | n; J = [j for j, q in enumerate(c) if q not in set(drop)]; c = [c[j] for j in J]; X, notes = exact(X[keep][:, J], c)
        return Table(X, a[keep].astype(int), c, np.flatnonzero(keep), None if tr is None else tr[keep], left_out=np.flatnonzero(~keep), notes=notes)
    df = _frame(path); tr = None
    if test is not None:
        d2 = _frame(test); miss = set(map(str, df.columns)) ^ set(map(str, d2.columns))
        if miss: raise ValueError(f"the two files have different columns: {', '.join(sorted(miss)[:8])}")
        tr = np.arange(len(df) + len(d2)) < len(df); df = pd.concat([df, d2], ignore_index=True)
    df.columns = [str(c) for c in df.columns]
    if df.columns.duplicated().any(): raise ValueError(f"two columns are called '{df.columns[df.columns.duplicated()][0]}'")
    for what, c in [("label", label), *[("groups", groups)] * bool(groups), *[("time", time)] * bool(time), *[("drop", d) for d in drop]]:
        if c not in df: raise ValueError(f"no {what} column '{c}'; columns: {', '.join(df.columns[:12])}" + ("; the file seems to use ';' between the values, save it with commas" if len(df.columns) == 1 and ";" in df.columns[0] else ""))
    if label in (groups, time) or label in drop: raise ValueError(f"the label column '{label}' cannot also be dropped or name the subject or the time")
    if ending(path) not in (".parquet", ".arff"):                            # in a text file, a label, subject or time written as NA is missing
        for c in [q for q in (label, groups, time) if q and df[q].dtype.kind not in "biufM"]: df[c] = df[c].where(~df[c].astype(str).str.strip().str.lower().isin(GONE))
    y = df.pop(label)
    if y.isna().any(): y = _read_as_missing(y, [path] + ([test] if test is not None else []), label, _list(anomaly) + _list(normal))
    if default and {_word(q) for q in y.unique()} == {"1", "-1"}: raise ValueError("the labels are 1 and -1: in scikit-learn 1 is the normal class and -1 the anomaly, elsewhere it is the reverse; name the label value of an anomaly (anomaly='-1' in Python, --anomaly=-1 on the command line)")
    a, n = _split_labels(y, anomaly, normal); keep = a | n; v = y[n].map(_word).value_counts(normalize=True)
    says = {"column": label, "anomaly": ", ".join(_list(anomaly)) or f"not {', '.join(_list(normal))}", "normal": {k: round(float(q), 3) for k, q in v.head(5).items()}, "normal_values": int(len(v))}
    g, t = (df.pop(c)[keep].to_numpy() if c else None for c in (groups, time))
    df = df.drop(columns=[d for d in drop if d in df]); rows = np.flatnonzero(keep); df = df[keep]
    X, notes, codes = numbers(df)
    for c, q in codes.items():
        w = [x for x in q if x.lower() in GONE]
        if w and ending(path) not in (".parquet", ".arff"): notes.append(f"'{c}' holds the text {', '.join(repr(x) for x in w)}, kept as a value of its own; leave the cell empty if it means missing")
    return Table(X, a[keep].astype(int), list(df.columns), rows, None if tr is None else tr[keep], g, t, np.flatnonzero(~keep), says, notes, codes)


def load_table(path, label="label", anomaly=None, drop=(), **more):
    """(X, y, column names) of a file. Takes every option of read_table()."""
    t = read_table(path, label, anomaly, drop=drop, **more); return t.X, t.y, t.columns


def label_values(path, label="label", anomaly="1", top=5):
    """What the label of a table file says: the column, the value that marks an anomaly, and the most frequent other values with their
    share of the normals. For a person to judge whether the label names a real anomaly. None for files that hold arrays."""
    if ending(path) in (".npz", ".mat"): return None
    y = _frame(path)[label]; v = y[~_is(y, _list(anomaly))].astype(str).value_counts(normalize=True)
    return {"column": label, "anomaly": ", ".join(_list(anomaly)), "normal": {k: round(float(q), 3) for k, q in v.head(top).items()}, "normal_values": int(len(v))}


def normalize_table(t, **options):
    """normalize() for a Table: row numbers refer to the file, and rows with other labels are listed as removed."""
    from .core import normalize
    k = normalize(t.X, t.y, columns=t.columns, groups=t.groups, time=t.time, **options)
    for a in ("rows_train", "rows_val", "rows_test", "removed_rows"): setattr(k, a, t.rows[getattr(k, a)])
    m = k.removed_same_as >= 0; k.removed_same_as[m] = t.rows[k.removed_same_as[m]]; n = len(t.left_out)
    k.removed_rows, k.removed_reason, k.removed_same_as = np.r_[k.removed_rows, t.left_out], np.r_[k.removed_reason.astype("U20"), np.full(n, "other_label", "U20")], np.r_[k.removed_same_as, np.full(n, -1)]
    k.report["columns"], k.report["label"], k.report["removed"]["other_labels"] = t.columns, t.label, n; k.report["warnings"] = t.notes + k.report["warnings"]
    k.report["codes"] = {c: v if len(v) <= 1000 else f"{len(v)} values, not listed" for c, v in t.codes.items()}
    return k
