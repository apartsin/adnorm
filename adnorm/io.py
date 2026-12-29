"""Read a labeled table from a file: .npz, .csv, .tsv, .parquet, .xlsx, .arff or .mat."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

TEXT = (".csv", ".tsv")
PACKED = ("", ".gz", ".bz2", ".xz", ".zip")
FORMATS = (".npz", *(t + p for t in TEXT for p in PACKED), ".parquet", ".xlsx", ".arff", ".mat")


@dataclass
class Table:
    """A labeled table. rows: where each row stood in the file, counted from 0 (rows of a second file follow those of the first).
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


def ending(path):
    """The supported ending of a file name, or None."""
    p = str(path).lower(); return max((e for e in FORMATS if p.endswith(e)), key=len, default=None)


def stem(path):
    n = os.path.basename(str(path)); e = ending(n); return n[:-len(e)] if e else n


def _need(package, what):
    raise ValueError(f"reading {what} needs the package '{package}': pip install {package}")


def _arrays(z, names):
    """(X, y, column names, is_train) from a dict of arrays: X and y, or train / test with train_labels / test_labels."""
    if "X" in z and "y" in z: X, y, tr = np.asarray(z["X"], float), np.asarray(z["y"]).ravel(), None
    elif all(k in z for k in ("train", "test", "train_labels", "test_labels")):
        a, b = np.asarray(z["train"], float), np.asarray(z["test"], float); X = np.vstack([a, b])
        y = np.concatenate([np.asarray(z["train_labels"]).ravel(), np.asarray(z["test_labels"]).ravel()]); tr = np.arange(len(X)) < len(a)
    else: raise ValueError(f"needs the arrays X and y, or train, test, train_labels and test_labels; found: {', '.join(sorted(z)[:12]) or 'none'}")
    if X.ndim != 2: raise ValueError("X must have two dimensions: rows and columns")
    return X, y.astype(int), names if len(names) == X.shape[1] else [f"column {j}" for j in range(X.shape[1])], tr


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


def _frame(path):
    import pandas as pd
    e = ending(path)
    if e.startswith(TEXT): return pd.read_csv(path, sep="\t" if e.startswith(".tsv") else ",")
    if e == ".parquet":
        try: return pd.read_parquet(path)
        except ImportError: _need("pyarrow", "a .parquet file")
    if e == ".xlsx":
        try: return pd.read_excel(path)
        except ImportError: _need("openpyxl", "an .xlsx file")
    from scipy.io import arff
    try: d, m = arff.loadarff(path)
    except NotImplementedError as x: raise ValueError(f"this .arff file uses a feature that scipy cannot read: {x}") from None
    f = pd.DataFrame(d)
    for c in f:                                                              # categories arrive as bytes, '?' means missing
        if f[c].dtype == object: f[c] = [None if v == b"?" else v.decode("utf-8", "replace") if isinstance(v, bytes) else v for v in f[c]]
    return f


def _is(y, values):
    """Which labels equal one of the values? Numbers are compared as numbers when the whole column is numeric."""
    import pandas as pd
    num = pd.to_numeric(y, errors="coerce"); hit = np.zeros(len(y), bool)
    for v in values:
        want = pd.to_numeric(pd.Series([v]), errors="coerce")[0]
        hit |= ((num == want) if num.notna().all() and want == want else (y.astype(str) == str(v))).to_numpy(bool)
    return hit


def _list(v): return [] if v is None else [str(v)] if isinstance(v, (str, int, float)) else [str(q) for q in v]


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
    if anomaly is None and normal is None: anomaly = "1"
    if ending(path) in (".npz", ".mat"):
        if groups or time: raise ValueError("a column for groups or time needs a table file such as .csv or .parquet")
        X, y, c, tr = (_npz if ending(path) == ".npz" else _mat)(path)
        if test is not None:
            X2, y2, c2, tr2 = (_npz if ending(test) == ".npz" else _mat)(test)
            if tr is not None or tr2 is not None or X.shape[1] != X2.shape[1]: raise ValueError("the two files need X and y with the same columns")
            tr = np.arange(len(X) + len(X2)) < len(X); X, y = np.vstack([X, X2]), np.r_[y, y2]
        return Table(X, y, c, np.arange(len(X)), tr)
    import pandas as pd
    df = _frame(path); tr = None
    if test is not None:
        d2 = _frame(test); miss = set(map(str, df.columns)) ^ set(map(str, d2.columns))
        if miss: raise ValueError(f"the two files have different columns: {', '.join(sorted(miss)[:8])}")
        tr = np.arange(len(df) + len(d2)) < len(df); df = pd.concat([df, d2], ignore_index=True)
    df.columns = [str(c) for c in df.columns]
    if df.columns.duplicated().any(): raise ValueError(f"two columns are called '{df.columns[df.columns.duplicated()][0]}'")
    for what, c in [("label", label), *[("groups", groups)] * bool(groups), *[("time", time)] * bool(time), *[("drop", d) for d in drop]]:
        if c not in df: raise ValueError(f"no {what} column '{c}'; columns: {', '.join(df.columns[:12])}")
    y = df.pop(label)
    if y.isna().any(): raise ValueError("missing labels")
    a, n = _split_labels(y, anomaly, normal); keep = a | n; v = y[n].astype(str).value_counts(normalize=True)
    says = {"column": label, "anomaly": ", ".join(_list(anomaly)) or f"not {', '.join(_list(normal))}", "normal": {k: round(float(q), 3) for k, q in v.head(5).items()}, "normal_values": int(len(v))}
    g, t = (df.pop(c)[keep].to_numpy() if c else None for c in (groups, time))
    df = df.drop(columns=[d for d in drop if d in df]); rows = np.flatnonzero(keep); df = df[keep]
    return Table(_numbers(df), a[keep].astype(int), list(df.columns), rows, None if tr is None else tr[keep], g, t, np.flatnonzero(~keep), says)


def _numbers(df):
    """Text columns become integer codes in sorted order, dates become seconds; missing values stay missing."""
    import pandas as pd
    out = np.empty(df.shape)
    for j, c in enumerate(df):
        v = df[c]
        if pd.api.types.is_datetime64_any_dtype(v): out[:, j] = np.where(v.isna(), np.nan, (pd.to_datetime(v, utc=True) - pd.Timestamp(0, tz="UTC")).dt.total_seconds())
        elif pd.api.types.is_numeric_dtype(v): out[:, j] = v.to_numpy(float, na_value=np.nan)
        else: q = pd.Categorical(v.astype("string")); out[:, j] = np.where(q.codes < 0, np.nan, q.codes)
    return out


def load_table(path, label="label", anomaly="1", drop=(), **more):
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
    k.report["columns"], k.report["label"], k.report["removed"]["other_labels"] = t.columns, t.label, n
    return k
