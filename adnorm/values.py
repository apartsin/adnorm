"""Turn columns of any type into numbers, subjects into keys and dates into times, without merging different values in silence."""
from __future__ import annotations

import re

import numpy as np

SAFE = 2 ** 53                                                               # above this, float64 no longer holds every whole number


def _ranks(v):
    """Whole numbers whose float64 values collide: their dense rank instead, or None when nothing collides."""
    m = v.isna().to_numpy(bool); w = v[~m]
    if not len(w): return None
    w = np.array([int(q) for q in w], dtype=object) if w.dtype == object else w.to_numpy()
    if not (max(w) > SAFE or min(w) < -SAFE): return None
    u, inv = np.unique(w, return_inverse=True)
    if len(np.unique(u.astype(float))) == len(u): return None
    out = np.full(len(v), np.nan); out[~m] = inv.ravel(); return out


def column(v, name):
    """(float values, note or None, text values behind the codes or None) of one pandas column."""
    import pandas as pd
    t = pd.api.types
    if t.is_datetime64_any_dtype(v): return np.where(v.isna(), np.nan, (pd.to_datetime(v, utc=True) - pd.Timestamp(0, tz="UTC")).dt.total_seconds()), None, None
    if t.is_timedelta64_dtype(v): return v.dt.total_seconds().to_numpy(float), None, None
    if t.is_numeric_dtype(v):
        r = _ranks(v) if t.is_integer_dtype(v) else None
        if r is not None: return r, f"'{name}' holds whole numbers too long to store exactly; their rank order is used instead", None
        return v.to_numpy(float, na_value=np.nan), None, None
    s = v.astype("string").str.strip(); num = pd.to_numeric(s, errors="coerce"); has = v.notna().to_numpy(bool); ok = num.notna().to_numpy(bool)
    if has.any() and ok[has].mean() >= 0.9:                                  # numbers kept as text or Decimal, perhaps with a few marks such as '?'
        odd = sorted(set(s[has & ~ok].astype(str))); note = None
        if odd: note = f"'{name}' holds numbers and {int((has & ~ok).sum())} other values ({', '.join(repr(q) for q in odd[:3])}{', ...' if len(odd) > 3 else ''}); these count as missing"
        w = s.where(pd.Series(ok, index=s.index)); r = None
        if w.dropna().str.fullmatch(r"[+-]?\d+").all(): r = _ranks(pd.Series([None if q is pd.NA else int(q) for q in w], dtype=object))
        if r is not None: return r, "; ".join(q for q in (note, f"'{name}' holds whole numbers too long to store exactly; their rank order is used instead") if q), None
        return num.to_numpy(float, na_value=np.nan), note, None
    if ok.any():                                                             # 1 and 1.0 from two files are one value
        s = pd.Series([q if n != n else str(int(n)) if float(n).is_integer() and abs(n) < SAFE else repr(float(n)) for q, n in zip(s, num.to_numpy(float, na_value=np.nan))], index=s.index, dtype="string")
    q = pd.Categorical(s); return np.where(q.codes < 0, np.nan, q.codes), None, [str(c) for c in q.categories]


def numbers(df):
    """(float array, notes, {column: text values in the order of their codes}). Text becomes codes in sorted order, dates and durations become seconds."""
    out, notes, codes = np.empty(df.shape), [], {}
    for j, c in enumerate(df.columns):
        out[:, j], n, k = column(df.iloc[:, j], str(c))
        if n: notes.append(n)
        if k is not None: codes[str(c)] = k
    return out, notes, codes


def to_array(X):
    """(float array, notes) for normalize(): an array or a data frame of numbers."""
    if hasattr(X, "columns"):
        import pandas as pd
        for j, c in enumerate(X.columns):
            if not (pd.api.types.is_numeric_dtype(X.iloc[:, j])): raise ValueError(f"column '{c}' holds no numbers; encode it first, or read the file with read_table()")
        return numbers(X)[:2]
    A = np.asarray(X)
    if A.dtype.kind in "iu" and A.ndim == 2 and A.size and (int(A.max()) > SAFE or int(A.min()) < -SAFE):
        import pandas as pd
        return numbers(pd.DataFrame(A, columns=[f"column {j}" for j in range(A.shape[1])]))[:2]
    return np.asarray(X, float), []


def subjects(v):
    """One key per value. When numbers and text are mixed, 7, 7.0, '7' and '007' name one subject."""
    v = np.asarray(v)
    if v.dtype != object or len({isinstance(q, str) for q in v}) < 2: return v

    def key(q):
        t = str(q).strip(); m = re.fullmatch(r"([+-]?\d+)(\.0*)?", t); return str(int(m[1])) if m else t
    return np.array([key(q) for q in v], dtype=object)


def times(v):
    """Numbers stay numbers; dates become datetime64 in UTC. Dates that can be read in two ways are refused."""
    import pandas as pd
    v = np.asarray(v)
    if v.dtype.kind in "iufM": return v
    if v.dtype.kind == "b": raise ValueError("the time column holds true and false; it needs numbers or dates")
    s = pd.Series(v); num = pd.to_numeric(s, errors="coerce") if not any(hasattr(q, "year") for q in v[:1]) else pd.Series(np.nan, index=s.index)
    if num.notna().all(): return num.to_numpy()
    first = None
    if s.map(lambda q: isinstance(q, str)).all():
        p = s.str.extract(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-]\d{2,4}\b")
        if p[0].notna().any():
            a, b = (p[i].dropna().astype(int).max() for i in (0, 1))
            if (a > 12) == (b > 12): raise ValueError(f"dates such as '{s[p[0].notna()].iloc[0]}' can be read with the day or the month first; write them as year-month-day")
            first = bool(a > 12)
    try: return pd.to_datetime(s, utc=True, format="mixed", **({} if first is None else {"dayfirst": first})).dt.tz_convert(None).to_numpy()
    except (ValueError, TypeError): raise ValueError("the time column cannot be read as numbers or dates; write dates as year-month-day") from None
