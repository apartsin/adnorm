"""Turn columns of any type into numbers, subjects into keys and dates into times, without merging different values in silence."""
from __future__ import annotations

import re

import numpy as np

GONE = ("na", "n/a", "#n/a", "nan", "none", "null", "<na>")                   # how files write a missing number, in lower case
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


def _one(text, n):
    """One spelling for each number: 7, 7.0 and 007 are the same; the digits of a long whole number are all kept."""
    m = re.fullmatch(r"([+-]?\d+)(\.0*)?", text)
    return str(int(m[1])) if m else str(int(n)) if float(n).is_integer() and abs(n) < SAFE else repr(float(n))


def _seconds(v, name):
    """Dates as seconds since 1970, or as their rank order when seconds would merge different times."""
    import pandas as pd
    d = pd.to_datetime(v, utc=True); gone = d.isna().to_numpy(bool); s = np.where(gone, np.nan, (d - pd.Timestamp(0, tz="UTC")).dt.total_seconds()); u, inv = np.unique(d[~gone].to_numpy(), return_inverse=True)
    if len(np.unique(s[~gone])) == len(u): return s, None, None
    s[~gone] = inv.ravel(); return s, f"'{name}' holds times too fine to store exactly; their rank order is used instead", None


NUMBER = re.compile(r"([$\u20ac\u00a3\u00a5]?)\s?[+-]?(?:\d{1,3}(?:[ ,.\u00a0]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)\s?(%|[$\u20ac\u00a3\u00a5]|[A-Za-z]{1,3})?")


def _looks_like_numbers(s, n, name):
    """A warning for numbers written with separators, a currency, a percent sign or one unit: they are read as text."""
    m = [q for q in (NUMBER.fullmatch(t) for t in s) if q]
    unit = {}
    for q in m: unit[q[2] or ""] = unit.get(q[2] or "", 0) + 1
    if len(m) and len(m) == sum(unit.values()) and len([u for u in unit if u.isalpha()]) <= 1 and len(m) >= 0.9 * n and len(set(q[0] for q in m)) > 2:
        return f"'{name}' looks like numbers with separators or units ({', '.join(repr(q[0]) for q in m[:2])}) but is read as text, in alphabetical order; write plain numbers such as 1234.5"
    return None


def column(v, name):
    """(float values, note or None, text values behind the codes or None) of one pandas column."""
    import pandas as pd
    t = pd.api.types
    if t.is_datetime64_any_dtype(v): return _seconds(v, name)
    if t.is_timedelta64_dtype(v): return v.dt.total_seconds().to_numpy(float), None, None
    if t.is_numeric_dtype(v):
        r = _ranks(v) if t.is_integer_dtype(v) else None
        if r is not None: return r, f"'{name}' holds whole numbers too long to store exactly; their rank order is used instead", None
        return v.to_numpy(float, na_value=np.nan), None, None
    if t.infer_dtype(v, skipna=True) in ("date", "datetime"): return _seconds(v, name)
    s = v.astype("string").str.strip(); num = pd.to_numeric(s, errors="coerce"); has = v.notna().to_numpy(bool); ok = num.notna().to_numpy(bool)
    real = has & ~s.str.lower().isin(GONE).fillna(False).to_numpy(bool)
    if real.any() and ok[real].mean() >= 0.9:                                  # numbers kept as text or Decimal, perhaps with a few marks such as '?'
        odd = sorted(set(s[real & ~ok].astype(str))); note = None
        if odd: note = f"'{name}' holds numbers and {int((real & ~ok).sum())} other values ({', '.join(repr(q) for q in odd[:3])}{', ...' if len(odd) > 3 else ''}); these count as missing"
        w = s.where(pd.Series(ok, index=s.index)); r = None
        if w.dropna().str.fullmatch(r"[+-]?\d+").all(): r = _ranks(pd.Series([None if q is pd.NA else int(q) for q in w], dtype=object))
        elif w.dropna().str.fullmatch(r"[+-]?\d+(\.0*)?").all(): r = _ranks(pd.Series([None if q is pd.NA else int(q.split(".")[0]) for q in w], dtype=object))
        if r is not None: return r, "; ".join(q for q in (note, f"'{name}' holds whole numbers too long to store exactly; their rank order is used instead") if q), None
        return num.to_numpy(float, na_value=np.nan), note, None
    say = _looks_like_numbers(s[real & ~ok], int(real.sum()), name)
    if ok.any():                                                             # 1 and 1.0 from two files are one value
        s = pd.Series([q if n != n else _one(q, n) for q, n in zip(s, num.to_numpy(float, na_value=np.nan))], index=s.index, dtype="string")
    q = pd.Categorical(s); return np.where(q.codes < 0, np.nan, q.codes), say, [str(c) for c in q.categories]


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
    A = np.asarray(X); return exact(A, [f"column {j}" for j in range(A.shape[1])]) if A.ndim == 2 else (np.asarray(X, float), [])


def exact(A, names):
    """(float array, notes) of an array; whole numbers too long for float64 keep their order, as in a table file."""
    A = np.asarray(A)
    if A.dtype.kind in "iu" and A.size and (int(A.max()) > SAFE or int(A.min()) < -SAFE) or A.dtype == object and any(isinstance(q, (int, np.integer)) and abs(int(q)) > SAFE for q in A.ravel()):
        import pandas as pd
        out, notes = np.empty(A.shape), []
        for j in range(A.shape[1]):
            v = pd.Series(A[:, j]); r = _ranks(v) if all(isinstance(q, (int, np.integer)) for q in A[:, j]) else None
            out[:, j] = A[:, j].astype(float) if r is None else r
            if r is not None: notes.append(f"'{names[j]}' holds whole numbers too long to store exactly; their rank order is used instead")
        return out, notes
    return np.asarray(A, float), []


def subjects(v):
    """One key per value: spaces around a name do not count, and 7, 7.0, '7' and '007' are one subject. Missing values stay missing."""
    import pandas as pd
    if not hasattr(v, "dtype"): v = pd.Series(list(v), dtype=object)         # np.asarray would turn 7.0 in a mixed list into the text '7.0'
    v = np.asarray(v)
    if v.dtype.kind in "biufM": return v

    def key(q):
        if q is None or q is pd.NA or q != q: return None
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
        if s.str.fullmatch(r"\s*\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s*").all(): raise ValueError("the time column holds times of day without a date, so its order in time is unknown; add the date")
        short = s[s.str.fullmatch(r"\s*\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2}(\s.*)?")]
        if len(short): raise ValueError(f"dates such as '{short.iloc[0]}' have a year of two digits; write them as year-month-day with four digits for the year")
        p = s.str.extract(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-]\d{2,4}\b")
        if p[0].notna().any():
            a, b = (p[i].dropna().astype(int).max() for i in (0, 1))
            if (a > 12) == (b > 12): raise ValueError(f"dates such as '{s[p[0].notna()].iloc[0]}' can be read with the day or the month first; write them as year-month-day")
            first = bool(a > 12)
    try: return pd.to_datetime(s, utc=True, format="mixed", **({} if first is None else {"dayfirst": first})).dt.tz_convert(None).to_numpy()
    except (ValueError, TypeError): raise ValueError("the time column cannot be read as numbers or dates; write dates as year-month-day") from None
