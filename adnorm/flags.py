"""Warnings and descriptions. Nothing here changes the data or the verdict."""
from __future__ import annotations

import itertools
import re

import numpy as np

ID_WORDS = {"id", "ids", "uid", "uuid", "guid", "pid", "identifier"}


def _table(X):
    """An array of numbers from an array or a data frame."""
    return X if isinstance(X, np.ndarray) and X.dtype.kind == "f" else np.asarray(X, float)


def words(name):
    return [w.lower() for w in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+|#", str(name))]


def id_name(name):
    """Does the name read like an identifier: 'customer_id', 'EmployeeID', 'PO Number', but not 'Number Of Nuclei'?"""
    w = words(name)
    return bool(set(w) & ID_WORDS) or w in (["index"], ["row"], ["unnamed", "0"]) or (len(w) > 1 and w[-1] in ("number", "no", "nr", "key", "#"))


def id_columns(X, names=None, min_values=20):
    """Positions of columns that look like identifiers: by name, when the column has more than `min_values` distinct values, or
    because the values are row numbers (whole, at least 99% distinct, and without large gaps)."""
    X = _table(X); out = []
    for j in range(X.shape[1]):
        c = X[:, j]; c = c[np.isfinite(c)]; u = np.unique(c)
        if not len(u): continue
        named = names is not None and id_name(names[j]) and len(u) > min_values
        if named or (len(c) >= 100 and len(u) >= 0.99 * len(c) and u[-1] - u[0] < 2 * len(c) and np.all(u == np.round(u))): out.append(j)
    return out


def one_label_groups(c, y, seed=0, max_rows=4000):
    """Do rows that share a value of c also share their label, beyond chance? Both classes are sampled to the same size. Returns
    (share of rows that carry the main label of their group, the same share with shuffled labels, groups, share of rows in groups)."""
    r = np.random.default_rng(seed); m = min(int((y == 0).sum()), int((y == 1).sum()), max_rows)
    i = np.r_[r.permutation(np.flatnonzero(y == 0))[:m], r.permutation(np.flatnonzero(y == 1))[:m]]; g, n = np.unique(c[i], return_inverse=True, return_counts=True)[1:]; g = g.ravel(); b = n >= 2
    if not b.any(): return 0.0, 0.0, 0, 0.0
    p = [float(np.maximum(a, n - a)[b].sum() / n[b].sum()) for a in (np.bincount(g, q, minlength=len(n)) for q in (y[i], r.permutation(y[i])))]
    return p[0], p[1], int(b.sum()), float(n[b].sum() / len(i))


def subject_columns(X, y, ids, min_groups=20, min_rows=0.3, min_excess=0.25):
    """Those identifier columns whose repeated values give the label away, for example all rows of one customer carry one label."""
    out = []
    for j in ids:
        p, p0, g, cov = one_label_groups(X[:, j], y)
        if g >= min_groups and cov >= min_rows and p - p0 >= min_excess: out.append((j, round(p, 3), round(p0, 3)))
    return out


def entity_columns(X, y, min_groups=20, min_rows=0.3, min_excess=0.25, min_purity=0.98):
    """Columns of any name whose repeated values almost always carry one label, although shuffled labels would not: the value names
    the subject behind the row (a person's total answering time, a site's latitude), so recognizing the subject gives the label."""
    out = []
    for j in range(X.shape[1]):
        p, p0, g, cov = one_label_groups(X[:, j], y)
        if g >= min_groups and cov >= min_rows and p >= min_purity and p - p0 >= min_excess: out.append((j, round(p, 3), round(p0, 3)))
    return out


def _aucs(Z, y):
    from scipy.stats import rankdata
    n1 = int(y.sum()); return (rankdata(Z, axis=0)[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def _combine(kind, u, w):
    with np.errstate(all="ignore"): z = u - w if kind == "difference" else np.where(w == 0, np.sign(u) * np.inf, u / np.where(w == 0, 1, w))
    return np.nan_to_num(z, nan=0, posinf=1e300, neginf=-1e300)


def label_pair(X, y, min_auc=0.99, min_gain=0.05, max_rows=1500, max_columns=150, seed=0):
    """The pair of columns whose difference or ratio gives the label away, as when 'failed' means pledged < goal. The pair is chosen
    on half of a balanced sample and scored on the other half. It counts when its ROC-AUC reaches `min_auc` and beats the best single
    column by `min_gain`. Tables wider than `max_columns` are searched on a random subset. Returns (i, j, kind, auc) or None."""
    r = np.random.default_rng(seed); half, rest = [], []
    for c in (0, 1): i = r.permutation(np.flatnonzero(y == c))[:max_rows]; half.append(i[:len(i) // 2]); rest.append(i[len(i) // 2:])
    if min(map(len, half)) < 25 or X.shape[1] < 2: return None
    a, b = np.concatenate(half), np.concatenate(rest); ks = np.arange(X.shape[1]) if X.shape[1] <= max_columns else np.sort(r.choice(X.shape[1], max_columns, replace=False))
    I, J = (ks[q] for q in np.triu_indices(len(ks), 1)); best = (0.0,)
    for kind in ("difference", "ratio"):
        for s in range(0, len(I), 200):
            q = _aucs(_combine(kind, X[a][:, I[s:s + 200]], X[a][:, J[s:s + 200]]), y[a]); k = int(np.abs(q - 0.5).argmax())
            if abs(q[k] - 0.5) > best[0] + 1e-12: best = (abs(q[k] - 0.5), int(I[s + k]), int(J[s + k]), kind, q[k] >= 0.5)
    if best[0] + 0.5 < min_auc: return None
    _, i, j, kind, up = best; v = float(_aucs(_combine(kind, X[b][:, [i]], X[b][:, [j]]), y[b])[0]); v = v if up else 1 - v
    one = _aucs(X[b], y[b]); one = float(np.maximum(one, 1 - one).max())
    return (i, j, kind, round(v, 4)) if v >= min_auc and v - one >= min_gain else None


def leak_columns(X, y, max_pairs=10):
    """Everything that gives the label away without being an ordinary signal: (entity_columns, pairs, columns to drop). After a pair is
    found, its column that says more about the label on its own is set aside and the search goes on, up to `max_pairs` times."""
    X, y = _table(X), np.asarray(y).ravel().astype(int); ent = entity_columns(X, y); left = [j for j in range(X.shape[1]) if j not in {e[0] for e in ent}]; pairs, drop = [], [e[0] for e in ent]
    while len(left) > 1 and len(pairs) < max_pairs:
        p = label_pair(X[:, left], y)
        if p is None: break
        i, j = left[p[0]], left[p[1]]; r = np.random.default_rng(0); q = np.concatenate([r.permutation(np.flatnonzero(y == c))[:1500] for c in (0, 1)])
        v = np.abs(_aucs(X[q][:, [i, j]], y[q]) - 0.5); k = i if v[0] >= v[1] else j; pairs.append((i, j, p[2], p[3])); drop.append(k); left.remove(k)
    return ent, pairs, sorted(drop)


def _groups(Z):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    best = (-1.0, None)
    for k in range(2, 9):
        l = KMeans(k, n_init=2, random_state=0).fit_predict(Z)
        if len(np.unique(l)) > 1: best = max(best, (float(silhouette_score(Z, l)), l), key=lambda q: q[0])
    return best


def anomaly_diversity(X_normal, X_anomaly, max_rows=350, seed=0):
    """How varied are the anomalies? Features are scaled by the normals and clipped at 5 standard deviations.
    spread: median distance between two anomalies divided by the median distance between two normals (well below 1: one tight cluster).
    groups: effective number of groups of anomalies, 1 when they form no more groups than a single Gaussian cloud would."""
    from scipy.spatial.distance import pdist
    X_normal, X_anomaly = _table(X_normal), _table(X_anomaly)
    if not (np.isfinite(X_normal).all() and np.isfinite(X_anomaly).all()):   # missing values count as the median of the normals
        f = np.isfinite(X_normal); med = np.array([np.median(c[m]) if m.any() else 0.0 for c, m in zip(X_normal.T, f.T)]); X_normal, X_anomaly = (np.where(np.isfinite(q), q, med) for q in (X_normal, X_anomaly))
    if min(len(X_normal), len(X_anomaly)) < 20: return {"spread": None, "groups": None}
    r = np.random.default_rng(seed); mu, sd = X_normal.mean(0), X_normal.std(0) + 1e-9
    N, A = (np.clip((X[r.permutation(len(X))[:max_rows]] - mu) / sd, -5, 5) for X in (X_normal, X_anomaly))
    spread = round(float(np.median(pdist(A)) / max(np.median(pdist(N)), 1e-9)), 3)
    C = A - A.mean(0); _, s, V = np.linalg.svd(C, full_matrices=False); q = max(1, min(8, int((np.cumsum(s ** 2) / max((s ** 2).sum(), 1e-12) < 0.9).sum()) + 1)); Z = C @ V[:q].T
    if len(np.unique(np.round(Z, 6), axis=0)) < 10: return {"spread": spread, "groups": 1.0}
    got, l = _groups(Z); chance = np.mean([_groups(r.standard_normal(Z.shape) * Z.std(0))[0] for _ in range(2)])
    if got <= chance + 0.05: return {"spread": spread, "groups": 1.0}
    p = np.bincount(l) / len(l); p = p[p > 0]
    return {"spread": spread, "groups": round(float(np.exp(-(p * np.log(p)).sum())), 2)}


GRID = np.linspace(0, 1, 201)


def _profile(X, max_columns=80):
    out = []
    for c in np.asarray(X, float).T:
        c = c[np.isfinite(c)]
        if len(np.unique(c)) <= 20: continue
        q = np.quantile(c, GRID); out.append((q, tuple(float(f"{v:.2g}") for v in (q[100], q[150] - q[50], c.mean()))))
        if len(out) == max_columns: break
    return out


def _ks(a, b):
    g = np.union1d(a, b); return float(np.abs(np.searchsorted(a, g, side="right") - np.searchsorted(b, g, side="right")).max() / len(a))


def same_columns(tables, min_share=0.6, min_columns=5, ks=0.03):
    """Pairs of tables that are probably versions of one source: columns were added or dropped, or other rows were sampled, so
    same_data() may miss them. A column matches when its values have almost the same distribution (Kolmogorov-Smirnov distance
    below `ks`). tables: name -> X. Returns [(a, b, share of matched columns of the narrower table, its number of columns)].
    Only columns with more than 20 distinct values count. Rescaled copies are not found. Check a reported pair by hand."""
    P = {k: _profile(X) for k, X in tables.items()}; index, votes, res = {}, {}, []
    for k, cols in P.items():
        for s in {s for _, s in cols}: index.setdefault(s, []).append(k)
    for ks_ in index.values():
        if len(ks_) <= 50:                                                  # a value profile that many tables share says nothing
            for p in itertools.combinations(ks_, 2): votes[p] = votes.get(p, 0) + 1
    for (a, b), n in votes.items():
        A, B = sorted((P[a], P[b]), key=len)
        if n < 3 or len(A) < min_columns: continue
        s = sum(any(_ks(x, z) < ks for z, _ in B) for x, _ in A) / len(A)
        if s >= min_share: res.append((a, b, round(s, 3), len(A)))
    return sorted(res, key=lambda q: -q[2])
