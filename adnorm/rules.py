"""The individual rules. Each is a plain function of arrays; none reads a detector score."""
from __future__ import annotations

import hashlib

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ------------------------------------------------------------------ row identity
def key32(A):
    """The ADReal identity: float32, six decimals. It merges different rows when a column holds large numbers (timestamps,
    ids) or tiny ones, so it is used only by preset='adreal'."""
    return np.round(np.asarray(A).astype(np.float32).astype(np.float64), 6)


def row_ids(*parts, match="exact"):
    """One integer per row, equal exactly when two rows are identical, across all parts. match: 'exact' or 'adreal'."""
    seen, out = {}, []
    for P in parts:
        ids = np.empty(len(P), np.int64)
        for s in range(0, len(P), 4096):
            B = np.asarray(P[s:s + 4096], np.float64); B = np.ascontiguousarray((key32(B) if match == "adreal" else B) + 0.0)  # -0.0 -> 0.0
            for i, r in enumerate(B): ids[s + i] = seen.setdefault(hashlib.blake2b(r, digest_size=16).digest(), len(seen))
        out.append(ids)
    return out


def first_rows(ids):
    """Positions of the first row of each id, in the original order."""
    return np.sort(np.unique(ids, return_index=True)[1])


def cap_copies(ids, share):
    """Positions to keep so that no id exceeds `share` of the kept rows; every id keeps at least one row."""
    _, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True); inv = inv.ravel(); lim = int(cnt.max())
    while lim > 1 and lim > share * np.minimum(cnt, lim).sum(): lim -= max(1, lim // 50)
    order = np.argsort(inv, kind="stable"); start = np.r_[0, np.cumsum(cnt)[:-1]]
    rank = np.empty(len(ids), int); rank[order] = np.arange(len(ids)) - np.repeat(start, cnt)
    return np.flatnonzero(rank < lim)


def largest_share(ids):
    return float(np.unique(ids, return_counts=True)[1].max() / len(ids)) if len(ids) else 0.0


def useless_columns(X):
    """(constant columns, columns identical to an earlier one)."""
    const, copies, seen = [], [], set()
    for j in range(X.shape[1]):
        c = np.ascontiguousarray(X[:, j]) + 0.0
        if c.max() == c.min(): const.append(j); continue
        h = hashlib.blake2b(c, digest_size=16).digest()
        if h in seen: copies.append(j)
        seen.add(h)
    return const, copies


# ------------------------------------------------------------------ split
def value_order(X):
    """Order of the rows by value, first column first, then by position. Reads only as many columns as the ties need."""
    c = 4
    while True:
        K = key32(X[:, :c]) + 0.0; o = np.lexsort(K.T[::-1])
        if c >= X.shape[1] or (np.diff(K[o], axis=0) != 0).any(axis=1).all(): return o
        c *= 4


def grouped_split(Xn, ids, seed=0, shares=(0.6, 0.2, 0.2)):
    """Row positions of train / validation / test. All rows with one id land in one part."""
    f = np.unique(ids, return_index=True)[1]
    f = np.sort(f); g = f[value_order(Xn[f])]                             # groups in value order
    pos = {ids[p]: k for k, p in enumerate(g)}; inv = np.array([pos[i] for i in ids]); counts = np.bincount(inv, minlength=len(g))
    order = np.arange(len(g)); np.random.default_rng(seed).shuffle(order)
    cum = np.cumsum(counts[order]); tot = cum[-1]; part = np.full(len(g), 2)
    part[order[cum <= (shares[0] + shares[1]) * tot]] = 1; part[order[cum <= shares[0] * tot]] = 0
    a = part[inv]
    return [np.flatnonzero(a == k) for k in range(3)]


def group_split(gn, ga, seed=0, shares=(0.6, 0.2, 0.2)):
    """Split by subject: all rows of one group land in one part. gn, ga: group of each normal and each anomaly. The test part takes
    the groups that hold anomalies first, so its normals and anomalies come from the same kind of subjects; the other parts are
    filled at random. Returns (positions of the normals in train / validation / test, mask of the anomalies whose group is in test)."""
    u, inv = np.unique(np.r_[gn, ga], return_inverse=True); inv = inv.ravel(); n, a = np.bincount(inv[:len(gn)], minlength=len(u)), np.bincount(inv[len(gn):], minlength=len(u))
    order = np.random.default_rng(seed).permutation(len(u)); part = np.where(n == 0, 2, 0); tot = len(gn)

    def fill(cand, k, share):
        got = 0
        for g in cand:
            if got + n[g] <= 1.25 * share * tot: part[g] = k; got += n[g]
            if got >= share * tot: return
        if not got and len(cand): part[cand[np.argmin(n[cand])]] = k           # every group is large: take the smallest
    c = order[n[order] > 0]; fill(np.r_[c[a[c] > 0], c[a[c] == 0]], 2, shares[2]); fill(c[part[c] == 0], 1, shares[1])
    p = part[inv[:len(gn)]]
    return [np.flatnonzero(p == k) for k in range(3)], part[inv[len(gn):]] == 2


def time_split(tn, ta, shares=(0.6, 0.2, 0.2)):
    """Split by time: the earliest normals train, the next validate, the latest test. Rows with the same time stay together.
    Returns (positions of the normals in train / validation / test, mask of the anomalies that fall into the test period)."""
    s = np.sort(tn); n = len(s); a, b = s[min(int(round(shares[0] * n)), n - 1)], s[min(int(round((shares[0] + shares[1]) * n)), n - 1)]
    p = [np.flatnonzero(tn < a), np.flatnonzero((tn >= a) & (tn < b)), np.flatnonzero(tn >= b)]
    if min(map(len, p)) == 0: raise ValueError("too few distinct times to split by time")
    return p, ta >= b


# ------------------------------------------------------------------ triviality
def severity(Xtr, X, bins=30, constants=False):
    """Largest per-feature rarity of each row relative to the training normals: tail position and near-empty histogram bin.
    constants: a column with one value in training makes every other value as rare as an empty bin; otherwise the column is skipped."""
    sev = np.zeros(len(X)); m = len(Xtr)
    for j in range(X.shape[1]):
        tr = np.sort(Xtr[:, j])
        if constants:
            size = 1e-9 * max(abs(tr[0]), abs(tr[-1]))
            if tr[-1] - tr[0] <= min(size, 1e-12):
                sev = np.maximum(sev, np.where((X[:, j] < tr[0] - size) | (X[:, j] > tr[-1] + size), -np.log(1e-9), 0.0)); continue
        elif tr[-1] - tr[0] < 1e-12: continue
        fb = np.searchsorted(tr, X[:, j], side="right") / m
        u, v = Xtr[:, j], X[:, j]
        try: cnt, edges = np.histogram(u, bins=bins)
        except ValueError:                                                   # long numbers in a narrow range: measure from the smallest
            u, v = u - tr[0], v - tr[0]; w = u.max(); cnt, edges = np.histogram(u / w, bins=bins); v = v / w
        dens = cnt / max(cnt.sum(), 1); b = np.clip(np.digitize(v, edges[1:-1]), 0, bins - 1)
        sev = np.maximum(sev, np.maximum(-np.log(np.maximum(2 * np.minimum(fb, 1 - fb), 1.0 / (2 * m))), -np.log(dens[b] + 1e-9)))
    return sev


class EasyRule:
    """Which rows would a simple rarity rule flag? Rarity is measured per feature and per whitened principal component; the
    cutoff lets `fpr` of the held-out normals through in each. Reads normals only."""
    CEILING = -np.log(1e-9)

    def __init__(self, Xtr, Xhold, fpr=0.05, constants=True):
        self.fpr, self.Xtr, self.proj, self.constants = fpr, Xtr, None, constants; self.held = [severity(Xtr, Xhold, constants=constants)]
        try:
            sc = StandardScaler().fit(Xtr); p = PCA(n_components=0.95, whiten=True, random_state=0).fit(sc.transform(Xtr))
            self.proj = lambda A: p.transform(sc.transform(A)); self.Ptr = self.proj(Xtr); self.held.append(severity(self.Ptr, self.proj(Xhold)))
        except Exception: self.proj = None; self.held = self.held[:1]

    def score(self, X):
        return [severity(self.Xtr, X, constants=self.constants)] + ([severity(self.Ptr, self.proj(X))] if self.proj else [])

    def flag(self, scores, fpr=None):
        q = 1 - (self.fpr if fpr is None else fpr)
        return np.logical_or.reduce([s > np.quantile(h, q) for s, h in zip(scores, self.held)])

    @property
    def blind(self):
        """True when the cutoff sits at the largest value the rarity can take, so nothing can be flagged."""
        return all(np.quantile(h, 1 - self.fpr) >= self.CEILING - 1e-9 for h in self.held)


def one_feature_auc(Xn, Xa, seed=0, bins=20):
    """How well does ONE feature, used with labels, separate anomalies from normals? Per feature, the anomaly share of each
    value (or quantile bin) is learned on half the rows; the best feature on that half is scored on the other half, both
    ways, and the two ROC-AUCs are averaged. 0.5 = not at all, 1 = completely. Finds gaps and codes, not only thresholds."""
    res = _feature_aucs(Xn, Xa, seed, bins)
    if res is None: return float("nan"), -1
    if not res[0]: return 0.5, -1
    best = [max(q) for q in res]
    return float(np.mean([q[2] for q in best])), int(best[0][1])


def feature_aucs(Xn, Xa, seed=0, bins=20):
    """The same measure for every column: {column: ROC-AUC}. Empty with fewer than 10 rows of a class."""
    res = _feature_aucs(Xn, Xa, seed, bins)
    return {int(p[1]): float((p[2] + q[2]) / 2) for p, q in zip(*res)} if res else {}


def _feature_aucs(Xn, Xa, seed, bins):
    if min(len(Xn), len(Xa)) < 10: return None
    X = np.vstack([Xn, Xa]); y = np.r_[np.zeros(len(Xn), int), np.ones(len(Xa), int)]; r = np.random.default_rng(seed); half = np.zeros(len(y), bool)
    for c in (0, 1): i = r.permutation(np.flatnonzero(y == c)); half[i[:len(i) // 2]] = True

    def auc(b, k, yy, rate):
        n1, n0 = np.bincount(b[yy == 1], minlength=k), np.bincount(b[yy == 0], minlength=k); u, g = np.unique(rate, return_inverse=True); g = g.ravel()
        p1, p0 = np.bincount(g, n1), np.bincount(g, n0)
        return float((p1 * (np.cumsum(p0) - p0 / 2)).sum() / (p1.sum() * p0.sum()))

    res = [[], []]
    for j in range(X.shape[1]):
        v = np.unique(X[:, j])
        if len(v) < 2: continue
        b = np.searchsorted(v, X[:, j]) if len(v) <= 50 else np.searchsorted(np.unique(np.quantile(X[:, j], np.arange(1, bins) / bins)), X[:, j], side="right")
        k = int(b.max()) + 1
        for t, h in enumerate((half, ~half)):
            n1, n0 = np.bincount(b[h & (y == 1)], minlength=k), np.bincount(b[h & (y == 0)], minlength=k)
            rate = (n1 / max(n1.sum(), 1) + 1e-3) / (n0 / max(n0.sum(), 1) + 1e-3); res[t].append((auc(b[h], k, y[h], rate), j, auc(b[~h], k, y[~h], rate)))
    return res


def marker_share(Xn, Xa, max_levels=50):
    """Share of anomalies holding a value that no normal has, in a feature with at most max_levels distinct values."""
    hit = np.zeros(len(Xa), bool)
    for j in range(Xn.shape[1]):
        if len(np.unique(np.r_[Xn[:, j], Xa[:, j]])) <= max_levels: hit |= ~np.isin(Xa[:, j], Xn[:, j])
    return float(hit.mean()) if len(Xa) else 0.0


# ------------------------------------------------------------------ across datasets
def same_data(tables, min_share=0.2, digits=5, max_rows=20000):
    """Pairs of tables that hold the same rows, even with rows and columns reordered: rows are compared by their sorted
    values at `digits` significant digits. tables: name -> X. Returns [(a, b, share of the smaller table)]. Rescaled copies
    are not found."""
    index, size = {}, {}
    for name, X in tables.items():
        X = np.nan_to_num(np.asarray(X[:max_rows], float)); X = X[:, [len(np.unique(X[:, j])) > 20 for j in range(X.shape[1])]]
        if X.shape[1] < 2: continue
        with np.errstate(divide="ignore", invalid="ignore"):
            p = 10.0 ** (digits - 1 - np.floor(np.log10(np.abs(X)))); Z = np.where(X == 0, 0.0, np.round(X * p) / p)
        H = {hashlib.blake2b(v, digest_size=16).digest() for v in np.ascontiguousarray(np.sort(Z, axis=1) + 0.0)}; size[name] = len(H)
        for h in H: index.setdefault(h, []).append(name)
    hits = {}
    for names in index.values():
        for i, a in enumerate(names):
            for b in names[i + 1:]: hits[a, b] = hits.get((a, b), 0) + 1
    res = [(a, b, round(n / min(size[a], size[b]), 3)) for (a, b), n in hits.items()]
    return sorted([q for q in res if q[2] >= min_share], key=lambda q: -q[2])
