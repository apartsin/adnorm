"""Version 0.5.0: which rows were removed, splits by subject and by time, audits, and randomly generated tables."""
import numpy as np
import pytest

from adnorm import REASONS, Task, audit, check_split, feature_aucs, normalize, one_feature_auc, verify

D = 5


def table(seed=1, n=6000, a=600):
    r = np.random.default_rng(seed); return r, r.normal(size=(n + a, D)), np.r_[np.zeros(n), np.ones(a)].astype(int)


def rows(t): return np.r_[t.rows_train, t.rows_val, t.rows_test, t.removed_rows]


def test_planted_rows_are_listed_with_reason_and_twin():
    _, X, y = table(); X[100:110] = X[0]; X[6000:6020] = X[50:70]; X[6030:6035] = X[6100]
    p = np.random.default_rng(0).permutation(len(X)); X, y = X[p], y[p]; pos = np.argsort(p)            # shuffled: positions must follow the input
    t = normalize(X, y); f = t.removed_frame(); g = {k: set(v.source_row) for k, v in f.groupby("reason")}
    twins = {pos[0], *pos[100:110]}; assert len(g["copied_normal"]) == 10 and g["copied_normal"] < twins and g["label_conflict"] == set(pos[6000:6020])
    assert len(g["repeated_anomaly"]) == 5 and g["repeated_anomaly"] < {pos[6100], *pos[6030:6035]}
    q = f.dropna(subset=["same_as_row"]); assert len(q) == 35 and all((X[i] == X[j]).all() for i, j in zip(q.source_row, q.same_as_row.astype(int)))
    assert set(f.reason) <= set(REASONS) and (f.label == np.where(y[f.source_row], "anomaly", "normal")).all()


@pytest.mark.parametrize("kw", [{}, {"easy": "keep"}, {"easy": "drop-both"}, {"normal_copies": "keep"}, {"normal_copies": "cap", "max_normals": None}, {"preset": "adreal"}, {"max_normals": 2000, "max_rate": 0.1}])
def test_every_row_is_accounted_for_once(kw):
    _, X, y = table(2); X[200:900] = X[1]; X[6100:6150] = X[300:350]; t = normalize(X, y, **kw); R = t.report
    assert t.verdict != "broken" and sorted(rows(t)) == list(range(len(X)))
    for A, i in ((t.X_train, t.rows_train), (t.X_val, t.rows_val), (t.X_test, t.rows_test)): assert (X[i].astype(A.dtype) == A).all() or kw.get("preset")
    assert (y[t.rows_test] == t.y_test).all() and not y[t.rows_train].any()
    n = {k: int((t.removed_reason == k).sum()) for k in REASONS}; q = R["removed"]
    assert [n[k] for k in ("copied_normal", "normal_over_limit", "label_conflict", "repeated_anomaly", "over_rate_cap")] == [q[k] for k in ("copied_normals", "normals_over_limit", "label_conflicts", "repeated_anomalies", "by_rate_cap")]
    assert n["easy_anomaly"] == q.get("easy_anomalies", 0) and n["easy_normal"] == q.get("easy_normals", 0)


def test_split_by_subject():
    r, X, y = table(3); g = np.r_[r.integers(0, 300, 6000), r.integers(0, 60, 300), 1000 + r.integers(0, 20, 300)]            # 60 subjects with both, 20 with anomalies only
    t = normalize(X, y, groups=g); P = [set(g[i]) for i in (t.rows_train, t.rows_val, t.rows_test)]; assert not (P[0] & P[1] or P[0] & P[2] or P[1] & P[2])
    assert t.report["split"] == {"by": "group", "subjects": 320} and verify(t) == [] and sorted(rows(t)) == list(range(6600))
    lost = t.removed_rows[t.removed_reason == "subject_in_training"]; assert len(lost) == t.report["removed"]["subject_in_training"] and all(q in P[0] | P[1] for q in g[lost]) and not (set(g[lost]) & P[2])
    n = [len(t.rows_train), len(t.rows_val), len(t.test_normals)]; assert 0.52 < n[0] / 6000 < 0.68 and all(0.15 < q / 6000 < 0.26 for q in n[1:])
    names = np.array([f"p{q}" for q in g]); u = normalize(X, y, groups=names); assert verify(u) == [] and not set(names[u.rows_train]) & set(names[u.rows_test])


def test_one_large_subject_does_not_empty_a_part():
    _, X, y = table(4); g = np.r_[np.repeat([0, 1, 2, 3], [4000, 1000, 600, 400]), np.repeat([1, 2, 3], 200)]; t = normalize(X, y, groups=g)
    assert min(len(t.rows_train), len(t.rows_val), len(t.test_normals)) > 0 and t.verdict != "broken"


def test_split_by_time():
    r, X, y = table(5); when = r.permutation(6600).astype(float); X[10] = X[11]; when[10], when[11] = 6599, 0                  # one record comes back at the end
    t = normalize(X, y, time=when); a, b, c = (when[i] for i in (t.rows_train, t.rows_val, t.rows_test)); assert a.max() < b.min() and b.max() < c.min()
    assert 11 in t.rows_train and 10 in t.removed_rows and t.report["removed"]["before_test_period"] > 300 and (when[t.removed_rows[t.removed_reason == "before_test_period"]] < c.min()).all()
    days = np.datetime64("2026-01-01") + when.astype(int) * np.timedelta64(1, "h"); assert normalize(X, y, time=days).fingerprint() == t.fingerprint() == normalize(X, y, time=days.astype(str)).fingerprint()


def test_a_named_column_is_not_a_feature():
    import pandas as pd
    r, X, y = table(6); g = r.integers(0, 400, len(X)); f = pd.DataFrame(X, columns=list("abcde")); f.insert(2, "customer_id", [f"c{q}" for q in g]); before = f.copy()
    t = normalize(f, y, groups="customer_id"); assert t.report["features"] == list("abcde") and t.report["removed"]["split_column"] == [2] and t.fingerprint() == normalize(X, y, groups=g).fingerprint()
    assert t.report["identifiers"]["columns"] == [] and t.report["removed"]["constant_columns"] == [] and f.equals(before)
    assert normalize(np.column_stack([X, g]), y, columns=[*"abcde", "who"], groups="who").fingerprint() == t.fingerprint()


@pytest.mark.parametrize("kw", [{"groups": np.zeros(5)}, {"groups": "nobody"}, {"groups": np.arange(6600), "time": np.arange(6600)}, {"time": np.ones(6600)}, {"time": np.full(6600, np.nan)},
                                {"groups": np.arange(6600), "normal_copies": "keep"}])
def test_bad_splits_are_refused(kw):
    _, X, y = table()
    with pytest.raises(ValueError): normalize(X, y, **kw)


def test_audit_changes_nothing_and_checks_the_own_split():
    _, X, y = table(7); X[6590:] = X[:10]; tr = np.arange(6600) < 4000; b = X.copy(); R = audit(X, y, tr)
    assert (X == b).all() and R["verdict"] == "usable" and R["own_split"] == check_split(X[:4000], X[4000:], y[4000:]) and R["own_split"]["test_anomalies_also_in_training"] == 10 and "own_split" not in audit(X, y)


def test_tasks_saved_by_older_versions_still_load(tmp_path):
    import json
    _, X, y = table(); t = normalize(X, y); np.savez(tmp_path / "old.npz", X_train=t.X_train, X_val=t.X_val, X_test=t.X_test, y_test=t.y_test, report=json.dumps({"verdict": "usable"})); o = Task.load(tmp_path / "old.npz")
    assert o.usable and o.rows_train is None and "source_row" not in o.to_frame()
    with pytest.raises(ValueError, match="0.5.0"): o.removed_frame()
    t.save(tmp_path / "new.npz"); n = Task.load(tmp_path / "new.npz"); assert n.removed_frame().equals(t.removed_frame()) and (n.rows_test == t.rows_test).all()


def test_the_best_column_is_the_same_in_both_measures():
    _, X, y = table(8); X[y == 1, 3] += 1.5; q = feature_aucs(X[y == 0], X[y == 1]); v, j = one_feature_auc(X[y == 0], X[y == 1]); assert j == 3 == max(q, key=q.get) and q[3] == pytest.approx(v) and len(q) == D


@pytest.mark.parametrize("seed", range(40))
def test_random_tables_keep_every_guarantee(seed):
    """Random shapes, copies, codes, gaps, options and splits. Whatever comes in: a clear refusal, or a task whose guarantees hold."""
    r = np.random.default_rng(1000 + seed); n, a, d = int(r.integers(12, 1500)), int(r.integers(1, 300)), int(r.integers(1, 9)); X = r.normal(size=(n + a, d)); y = r.permutation(np.r_[np.zeros(n), np.ones(a)].astype(int))
    for j in range(d):
        k = r.integers(0, 6)
        if k == 0: X[:, j] = r.integers(0, 4, n + a)
        elif k == 1: X[:, j] = np.round(X[:, j], 1)
        elif k == 2: X[:, j] = 3.0
        elif k == 3: X[:, j] += y * r.uniform(0, 8)
    if r.random() < 0.7: i = r.integers(0, n + a, (n + a) // 5); X[i] = X[r.permutation(i)]
    if r.random() < 0.4: X[r.random(X.shape) < 0.05] = [np.nan, np.inf, -np.inf][r.integers(3)]
    kw = dict(easy=["drop", "keep", "drop-both"][r.integers(3)], leaks=["warn", "drop"][r.integers(2)], id_columns=["warn", "drop"][r.integers(2)], diversity=False, max_normals=[None, 300][r.integers(2)], seed=int(r.integers(9)))
    s = r.integers(4)
    if s == 0: kw["groups"] = r.integers(0, r.integers(2, 200), n + a)
    elif s == 1: kw["time"] = r.integers(0, r.integers(2, 5000), n + a)
    else: kw["normal_copies"] = ["collapse", "cap", "keep"][r.integers(3)]
    b = X.copy()
    try: t = normalize(X, y, **kw)
    except ValueError: return
    finally: assert np.array_equal(X, b, equal_nan=True)
    assert verify(t) == [] and t.verdict != "broken" and sorted(rows(t)) == list(range(n + a)) and t.fingerprint() == normalize(X, y, **kw).fingerprint() and len(t.to_frame()) == len(t.rows_train) + len(t.rows_val) + len(t.rows_test)
