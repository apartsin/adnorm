"""Version 0.6.0: one test for every bug found by an outside review of 0.5.1."""
import decimal
import json

import numpy as np
import pandas as pd
import pytest

from adnorm import audit, check_split, normalize, normalize_table, read_table
from adnorm.cli import main, names
from adnorm.rules import severity

N, A = 3000, 300
OPT = dict(min_normals=200, min_anomalies=20)


def table(seed=0, shift=0.7):
    r = np.random.default_rng(seed); y = np.r_[np.zeros(N, int), np.ones(A, int)]; X = r.normal(size=(N + A, 4)); X[y == 1] += shift
    f = pd.DataFrame(X, columns=list("abcd")); f["status"] = np.where(y == 1, "fraud", "paid"); return f, y, r


READ = dict(label="status", anomaly="fraud")
ARGS = ["--label", "status", "--anomaly", "fraud"]


def test_the_input_file_is_never_overwritten(tmp_path, capsys):
    f, _, _ = table(); p = tmp_path / "claims.csv"; f.to_csv(p, index=False); old = p.read_bytes()
    with pytest.raises(SystemExit): main([str(p), *ARGS, "--out", str(tmp_path), "--format", "csv"])
    assert "overwrite" in capsys.readouterr().err and p.read_bytes() == old
    main([str(p), *ARGS, "--out", str(tmp_path)]); assert p.read_bytes() == old and (tmp_path / "claims.npz").exists()
    q = tmp_path / "summary.csv"; f.to_csv(q, index=False); old = q.read_bytes()
    with pytest.raises(SystemExit): main([str(q), *ARGS, "--out", str(tmp_path)])
    assert q.read_bytes() == old


def test_a_subject_read_as_number_and_as_text_is_one_subject(tmp_path):
    f, y, r = table(); g = r.integers(0, 300, len(f)); a, b = f.iloc[::2].copy(), f.iloc[1::2].copy(); a["id"] = g[::2]; b["id"] = [f"{v:03d}" for v in g[1::2]]; b.iloc[-1, -1] = "X9"
    a.to_csv(tmp_path / "a.csv", index=False); b.to_csv(tmp_path / "b.csv", index=False)
    t = read_table(tmp_path / "a.csv", groups="id", test=tmp_path / "b.csv", **READ); k = normalize_table(t, easy="keep", **OPT)
    s = np.r_[g[::2], g[1::2]]; s[-1] = -1; tr, te = np.r_[k.rows_train, k.rows_val], k.rows_test
    assert k.verdict != "broken" and not set(s[tr]) & set(s[te]) and k.report["split"]["subjects"] == len(set(s))


def test_a_long_file_is_read_in_one_piece(tmp_path):
    n = 300_000; r = np.random.default_rng(0); g = r.integers(0, 5000, n).astype(object); g[-1] = "X9"
    f = pd.DataFrame({"a": r.integers(0, 9, n), "id": g, "status": np.where(np.arange(n) % 50 == 0, "fraud", "paid")}); f.to_csv(tmp_path / "a.csv", index=False)
    t = read_table(tmp_path / "a.csv", groups="id", **READ); assert len(set(t.groups)) == 5001


def test_a_mark_in_a_number_column_counts_as_missing_and_is_reported(tmp_path):
    f, _, _ = table(); v = f.a.round(3).copy(); f["a"] = v.astype(str); f.loc[5, "a"] = "?"; f.to_csv(tmp_path / "a.csv", index=False)
    t = read_table(tmp_path / "a.csv", **READ); assert np.isnan(t.X[5, 0]) and np.allclose(np.delete(t.X[:, 0], 5), v.drop(5)) and "'?'" in t.notes[0] and t.notes[0] in normalize_table(t).report["warnings"]


def test_shared_rows_are_found_when_one_file_writes_numbers_differently(tmp_path):
    f, _, _ = table(); f["a"] = f.a.round(1); b = f.iloc[:400].copy(); b["a"] = [f"{v:.2f}" for v in b.a]; b.iloc[0, 0] = "?"; f.to_csv(tmp_path / "a.csv", index=False); b.to_csv(tmp_path / "b.csv", index=False)
    t = read_table(tmp_path / "a.csv", test=tmp_path / "b.csv", label="status", normal="paid"); tr = t.is_train; c = check_split(t.X[tr], t.X[~tr], t.y[~tr], t.y[tr]); assert c["test_normals_also_in_training"] == 399


def test_decimals_and_durations_are_numbers(tmp_path):
    f, _, _ = table(); v = f.a.round(3); f["a"] = [decimal.Decimal(str(q)) for q in v]; f["b"] = pd.to_timedelta(f.b.round(3), unit="s"); w = f.b.dt.total_seconds(); f.to_parquet(tmp_path / "a.parquet")
    X = read_table(tmp_path / "a.parquet", **READ).X; assert np.allclose(X[:, 0], v) and np.allclose(X[:, 1], w)


def test_text_codes_can_be_read_back(tmp_path):
    f, _, r = table(); c = np.array(["red", "blue", "7"])[r.integers(0, 3, len(f))]; f["colour"] = c; f.to_csv(tmp_path / "a.csv", index=False)
    t = read_table(tmp_path / "a.csv", **READ); k = normalize_table(t); assert [k.report["codes"]["colour"][int(v)] for v in t.X[:50, 4]] == list(c[:50])


@pytest.mark.parametrize("frame", [True, False])
def test_long_whole_numbers_stay_distinct(frame):
    r = np.random.default_rng(0); X = np.c_[2 ** 60 + np.arange(N + A) % 60, r.integers(0, 12, N + A), r.integers(0, 12, N + A)]; y = np.r_[np.zeros(N, int), np.ones(A, int)]
    seen = {tuple(q) for q in X[:N].tolist()}; true = sum(tuple(q) in seen for q in X[N:].tolist())
    k = normalize(pd.DataFrame(X, columns=list("abc")) if frame else X, y, easy="keep"); assert k.report["removed"]["label_conflicts"] == true and k.report["removed"]["constant_columns"] == [] and "rank order" in k.report["warnings"][0]


def test_unique_long_ids_do_not_crash(tmp_path):
    f, y, r = table(); u = r.permutation(len(f)); f.insert(0, "code", 2 ** 60 + u); assert normalize(f.drop(columns="status"), y).verdict == "usable"
    f["code"] = f.code.astype(str); f.to_csv(tmp_path / "a.csv", index=False); assert len(np.unique(read_table(tmp_path / "a.csv", **READ).X[:, 0])) == len(f)
    X = np.c_[1e18 + 200.0 * u, f[list("abcd")].to_numpy()]; assert normalize(X, y).verdict == "usable"


def test_a_true_false_column_does_not_change_the_time_split():
    f, y, r = table(); X = f[list("abcd")].copy(); X["t"] = r.uniform(2010, 2013, len(X)); a = normalize(X, y, time="t", easy="keep", **OPT); X["flag"] = r.random(len(X)) > 0.5; b = normalize(X, y, time="t", easy="keep", **OPT)
    assert np.array_equal(a.rows_train, b.rows_train) and np.array_equal(a.rows_test, b.rows_test)


def test_dates_are_read_in_the_right_order_or_refused():
    f, y, r = table(); X = f[list("abcd")]; d = pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(r.integers(0, 360, len(X)), unit="D"))
    true = normalize(X, y, time=d.to_numpy(), easy="keep", **OPT).rows_train
    for form in ("%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S+02:00"): assert np.array_equal(normalize(X, y, time=d.dt.strftime(form).to_numpy(), easy="keep", **OPT).rows_train, true)
    with pytest.raises(ValueError, match="year-month-day"): normalize(X, y, time=d.dt.strftime("%m/%m/%Y").to_numpy(), **OPT)
    with pytest.raises(ValueError, match="year-month-day"): normalize(X, y, time=np.full(len(X), "soon", dtype=object), **OPT)
    with pytest.raises(ValueError, match="true and false"): normalize(X, y, time=y == 1, **OPT)


def test_label_values_must_occur(tmp_path):
    f, y, _ = table(); f.loc[:99, "status"] = "open"; f.loc[N:N + 9, "status"] = "fraud "; p = tmp_path / "a.csv"; f.to_csv(p, index=False)
    with pytest.raises(ValueError, match="'opne'"): read_table(p, "status", normal=["paid", "opne"])
    with pytest.raises(ValueError, match="'viod'"): read_table(p, "status", anomaly=["fraud", "viod"])
    assert read_table(p, "status", anomaly="fraud").y.sum() == A and read_table(p, "status", normal=["paid", "open"]).y.sum() == A


def test_labels_of_arrays_are_checked(tmp_path):
    f, y, _ = table(); X = f[list("abcd")].to_numpy(); p = tmp_path / "a.npz"; np.savez(p, X=X, y=np.where(y == 1, 1.7, 0.9), feature_names=np.array(list("abcd")))
    with pytest.raises(ValueError, match="0 \\(normal\\)"): read_table(p)
    np.savez(p, X=X, y=y, feature_names=np.array(list("abcd"))); assert np.array_equal(read_table(p).y, y) and np.array_equal(read_table(p, anomaly="0").y, 1 - y) and read_table(p, drop=["b"]).columns == list("acd")
    with pytest.raises(ValueError, match="nope"): read_table(p, drop=["nope"])


def test_a_label_called_none(tmp_path):
    f, y, _ = table(); f["status"] = np.where(y == 1, "fraud", "None"); p = tmp_path / "a.csv"; f.to_csv(p, index=False)
    assert read_table(p, "status", anomaly="fraud", normal="None").y.sum() == A
    with pytest.raises(ValueError, match="None"): read_table(p, "status", anomaly="fraud")
    f.loc[3, "status"] = ""; f.to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing labels"): read_table(p, "status", anomaly="fraud", normal="None")


def test_old_files_are_named(tmp_path, capsys):
    f, _, _ = table(); p = tmp_path / "s.csv"; f.to_csv(p, index=False); out = str(tmp_path / "out"); main([str(p), *ARGS, "--out", out]); capsys.readouterr()
    main([str(p), *ARGS, "--out", out, "--audit"]); assert "s.npz was not written by this run" in capsys.readouterr().out and json.load(open(tmp_path / "out" / "report.json"))["written"] == []


def test_names_that_differ_only_in_case():
    assert names(["d/x.csv", "d/X.parquet", "e/X.PARQUET"]) == ["x", "X.parquet", "X.PARQUET_2"]


def test_a_value_never_seen_in_training_is_rare():
    f, y, _ = table(shift=0.3); X = np.c_[f[list("abcd")].to_numpy(), np.zeros(len(f))]; X[N:N + 100, 4] = 1000
    k = normalize(X, y); assert not (k.X_test[:, 4] == 1000).any() and k.report["triviality"]["easy_share"] >= 1 / 3
    Z = np.random.default_rng(0).normal(size=(500, 1)); assert np.allclose(severity(Z, Z, constants=True), severity(Z * 1e-200, Z * 1e-200, constants=True))


def test_one_bad_file_does_not_stop_a_folder(tmp_path, capsys):
    d = tmp_path / "in"; d.mkdir(); f, y, r = table(); f["t"] = r.random(len(f)) > 0.5; f.to_csv(d / "a.csv", index=False); f["t"] = np.arange(len(f)); f.to_csv(d / "b.csv", index=False)
    main([str(d), *ARGS, "--time", "t", "--out", str(tmp_path / "o")]); R = json.load(open(tmp_path / "o" / "report.json"))["datasets"]; assert R["a"]["verdict"] == "not processed" and R["b"]["verdict"] != "not processed"
    with pytest.raises(SystemExit): main([str(d), *ARGS, "--set", "esay=keep"])


def test_audit_with_text_subjects_and_dates():
    f, y, r = table(); X = f[list("abcd")].copy(); X["g"] = [f"c{v}" for v in r.integers(0, 400, len(X))]; tr = r.random(len(X)) < 0.5
    assert audit(X, y, tr, groups="g", **OPT)["own_split"]["test_anomalies"] == int(y[~tr].sum()); X["g"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(len(X)), unit="h"); assert "own_split" in audit(X, y, tr, time="g", **OPT)


def test_limits_missing_values_and_names():
    f, y, _ = table(); X = f[list("abcd")].copy(); assert normalize(X, y, max_rate=1, easy="keep").report["removed"]["by_rate_cap"] == 0
    with pytest.raises(ValueError, match="max_rate"): normalize(X, y, max_rate=0)
    X["n"] = pd.array(np.arange(len(X)) % 7, dtype="Int64"); X.loc[3, "n"] = pd.NA; assert normalize(X, y).report["source"]["missing_values"] == 1
    X["c"] = np.where(y == 1, 5.0, 0.0) + X.a; R = normalize(X, y, easy="keep").report; assert any("column 'c' alone" in q for q in R["reasons"])
    assert check_split(np.zeros((20, 2)), np.ones((8, 2)), np.r_[np.zeros(4), np.ones(4)])["one_feature_auc"] is None
    with pytest.raises(ValueError, match="'s' holds no numbers"): normalize(X.assign(s="x"), y)


def test_rows_that_float32_would_merge_are_reported():
    f, y, _ = table(); X = np.c_[f.a.round(0), 1.6e12 + np.arange(len(f))]; k = normalize(X, y, easy="keep"); assert any("float32" in q for q in k.report["warnings"])
