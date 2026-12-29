"""Version 0.6.1: one test for every bug found by an outside review of 0.6.0."""
import datetime
import io
import json
import sys

import numpy as np
import pandas as pd
import pytest

from adnorm import check_split, normalize, normalize_table, read_table
from adnorm.cli import main
from adnorm.values import subjects, times

B = 2 ** 53


def put(p, text): p.write_text(text, encoding="utf-8"); return p


def big(n=3000, a=300, seed=0):
    r = np.random.default_rng(seed); y = np.r_[np.zeros(n, int), np.ones(a, int)]; X = r.normal(size=(n + a, 4)); X[n:] += 0.7; return X, y, r


def test_a_separator_at_the_end_of_the_rows_is_refused(tmp_path):
    with pytest.raises(ValueError, match="more fields"): read_table(put(tmp_path / "a.csv", "label,a,b\n0,1,5,\n1,0,6,\n0,1,7,\n"))
    assert read_table(put(tmp_path / "b.csv", "label,a,b\n0,1,5\n1,0,6\n0,1,7\n")).y.tolist() == [0, 1, 0]


def test_long_whole_numbers_with_gaps_text_or_arrays(tmp_path):
    t = read_table(put(tmp_path / "a.csv", f"label,a\n0,{B}\n1,{B + 1}\n0,\n")); assert t.X[0, 0] < t.X[1, 0] and np.isnan(t.X[2, 0]) and "rank order" in t.notes[0]
    t = read_table(put(tmp_path / "b.csv", f"label,a\n0,{B}\n1,{B + 1}\n0,x\n0,y\n")); assert len(set(t.X[:, 0])) == 4
    np.savez(tmp_path / "c.npz", X=np.array([[B], [B + 1], [5]]), y=[0, 1, 0]); t = read_table(tmp_path / "c.npz"); assert len(set(t.X[:, 0])) == 3 and "rank order" in t.notes[0]
    from adnorm.values import to_array
    assert len(set(to_array(np.array([[B], [B + 1], [5]], dtype=object))[0][:, 0])) == 3


def test_one_gap_does_not_remove_distinct_anomalies(tmp_path):
    n, a = 3000, 600; X, y, r = big(n, a); v = [str(2 ** 60 + int(i)) for i in r.permutation(n + a)]; v[7] = ""
    f = pd.DataFrame({"label": y, "code": v}); f.to_csv(tmp_path / "a.csv", index=False); assert normalize_table(read_table(tmp_path / "a.csv"), easy="keep").report["removed"]["label_conflicts"] == 0


def test_years_of_two_digits_are_refused():
    with pytest.raises(ValueError, match="two digits"): times(np.array(["24-01-02", "23-05-07"], dtype=object))
    with pytest.raises(ValueError, match="two digits"): times(np.array(["2024-01-02", "31/12/23"], dtype=object))


def test_one_subject_in_any_spelling():
    assert len(set(subjects([7, 7.0, "7", "007", " 7 "]))) == 1 and len(set(subjects(np.array(["C1", "C1 ", "C2"])))) == 2
    X, y, r = big(); g = r.integers(0, 300, len(X))
    for w in ([int(v) if i % 2 else f"{v:03d}" for i, v in enumerate(g)], np.array([f"C{v}" + " " * (i % 2) for i, v in enumerate(g)]), np.r_[g[:1000].astype(float), g[1000:].astype(str)]):
        k = normalize(X, y, groups=w, easy="keep", min_normals=200, min_anomalies=20); assert not set(g[np.r_[k.rows_train, k.rows_val]]) & set(g[k.rows_test])


def test_check_split_checks_its_input():
    X, y, _ = big(); a, b, u = X[:1000], X[2000:].copy(), y[2000:]
    with pytest.raises(ValueError, match="0 \\(normal\\)"): check_split(a, b, np.where(u == 1, -1, 1))
    with pytest.raises(ValueError, match="one label per row"): check_split(a, b, u[:-1])
    b[u == 1, 0] += 9; want = check_split(a, b, u)["one_feature_auc"]; b[3, 0] = np.nan; assert abs(check_split(a, b, u)["one_feature_auc"] - want) < 0.01
    f, h = pd.DataFrame(a, columns=list("abcd")), pd.DataFrame(b, columns=list("abcd"))
    with pytest.raises(ValueError, match="different columns"): check_split(f, h[list("bacd")], u)


def test_none_as_a_category_and_as_a_missing_number(tmp_path):
    t = read_table(put(tmp_path / "a.csv", "label,r,n\n0,None,1.5\n1,High,NA\n0,Low,NaN\n0,Low,2\n")); assert len(set(t.X[:, 0])) == 3 and "'None'" in t.notes[0]
    assert np.isnan(t.X[1:3, 1]).all() and t.X[0, 1] == 1.5 and t.X[3, 1] == 2
    with pytest.raises(ValueError, match="missing labels"): read_table(put(tmp_path / "b.csv", "label,a\n0,1\n1,2\nNA,3\n"))
    t = read_table(put(tmp_path / "c.csv", "label,a\n0,1\n1,2\nNA,3\n"), anomaly=["1", "NA"], normal="0"); assert t.y.tolist() == [0, 1, 1]


def test_array_files_are_checked(tmp_path):
    X = np.arange(12.0).reshape(6, 2); a, b = tmp_path / "a.npz", tmp_path / "b.npz"; np.savez(a, X=X, y=[0, 0, 1, 0, 0, 1], feature_names=["a", "b"]); np.savez(b, X=X[:, ::-1], y=[0, 0, 1, 0, 0, 1], feature_names=["b", "a"])
    t = read_table(a, test=b); assert np.array_equal(t.X[:6], t.X[6:])
    np.savez(a, train=X[:3], test=X[3:], train_labels=[0] * 5, test_labels=[1])
    with pytest.raises(ValueError, match="labels"): read_table(a)
    np.savez(a, X=X, y=[0, 0, 2, 0, 0, np.nan])
    with pytest.raises(ValueError, match="missing labels"): read_table(a, anomaly="2")
    np.savez(a, X=X, y=[0, 0, 1, 0, 0, 1], feature_names=["a", "a"])
    with pytest.raises(ValueError, match="two columns"): read_table(a)


def test_sparse_matlab_arrays(tmp_path):
    from scipy.io import savemat
    from scipy.sparse import csc_matrix
    X = np.eye(5); savemat(tmp_path / "a.mat", {"X": csc_matrix(X), "y": [0, 0, 0, 1, 1]}); assert np.array_equal(read_table(tmp_path / "a.mat").X, X)


def test_repeated_names_exact_numbers_and_empty_files(tmp_path):
    with pytest.raises(ValueError, match="two columns are called 'label'"): read_table(put(tmp_path / "a.csv", "label,label,a\n0,1,5\n1,0,6\n"))
    with pytest.raises(ValueError, match="empty"): read_table(put(tmp_path / "b.csv", ""))
    v = np.random.default_rng(0).random(3000); f = pd.DataFrame({"label": 0, "a": v}); f.loc[0, "label"] = 1; f.to_csv(tmp_path / "c.csv", index=False); assert np.array_equal(read_table(tmp_path / "c.csv").X[:, 0], v)


def test_dates_and_fine_times(tmp_path):
    d = [datetime.date(2020, 1, 1 + i) for i in range(4)]; t = pd.to_datetime([1_600_000_000_000_000_000 + 100 * i for i in range(4)]); pd.DataFrame({"label": [0, 0, 0, 1], "d": d, "t": t}).to_parquet(tmp_path / "a.parquet")
    q = read_table(tmp_path / "a.parquet"); assert np.array_equal(np.diff(q.X[:, 0]), [86400] * 3) and len(set(q.X[:, 1])) == 4


def test_a_workbook_with_two_sheets_is_refused(tmp_path):
    f = pd.DataFrame({"label": [0, 1], "a": [1, 2]}); p = tmp_path / "a.xlsx"
    with pd.ExcelWriter(p) as w: f.to_excel(w, sheet_name="one", index=False); f.to_excel(w, sheet_name="two", index=False)
    with pytest.raises(ValueError, match="2 sheets"): read_table(p)
    f.to_excel(p, index=False); assert read_table(p).y.tolist() == [0, 1]


def test_clear_messages(tmp_path):
    p = put(tmp_path / "a.csv", "label,a\n0,1\n1,2\n0,3\n")
    with pytest.raises(ValueError, match="cannot read 't.txt'"): read_table(p, test=put(tmp_path / "t.txt", "x"))
    with pytest.raises(ValueError, match="label column"): read_table(p, groups="label")
    assert read_table(p, anomaly=np.int64(1)).y.tolist() == [0, 1, 0]


def test_a_console_without_the_letters_does_not_stop_the_run(tmp_path, monkeypatch):
    X, y, _ = big(); f = pd.DataFrame(X, columns=list("abcd")); f["label"] = np.where(y == 1, "欺诈", "正常"); f.to_csv(tmp_path / "a.csv", index=False, encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252")); main([str(tmp_path / "a.csv"), "--anomaly", "欺诈", "--out", str(tmp_path / "o")])
    assert "a" in json.load(open(tmp_path / "o" / "report.json", encoding="utf-8"))["datasets"]
