"""Version 0.6.2: one test for every bug found by an outside review of 0.6.1."""
import numpy as np
import pandas as pd
import pytest

from adnorm import anomaly_diversity, id_columns, leak_columns, normalize, read_table
from adnorm.io import normalize_table
from adnorm.values import times


def table(n=4000, rate=0.1, seed=0, k=5):
    r = np.random.default_rng(seed); return r.normal(size=(n, k)), (r.random(n) < rate).astype(int)


def write(p, X, y, copies=1):
    f = pd.DataFrame(X, columns=[f"f{j}" for j in range(X.shape[1])]); f["label"] = y; pd.concat([f] * copies).to_csv(p, index=False); return p


def test_labels_1_and_minus_1_need_a_name(tmp_path):
    X, y = table(3000, 0.3); p = write(tmp_path / "a.csv", X, np.where(y == 1, -1, 1))
    with pytest.raises(ValueError, match="scikit-learn"): read_table(p)
    assert np.array_equal(read_table(p, anomaly="-1").y, y) and np.array_equal(read_table(p, anomaly=1).y, 1 - y) and np.array_equal(read_table(p, normal=1).y, y)
    k = normalize_table(read_table(p, anomaly=-1)); assert (y[k.rows_train] == 0).all()
    q = write(tmp_path / "b.csv", X, y); assert np.array_equal(read_table(q).y, y)


def test_more_anomalies_than_normals_is_reported():
    X, y = table(3000, 0.7); assert any("right way round" in w for w in normalize(X, y).report["warnings"])
    X, y = table(3000, 0.3); assert not any("right way round" in w for w in normalize(X, y).report["warnings"])


@pytest.mark.parametrize("copies", [1, 2, 3])
def test_repeated_rows_are_not_a_leak(tmp_path, copies):
    X, y = table(); t = read_table(write(tmp_path / "a.csv", X, y, copies)); k = normalize_table(t, leaks="drop")
    assert not k.report["warnings"] and k.report["leaks"] == {"one_label_columns": [], "pairs": []} and k.X_train.shape[1] == 5


def test_repeated_rows_with_a_row_number_are_not_a_leak():
    X, y = table(); X, y = np.vstack([X, X]), np.r_[y, y]; k = normalize(np.c_[np.arange(len(X)), X], y, columns=["row", *"abcde"])
    assert k.report["leaks"]["one_label_columns"] == [] and [1] != k.report["identifiers"]["columns"] == [0]


def test_a_real_subject_column_is_still_found():
    r = np.random.default_rng(0); s = r.integers(0, 300, 4000); y = (s < 100).astype(int); where = r.normal(size=300); X = np.c_[where[s], r.normal(size=(4000, 3))]
    assert normalize(X, y).report["leaks"]["one_label_columns"] == [0]
    X2, y2 = np.vstack([X, X]), np.r_[y, y]; assert normalize(X2, y2).report["leaks"]["one_label_columns"] == [0]


@pytest.mark.parametrize("make", [lambda v: f"{v:,}", lambda v: f"${v}", lambda v: f"{v % 100}%", lambda v: f"{v / 100:.2f}".replace(".", ","), lambda v: f"{v} kg"])
def test_numbers_written_as_text_are_reported(tmp_path, make):
    r = np.random.default_rng(0); f = pd.DataFrame({"amount": [make(int(v)) for v in r.integers(1000, 9999999, 200)], "label": [0, 1] * 100}); f.to_csv(tmp_path / "a.csv", index=False)
    assert any("'amount' looks like numbers" in w for w in read_table(tmp_path / "a.csv").notes)


@pytest.mark.parametrize("words", [["A12", "B7", "C9"], ["2024-01-02", "2024-01-03", "2023-11-05"], ["5A", "6B", "7C"], ["red", "blue", "7"], ["1.2.3.4", "8.8.8.8", "9.9.9.9"], ["01.02.2024", "03.04.2024", "05.06.2023"]])
def test_ordinary_text_is_not_reported(tmp_path, words):
    f = pd.DataFrame({"a": words * 40, "label": [0, 1] * 60}); f.to_csv(tmp_path / "a.csv", index=False); assert read_table(tmp_path / "a.csv").notes == []


def test_infinity_with_zero_filling_says_what_to_do():
    X, y = table(3000, 0.3); X[:21, 0] = np.inf
    with pytest.raises(ValueError, match="missing='median'"): normalize(X, y, missing="zero")
    assert normalize(X, y).verdict


def test_helpers_accept_frames_and_missing_values():
    X, y = table(2000); f = pd.DataFrame(X, columns=list("abcde")); f["customer_id"] = np.arange(2000) * 7; a = f.to_numpy()
    assert id_columns(f, list(f)) == id_columns(a, list(f)) == [5] and leak_columns(f, pd.Series(y)) == leak_columns(a, y)
    assert anomaly_diversity(f[y == 0], f[y == 1]) == anomaly_diversity(a[y == 0], a[y == 1])
    f.iloc[::9, 1] = np.nan; assert anomaly_diversity(f[y == 0], f[y == 1])["spread"] > 0 and id_columns(f, list(f)) == [5]


def test_clear_messages(tmp_path):
    with pytest.raises(ValueError, match="without a date"): times(["10:20", "11:30", "09:05"])
    assert len(times(["2024-01-02 10:20", "2024-01-03 11:30"])) == 2
    p = tmp_path / "a.csv"; p.write_text("a;label\n1;0\n2;1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="commas"): read_table(p)
    p.write_bytes("café,label\n1,0\n2,1\n".encode("latin-1"))
    with pytest.raises(ValueError, match="UTF-8"): read_table(p)
