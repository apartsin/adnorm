"""Known answers: every planted problem must be found in exactly the planted number."""
import csv
import json

import numpy as np
import pytest

from adnorm import Task, anomaly_diversity, check_split, label_values, leak_columns, load_table, normalize, same_columns, same_data, verify
from adnorm.cli import main
from adnorm.flags import id_name

D = 6


def lab(n, a): return np.r_[np.zeros(len(n)), np.ones(len(a))].astype(int)


@pytest.fixture
def data():
    r = np.random.default_rng(1); return r, r.normal(size=(9000, D)), r.normal(size=(900, D))


def test_clean_data_is_left_alone(data):
    _, N, A = data; t = normalize(np.vstack([N, A]), lab(N, A)); R = t.report
    assert t.usable and not R["warnings"] and not R["reasons"] and verify(t) == []
    assert [R["removed"][k] for k in ("copied_normals", "label_conflicts", "repeated_anomalies", "constant_columns", "copied_columns")] == [0, 0, 0, [], []]
    assert R["task"]["train"] == 3600 and R["task"]["test_normals"] == 1200 and 0.40 < R["triviality"]["one_feature_auc"] < 0.60


def test_planted_problems_are_counted_exactly(data):
    _, N, A = data; N2 = np.vstack([N, np.repeat(N[:1], 3000, 0), N[1:101]]); A2 = np.vstack([A, A[:40], N[200:225]])
    X = np.vstack([N2, A2]); X = np.column_stack([X, np.full(len(X), 7.0), X[:, 0]]); X[500, 2] = np.nan; X[501, 3] = np.inf
    t = normalize(X, lab(N2, A2)); q = t.report["removed"]
    assert (q["copied_normals"], q["repeated_anomalies"], q["label_conflicts"], q["constant_columns"], q["copied_columns"]) == (3100, 40, 25, [6], [7])
    assert t.report["source"]["missing_values"] == 2 and t.usable and verify(t) == []
    kept = normalize(X, lab(N2, A2), normal_copies="keep"); assert any("one row makes up" in w for w in kept.report["warnings"])
    cap = normalize(X, lab(N2, A2), normal_copies="cap", max_normals=None); al = np.vstack([cap.X_train, cap.X_val, cap.test_normals])
    assert np.unique(al, axis=0, return_counts=True)[1].max() / len(al) <= 0.0101


def test_conflicts_are_checked_against_every_normal(data):
    _, N, A = data; A2 = np.vstack([A, N[:600]]); X = np.vstack([N, A2])
    assert normalize(X, lab(N, A2)).report["removed"]["label_conflicts"] == 600
    assert normalize(X, lab(N, A2), preset="adreal").report["removed"]["label_conflicts"] < 600


def test_large_numbers_are_not_merged(data):
    r, N, A = data; X = np.vstack([N, A]); X[:, 0] = 1.6e12 + np.arange(len(X)); X[:, 1:] = np.round(X[:, 1:])   # a millisecond clock
    t = normalize(X, lab(N, A), easy="keep"); assert t.report["source"]["copied_normal_rows"] == 0 and t.report["removed"]["label_conflicts"] == 0
    assert any("float32" in w for w in t.report["warnings"])
    assert normalize(X, lab(N, A), preset="adreal", easy="keep").report["source"]["copied_normal_rows"] > 0


def test_trivial_datasets_are_rejected(data):
    r, N, A = data; X = np.vstack([N, A])
    far = normalize(np.vstack([N, A + 9]), lab(N, A)); assert far.verdict == "too trivial" and "rarity" in far.report["reasons"][0]
    code = np.r_[r.integers(0, 3, len(N)), np.full(len(A), 1)]                    # the anomalies' code is common among normals: AUC about 0.83, usable
    assert normalize(np.column_stack([X, code]), lab(N, A)).usable
    gap = np.r_[r.choice([-1.0, 1.0], len(N)) * r.uniform(1, 2, len(N)), r.uniform(-0.5, 0.5, len(A))]   # anomalies sit between two groups of normals
    t = normalize(np.column_stack([X, gap]), lab(N, A), easy="keep"); assert t.verdict == "too trivial" and t.report["triviality"]["best_feature"] == D and t.report["triviality"]["one_feature_auc"] > 0.99
    mark = normalize(np.column_stack([X, np.r_[r.integers(0, 3, len(N)), np.full(len(A), 3)]]), lab(N, A), easy="keep")
    assert mark.verdict == "too trivial" and mark.report["triviality"]["marker_share"] == 1.0
    assert normalize(np.column_stack([X, gap]), lab(N, A), easy="keep", max_one_feature_auc=None, max_easy=1.1).usable


def test_one_axis_after_rotation_is_rejected():
    r = np.random.default_rng(5); n, a = 9000, 900; s = np.r_[r.normal(0, 3, n), r.normal(0, 3, a)]; Z = r.normal(size=(n + a, D)); e = np.r_[r.choice([-1, 1], n), np.zeros(a)] + r.normal(0, .15, n + a)
    Z[:, 0] = s; Z[:, 1] = 2 * e; Q = np.linalg.qr(r.normal(size=(D, D)))[0]; X, y = Z @ Q, np.r_[np.zeros(n), np.ones(a)].astype(int)   # solved by one rotated axis, by no column
    t = normalize(X, y, easy="keep"); v = t.report["triviality"]; print(v)
    assert v["one_feature_auc"] < 0.95 <= v["one_axis_auc"] and t.verdict == "too trivial" and "principal component" in t.report["reasons"][-1]
    assert normalize(X, y).verdict == "too trivial"


def test_noise_is_not_called_trivial():
    r = np.random.default_rng(3); N, A = r.normal(size=(3000, 400)), r.normal(size=(150, 400))   # many features, few anomalies: chance must not look like signal
    t = normalize(np.vstack([N, A]), lab(N, A), easy="keep"); assert t.report["triviality"]["one_feature_auc"] < 0.65 and t.usable


def test_small_data(data):
    _, N, A = data; t = normalize(np.vstack([N[:500], A[:60]]), lab(N[:500], A[:60])); assert t.verdict == "too small" and len(t.report["reasons"]) == 2


def test_two_stage_option_removes_easy_normals(data):
    _, N, A = data; t = normalize(np.vstack([N, A]), lab(N, A), easy="drop-both"); n = t.report["removed"]["easy_normals"]
    assert 100 < n < 260 and len(t.X_val) + len(t.test_normals) + n == 2400


def test_verify_catches_each_defect(data):
    _, N, A = data; g = normalize(np.vstack([N, A]), lab(N, A)); tr = g.X_train[:1]
    def make(extra, lab_): return Task(g.X_train, g.X_val, np.vstack([g.X_test, extra]), np.r_[g.y_test, lab_])
    for t, msg in ((make(tr, 0), "two parts"), (make(tr, 1), "equals a normal"), (make(g.test_anomalies[:1], 1), "repeated"), (make(tr * np.nan, 0), "missing")):
        assert any(msg in v for v in verify(t))
    assert any("cap" in v for v in verify(Task(g.X_train, g.X_val, np.vstack([g.test_normals[:50], g.test_anomalies]), np.r_[np.zeros(50, int), np.ones(len(g.test_anomalies), int)])))


def test_check_split(data):
    _, N, A = data; T = np.vstack([N[5000:6000], N[:20], A[:100], A[:7], N[30:33]]); y = np.r_[np.zeros(1020), np.ones(110)]
    c = check_split(N[:5000], T, y); assert (c["test_normals_also_in_training"], c["repeated_test_anomalies"], c["anomalies_equal_to_a_normal"], c["test_anomalies_also_in_training"]) == (20, 7, 3, 3)


def test_same_data_finds_reordered_copies(data):
    r, N, _ = data; q = same_data({"a": N[:3000], "b": N[r.permutation(3000)][:, r.permutation(D)], "c": r.normal(size=(3000, D))}); assert q == [("a", "b", 1.0)]


def test_same_input_same_output_and_row_order_of_labels(data, tmp_path):
    _, N, A = data; X, y = np.vstack([N, A]), lab(N, A); a, b = normalize(X, y), normalize(X.copy(), y.astype(float))
    assert a.report["fingerprint"] == b.report["fingerprint"] != normalize(X, y, seed=1).report["fingerprint"]
    a.save(tmp_path / "t.npz"); c = Task.load(tmp_path / "t.npz"); assert c.fingerprint() == a.report["fingerprint"] and c.report == json.loads(json.dumps(a.report))


@pytest.mark.parametrize("X,y,kw", [(np.ones((50, 2)), np.zeros(50), {}), (np.ones((50, 2)), np.full(50, 2), {}), (np.ones((50, 2)), np.zeros(5), {}),
                                    (np.ones((50, 2)), np.r_[np.zeros(40), np.ones(10)], {}), (np.eye(50), np.r_[np.zeros(40), np.ones(10)], {"easy": "maybe"})])
def test_bad_input_is_refused(X, y, kw):
    with pytest.raises(ValueError): normalize(X, y, **kw)


def test_command_line(data, tmp_path, capsys):
    r, N, A = data; X, y = np.vstack([N, A]), lab(N, A); d, o = tmp_path / "in", tmp_path / "out"; d.mkdir()
    np.savez(d / "good.npz", X=X, y=y); np.savez(d / "far.npz", X=np.vstack([N[::-1], A + 9]), y=y); (d / "junk.csv").write_text("a,b\n1,2\n")
    with open(d / "text.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["v", "colour", "label"]); w.writerows([q, c, l] for q, c, l in zip(r.normal(size=50), ["red", "", "blue", "red", "blue"] * 10, ["ok"] * 40 + ["bad"] * 10))
    T, yy, cols = load_table(d / "text.csv", anomaly="bad"); assert cols == ["v", "colour"] and yy.sum() == 10 and np.isnan(T[:, 1]).sum() == 10 and set(T[:, 1][~np.isnan(T[:, 1])]) == {0, 1}
    assert main([str(d), "--out", str(o)]) == 1; s = {q["dataset"]: q["verdict"] for q in csv.DictReader(open(o / "summary.csv"))}
    assert s["good"] == "usable" and s["far"] == "too trivial" and s["junk"] == "not processed" and (o / "good.npz").exists() and not (o / "far.npz").exists()
    assert "SAME DATA" in capsys.readouterr().out and main([str(d / "good.npz"), "--set", "easy=keep"]) == 0


# ------------------------------------------------------------------ warnings added in 0.3.0
def test_identifier_names():
    for n in ("customer_id", "EmployeeID", "InspectionUID", "matchId", "id_student", "PO Number", "Unnamed: 0", "index", "License #", "proc_pid", "CustomerKey"): assert id_name(n), n
    for n in ("Number Of Nuclei", "Infection Index", "num_correct", "width", "humidity", "Total Nuclei Intensity", "paid", "zip_code", "no_smoking", "139214", "Eye movement type index"): assert not id_name(n), n


def test_identifiers_are_named_and_dropped_on_request(data):
    r, N, A = data; X, y = np.vstack([N, A]), lab(N, A); n = len(X); Z = np.column_stack([X, r.permutation(n), r.integers(0, 5000, n), r.integers(0, 4, n)]); names = [f"v{j}" for j in range(D)] + ["counter", "customer_id", "type_id"]
    w = normalize(Z, y, columns=names); assert w.report["identifiers"]["columns"] == [D, D + 1] and w.report["removed"]["id_columns"] == [] and w.report["task"]["features"] == D + 3
    assert any("'counter', 'customer_id' look like identifiers" in q for q in w.report["warnings"])
    assert normalize(Z, y).report["identifiers"]["columns"] == [D]                # without names only the row number is found
    k = normalize(Z, y, columns=names, id_columns="drop"); assert k.report["removed"]["id_columns"] == [D, D + 1] and k.report["task"]["features"] == D + 1
    assert k.fingerprint() == normalize(np.delete(Z, [D, D + 1], axis=1), y).fingerprint()
    with pytest.raises(ValueError): normalize(Z, y, columns=names[:3])


def test_copies_with_new_ids_are_found_once_the_ids_are_dropped(data):
    _, N, A = data; X = np.vstack([N, N[:500], A]); y = lab(np.vstack([N, N[:500]]), A); Z = np.column_stack([np.arange(len(X)), X])
    assert normalize(Z, y).report["removed"]["copied_normals"] == 0 and normalize(Z, y, id_columns="drop").report["removed"]["copied_normals"] == 500


def test_repeated_subjects(data):
    r, N, A = data; X, y = np.vstack([N, A]), lab(N, A); own = np.r_[r.integers(0, 900, len(N)), 900 + r.integers(0, 90, len(A))]; mixed = r.integers(0, 400, len(X))
    a = normalize(np.column_stack([X, own]), y, columns=[*"abcdef", "patient_id"], max_one_feature_auc=None); assert a.report["identifiers"]["one_label_per_value"] == [D] and any("one subject" in w for w in a.report["warnings"])
    b = normalize(np.column_stack([X, mixed]), y, columns=[*"abcdef", "patient_id"]); assert b.report["identifiers"] == {"columns": [D], "one_label_per_value": []}


def test_anomaly_diversity():
    r = np.random.default_rng(1); N = r.normal(size=(2000, D)); g = lambda c, s, n: r.normal(size=(n, D)) * s + c
    one, like, four = anomaly_diversity(N, g(2, .3, 400)), anomaly_diversity(N, g(0, 1, 400)), anomaly_diversity(N, np.vstack([g(3 * np.array(c), .3, 100) for c in ([1, 1, 1, 1, 1, 1], [-1, 1, -1, 1, -1, 1], [1, -1, -1, 1, 1, -1], [-1, -1, 1, -1, 1, 1])]))
    assert one["spread"] < 0.4 and one["groups"] == 1 and 0.9 < like["spread"] < 1.1 and like["groups"] == 1 and four["groups"] == 4
    assert anomaly_diversity(N, N[:5]) == {"spread": None, "groups": None}
    A = np.random.default_rng(2).normal(size=(400, D)) * .25 + .8; t = normalize(np.vstack([np.random.default_rng(3).normal(size=(6000, D)), A]), np.r_[np.zeros(6000), np.ones(400)].astype(int), easy="keep", max_one_feature_auc=None); assert any("one tight cluster" in w for w in t.report["warnings"])


def test_new_checks_change_neither_data_nor_verdict(data):
    _, N, A = data; X, y = np.vstack([N, A]), lab(N, A); a, b = normalize(X, y), normalize(X, y, diversity=False, columns=["row id", *"bcdef"])
    assert a.fingerprint() == b.fingerprint() and a.verdict == b.verdict and b.report["diversity"]["groups"] is None


def test_same_columns_finds_versions_of_one_source():
    r = np.random.default_rng(4); S = r.gamma(2, 1, size=(6000, 8)) * np.arange(1, 9) + np.arange(8) * 3; U = r.normal(size=(5000, 8)) * 4 + 1
    q = same_columns({"a": S[:, :7], "b": np.column_stack([S[r.permutation(6000)[:5500]][:, [5, 3, 1, 0, 2, 7]], r.normal(size=5500)]), "c": U}); assert [p[:2] for p in q] == [("a", "b")] and q[0][2] >= 0.7


def test_command_line_reports_labels_and_drops_ids(data, tmp_path, capsys):
    _, N, A = data; X, y = np.vstack([N, A]), lab(N, A); f = tmp_path / "claims.csv"
    with open(f, "w", newline="") as h:
        w = csv.writer(h); w.writerow(["claim_id", *"abcdef", "status"]); w.writerows([i * 7, *map(float, x), ("fraud" if q else ("paid", "open")[i % 2])] for i, (x, q) in enumerate(zip(X, y)))
    assert label_values(f, "status", "fraud") == {"column": "status", "anomaly": "fraud", "normal": {"paid": 0.5, "open": 0.5}, "normal_values": 2}
    assert main([str(f), "--label", "status", "--anomaly", "fraud", "--drop-ids", "--out", str(tmp_path / "o")]) == 0; out = capsys.readouterr().out
    assert "status = fraud against paid (50%), open (50%)" in out and "'claim_id' looks like an identifier and was removed" in out
    R = json.load(open(tmp_path / "o" / "report.json"))["datasets"]["claims"]; assert R["removed"]["id_columns"] == [0] and R["label"]["anomaly"] == "fraud"


# ------------------------------------------------------------------ leak checks added in 0.4.0
def test_label_computed_from_two_columns(data):
    r, N, A = data; n = len(N) + len(A); X = np.vstack([N, A]); goal = r.lognormal(8, 1, n); y = lab(N, A); share = np.where(y == 1, r.uniform(.2, .99, n), r.uniform(1.0, 2.5, n)); Z = np.column_stack([X, goal, goal * share]); names = [*"abcdef", "goal", "pledged"]
    w = normalize(Z, y, columns=names); assert [p[:2] for p in w.report["leaks"]["pairs"]] == [[D, D + 1]] and any("'goal' and 'pledged' gives the label away" in q for q in w.report["warnings"]) and w.report["task"]["features"] == D + 2
    k = normalize(Z, y, columns=names, leaks="drop"); assert len(k.report["removed"]["leak_columns"]) == 1 and k.report["removed"]["leak_columns"][0] in (D, D + 1) and k.report["task"]["features"] == D + 1
    assert normalize(np.delete(Z, k.report["removed"]["leak_columns"], axis=1), y).report["leaks"] == {"one_label_columns": [], "pairs": []}
    assert k.fingerprint() == normalize(np.delete(Z, k.report["removed"]["leak_columns"], axis=1), y).fingerprint()


def test_a_subject_behind_an_innocent_name(data):
    r, N, A = data; X, y = np.vstack([N, A]), lab(N, A); own = np.r_[r.integers(0, 900, len(N)), 900 + r.integers(0, 90, len(A))]; secs = r.gamma(3, 100, 990); mixed = r.integers(0, 400, len(X))
    Z = np.column_stack([X, secs[own], mixed]); names = [*"abcdef", "answering time", "batch"]; w = normalize(Z, y, columns=names)
    assert w.report["leaks"]["one_label_columns"] == [D] and w.report["identifiers"]["columns"] == [] and any("'answering time'" in q and "one label" in q for q in w.report["warnings"])
    assert normalize(Z, y, columns=names, leaks="drop").report["removed"]["leak_columns"] == [D]


def test_ordinary_signals_are_not_leaks(data):
    _, N, A = data; r = np.random.default_rng(7); X, y = np.vstack([N, A]), lab(N, A); s = np.column_stack([X, r.normal(size=len(X)) + 2.5 * y, r.normal(size=len(X)) - 1.5 * y, r.integers(0, 6, len(X))])
    assert leak_columns(s, y) == ([], [], []) and leak_columns(X, y) == ([], [], [])
    a, b = normalize(X, y), normalize(X, y, leaks="ignore"); assert a.fingerprint() == b.fingerprint() and a.verdict == b.verdict
