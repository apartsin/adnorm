"""Version 0.5.0: every file format gives the same table, exports give the task back, and the HTML says what the report says."""
import csv
import json
import re
from html import unescape
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest

from adnorm import Task, html_index, html_report, load_table, normalize, normalize_table, read_table
from adnorm.cli import main
from adnorm.io import FORMATS, ending, stem

N, A = 5000, 500


@pytest.fixture(scope="module")
def frame():
    r = np.random.default_rng(11); f = pd.DataFrame(r.normal(size=(N + A, 4)), columns=["amount", "age", "rate", "score"]); f["colour"] = np.array(["red", "blue", "green"])[r.integers(0, 3, N + A)]
    f.loc[3, "age"] = np.nan; f["status"] = np.r_[np.array(["paid", "open"])[r.integers(0, 2, N)], np.array(["fraud", "stolen"])[r.integers(0, 2, A)]]; return f.sample(frac=1, random_state=0, ignore_index=True)


def arff(f, path):
    kinds = {"colour": "{blue,green,red}", "status": "{fraud,open,paid,stolen}"}
    with open(path, "w") as h:
        h.write("@relation t\n" + "".join(f"@attribute {c} {kinds.get(c, 'numeric')}\n" for c in f) + "@data\n")
        for q in f.itertuples(index=False): h.write(",".join("?" if v != v else str(v) for v in q) + "\n")


WRITE = {".csv": lambda f, p: f.to_csv(p, index=False), ".csv.gz": lambda f, p: f.to_csv(p, index=False), ".csv.zip": lambda f, p: f.to_csv(p, index=False), ".tsv": lambda f, p: f.to_csv(p, index=False, sep="\t"),
         ".parquet": lambda f, p: f.to_parquet(p, index=False), ".xlsx": lambda f, p: f.to_excel(p, index=False), ".arff": arff}
NEEDS = {".parquet": "pyarrow", ".xlsx": "openpyxl"}


@pytest.mark.parametrize("e", WRITE)
def test_every_table_format_gives_the_same_table(frame, tmp_path, e):
    if e in NEEDS: pytest.importorskip(NEEDS[e])
    f = frame.head(1500); p = tmp_path / ("t.x" + e); WRITE[e](f, p); t = read_table(p, "status", ["fraud", "stolen"]); assert ending(p) == e and stem(p) == "t.x"
    code = f.colour.map({"blue": 0, "green": 1, "red": 2}).to_numpy(float); assert t.columns == ["amount", "age", "rate", "score", "colour"] and (t.X[:, 4] == code).all()
    np.testing.assert_allclose(t.X[:, :4], f.iloc[:, :4].to_numpy(), rtol=1e-12); assert (t.y == f.status.isin(["fraud", "stolen"])).all() and (t.rows == np.arange(1500)).all()


def test_array_formats(tmp_path):
    from scipy.io import savemat
    r = np.random.default_rng(0); X, y = r.normal(size=(300, 3)), np.r_[np.zeros(250), np.ones(50)]; savemat(tmp_path / "a.mat", {"X": X, "y": y[:, None]}); np.savez(tmp_path / "a.npz", X=X, y=y, feature_names=["p", "q", "r"])
    np.savez(tmp_path / "s.npz", train=X[:200], test=X[200:], train_labels=y[:200], test_labels=y[200:]); a, b, s = (read_table(tmp_path / n) for n in ("a.mat", "a.npz", "s.npz"))
    assert all((t.X == X).all() and (t.y == y).all() for t in (a, b, s)) and b.columns == ["p", "q", "r"] and a.is_train is None and s.is_train.sum() == 200
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "v73.mat", "w", userblock_size=512) as f: f["X"], f["y"] = X.T, y[None, :]
    with open(tmp_path / "v73.mat", "r+b") as f: f.write(b"MATLAB 7.3 MAT-file".ljust(124) + b"\x00\x02IM")
    v = read_table(tmp_path / "v73.mat"); assert (v.X == X).all() and (v.y == y).all()


def test_which_labels_count(frame, tmp_path):
    p = tmp_path / "t.csv"; frame.to_csv(p, index=False); s = frame.status
    assert (read_table(p, "status", normal=["paid", "open"]).y == s.isin(["fraud", "stolen"])).all()
    t = read_table(p, "status", "fraud", ["paid"]); left = np.flatnonzero(s.isin(["open", "stolen"])); assert (t.left_out == left).all() and t.y.sum() == (s == "fraud").sum() and len(t.y) == len(s) - len(left)
    k = normalize_table(t); f = k.removed_frame(); assert (f[f.reason == "other_label"].source_row == left).all() and k.report["removed"]["other_labels"] == len(left)
    raw = frame.iloc[k.rows_train]; assert (raw.status == "paid").all() and np.allclose(k.X_train[:, 0], raw.amount, rtol=1e-12) and len(f) + len(k.to_frame()) == len(frame)
    with pytest.raises(ValueError, match="both"): read_table(p, "status", "fraud", ["fraud"])


def test_training_and_test_file(frame, tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"; frame[:3000].to_csv(a, index=False); frame[3000:].to_csv(b, index=False); frame.to_csv(tmp_path / "all.csv", index=False)
    t, w = read_table(a, "status", ["fraud", "stolen"], test=b), read_table(tmp_path / "all.csv", "status", ["fraud", "stolen"]); assert np.array_equal(t.X, w.X, equal_nan=True) and t.is_train.sum() == 3000 and w.is_train is None
    frame.rename(columns={"age": "years"}).to_csv(b, index=False)
    with pytest.raises(ValueError, match="different columns"): read_table(a, "status", "fraud", test=b)


@pytest.mark.parametrize("name,text,kw,msg", [("t.txt", "a", {}, "supported"), ("t.csv", "a,b\n1,2\n", {}, "no label column"), ("t.csv", "a,label\n1,\n2,1\n", {}, "missing labels"), ("t.csv", "a,label\n1,1\n", {"groups": "who"}, "no groups column"), ("t.csv", "a,label\n1,1\n", {"drop": ["z"]}, "no drop column")])
def test_unreadable_files_say_why(tmp_path, name, text, kw, msg):
    (tmp_path / name).write_text(text)
    with pytest.raises(ValueError, match=msg): read_table(tmp_path / name, **kw)


def test_exports(frame, tmp_path):
    pytest.importorskip("pyarrow"); t = normalize(frame.drop(columns=["status", "colour"]), frame.status.isin(["fraud", "stolen"])); c, q = tmp_path / "t.csv", tmp_path / "t.parquet"; t.export(c); t.export(q); t.export(tmp_path / "t.npz")
    for f in (pd.read_csv(c, float_precision="round_trip"), pd.read_parquet(q)):
        assert list(f.columns) == ["amount", "age", "rate", "score", "part", "label", "source_row"] and np.array_equal(f[f.part == "test"].iloc[:, :4].to_numpy(), t.X_test) and (f[f.part == "test"].label == t.y_test).all() and not f[f.part != "test"].label.any()
    assert Task.load(tmp_path / "t.npz").fingerprint() == t.fingerprint()
    with pytest.raises(ValueError, match="export to"): t.export(tmp_path / "t.docx")
    X = frame[["amount", "age"]].set_axis(["label", "part"], axis=1); assert {"adnorm_label", "adnorm_part"} <= set(normalize(X, frame.status.isin(["fraud", "stolen"])).to_frame())


class Check(HTMLParser):
    VOID = {"meta", "line", "br", "img"}

    def __init__(self): super().__init__(); self.open, self.tags, self.links = [], [], []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag); self.links += [v for k, v in attrs if k in ("href", "src")]
        if tag not in self.VOID: self.open.append(tag)

    def handle_startendtag(self, tag, attrs): self.tags.append(tag)

    def handle_endtag(self, tag): assert self.open.pop() == tag


def parse(h): c = Check(); c.feed(h); assert not c.open; return c


def text(h): return unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"<style>.*?</style>", "", h, flags=re.S))))


def test_report_page_says_what_the_report_says(frame):
    X = frame.drop(columns=["status", "colour"]); y = frame.status.isin(["fraud", "stolen"]).to_numpy(); X = pd.concat([X, X[~y][:120]], ignore_index=True); y = np.r_[y, np.zeros(120, bool)]
    t = normalize(X, y); h = html_report(t, "claims"); c, w, R = parse(h), text(h), t.report; assert "script" not in c.tags and not c.links and "claims" in w and R["verdict"] in w
    assert "Copies of normal rows −120 5,000" in w and f"Easy anomalies 5,000 −{R['removed']['easy_anomalies']:,} {R['task']['test_anomalies']:,}" in w and f"{R['triviality']['easy_share']:.0%} of the anomalies are easy" in w and R["fingerprint"] in w
    assert sum(R["rarity"]["anomalies"]) == 500 and sum(R["rarity"]["normals"]) == len(t.X_val) + len(t.test_normals)
    e, a = np.array(R["rarity"]["edges"]), np.array(R["rarity"]["anomalies"]); assert a[e[:-1] >= 1].sum() == R["removed"]["easy_anomalies"]


def test_report_pages_for_awkward_data():
    r = np.random.default_rng(2); evil = "<script>alert(1)</script>"; X, y = r.normal(size=(900, 3)), np.r_[np.zeros(880), np.ones(20)].astype(int); g = r.integers(0, 90, 900)
    for t in (normalize(X, y, columns=[evil, "a&b", '"q"']), normalize(X, y, groups=g), normalize(X, y, time=np.arange(900.0) % 899), normalize(np.round(X), y, easy="drop-both"), normalize(X[:, :1], y, max_one_feature_auc=None)):
        h = html_report(t, evil, removed='x".csv', back="../index.html"); assert "script" not in parse(h).tags
    i = html_index({evil: t.report, "bad": {"verdict": "not processed", "reasons": ["no <b>"], "warnings": []}}, [(evil, "b", 0.5)], [("a", "b", 0.7, 9)]); assert "script" not in parse(i).tags and "0 of 2 datasets are usable" in text(i)
    flat = r.integers(0, 2, (900, 2)).astype(float); flat[:, 0] += np.arange(900) % 40; w = text(html_report(normalize(flat, y, easy="keep"), "flat")); assert "They were removed" not in w


def test_folder_run_writes_everything(frame, tmp_path, capsys):
    d, o = tmp_path / "in", tmp_path / "out"; d.mkdir(); frame.to_csv(d / "one.csv", index=False); frame.sample(frac=1, random_state=3).to_csv(d / "two.csv.gz", index=False); (d / "notes.txt").write_text("x"); (d / "bad.tsv").write_text("a\tb\n1\t2\n")
    assert main([str(d), "--label", "status", "--anomaly", "fraud", "--anomaly", "stolen", "--format", "csv", "--out", str(o)]) == 1; s = capsys.readouterr().out; assert "SAME DATA" in s and "2 of 3 usable" in s
    R = json.load(open(o / "report.json")); assert set(R["datasets"]) == {"one", "two", "bad"} and {q["dataset"] for q in csv.DictReader(open(o / "summary.csv"))} == {"one", "two", "bad"}
    for p in [o / "index.html", *(o / "reports").glob("*.html")]:
        for u in parse(p.read_text(encoding="utf-8")).links: assert (p.parent / u).exists(), u
    k = pd.read_csv(o / "one.csv"); m = pd.read_csv(o / "removed" / "one.csv"); assert sorted([*k.source_row, *m.source_row]) == list(range(N + A)) and (frame.status[m[m.reason == "easy_anomaly"].source_row].isin(["fraud", "stolen"])).all()


def test_audit_and_splits_from_the_command_line(frame, tmp_path, capsys):
    f = frame.assign(customer=np.arange(N + A) % 700, day=pd.date_range("2026-01-01", periods=N + A, freq="h").astype(str)); a, b, o = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "o"; f[:4000].to_csv(a, index=False); pd.concat([f[4000:], f[:9]]).to_csv(b, index=False)
    base = ["--label", "status", "--normal", "paid", "--normal", "open"]; assert main([str(a), "--test", str(b), *base, "--audit", "--out", str(o)]) == 0; s = capsys.readouterr().out
    assert "its own split" in s and "also occur in training" in s and not list(o.glob("a.*")) and (o / "removed" / "a.csv").exists() and "own training and test split" in (o / "reports" / "a.html").read_text(encoding="utf-8")
    f.to_csv(a, index=False)
    for kw, by in ((["--group", "customer", "--drop", "day"], "group"), (["--time", "day", "--drop", "customer"], "time")):
        main([str(a), *base, *kw, "--out", str(o), "--no-html"]); R = json.load(open(o / "report.json"))["datasets"]["a"]; assert R["split"]["by"] == by and "customer" not in R["features"] and "day" not in R["features"]
    for bad in ([str(a), "--group", "x", "--time", "y"], [str(tmp_path), "--test", str(b)], [str(tmp_path / "none.csv")]):
        with pytest.raises(SystemExit): main(bad)


def test_the_list_of_formats_is_the_list_that_is_tested(): assert set(FORMATS) == {*WRITE, ".csv.bz2", ".csv.xz", ".tsv.gz", ".tsv.bz2", ".tsv.xz", ".tsv.zip", ".npz", ".mat"}
