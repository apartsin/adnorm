"""Version 0.6.3: the share of errors, and a fingerprint that does not depend on the integer type of the platform."""
import numpy as np
import pandas as pd
import pytest

from adnorm import normalize
from adnorm.cli import main
from adnorm.report import html_report


def table(n=5000, a=500, seed=0):
    r = np.random.default_rng(seed); return r.normal(size=(n, 4)), r.normal(size=(a, 4)) + 1


def both(N, A): return np.vstack([N, A]), np.r_[np.zeros(len(N), int), np.ones(len(A), int)]


def test_clean_data_has_no_errors():
    assert normalize(*both(*table())).report["errors"] == {"share": 0, "leak": 0, "conflict": 0, "repeat": 0}


def test_planted_errors_are_counted():
    N, A = table(); e = normalize(*both(N, np.vstack([A[:400], A[:100]]))).report["errors"]; assert e["repeat"] == e["share"] == 0.2 and e["conflict"] == e["leak"] == 0
    e = normalize(*both(N, np.vstack([A[:350], N[:150]]))).report["errors"]; assert e["conflict"] == e["share"] == 0.3 and e["repeat"] == e["leak"] == 0
    e = normalize(*both(np.vstack([N[:2500]] * 2), A)).report["errors"]; assert e["leak"] == e["share"] == pytest.approx(0.6, abs=0.05) and e["conflict"] == e["repeat"] == 0


def test_errors_reach_the_summary_and_the_page(tmp_path):
    N, A = table(); X, y = both(N, np.vstack([A[:400], A[:100]])); np.savez(tmp_path / "t.npz", X=X, y=y); main([str(tmp_path / "t.npz"), "--out", str(tmp_path / "o")])
    assert pd.read_csv(tmp_path / "o" / "summary.csv").errors_share[0] == 0.2 and "Errors in the data: 20%" in html_report(normalize(X, y))


def test_fingerprint_does_not_depend_on_the_integer_type():
    k = normalize(*both(*table())); f = k.fingerprint(); assert k.y_test.dtype == np.int64 and f == k.report["fingerprint"]
    k.y_test = k.y_test.astype(np.int32); assert k.fingerprint() == f
