# adnorm

**Normalize anomaly-detection datasets before you measure anything on them.**

Many public anomaly-detection datasets cannot support a conclusion as they are. Rows repeat, the same row is labeled both
normal and anomalous, training rows return in the test set, and on some datasets one column gives every anomaly away, so
every method looks good. `adnorm` cleans at two levels:

* **It drops data points:** copies of a row, anomalies identical to a normal row, repeated anomalies, and easy anomalies that a
  simple rule already catches. It then splits the rest so that no row is in both training and test data.
* **It drops datasets:** those that are still too trivial, too small or broken. Run on a folder, it writes only the usable
  datasets and lists every dropped one with the reason.

| Verdict | Meaning |
|---|---|
| `usable` | clean, large enough, and not trivial |
| `too trivial` | a simple rule already solves it: leave it out of any comparison |
| `too small` | too few distinct normals or anomalies are left to measure on |
| `broken` | a guarantee failed the final check |

No step looks at the score of any detector, so the result does not favor a method you plan to test.

## Install

```
pip install git+https://github.com/apartsin/adnorm
```

Needs Python 3.10 or later, numpy, scikit-learn and pandas.

## Use

```python
from adnorm import normalize

task = normalize(X, y)                 # y: 0 = normal, 1 = anomaly
print(task.verdict, task.report["reasons"], task.report["warnings"])
if task.usable:
    model.fit(task.X_train)            # normals only
    scores = model.score(task.X_test)  # compare with task.y_test
```

`task.X_val` holds further normals for tuning. `task.save("name.npz")` and `Task.load("name.npz")` keep the data with its
report.

From the command line, for one file or a whole folder:

```
adnorm data/ --out normalized/
adnorm claims.csv --label status --anomaly fraud --drop claim_id --out normalized/
```

This writes one task per usable dataset, `summary.csv` (one line per dataset) and `report.json` (everything that was removed
and why). It also names datasets that hold the same rows under two names.

## Example: 35 ADBench tables

Run with the default options on 35 classical tables of the ADBench collection, `adnorm` finds 8 usable, 9 too trivial and 18
too small. On `http`, `musk`, `shuttle` and `satimage-2` a simple rarity rule catches every anomaly. It also reports that
`satellite` and `satimage-2` hold the same data. The full output is in `examples/`.

## What it does, in order

1. **Missing values** become the column median (`missing="zero"` or `"error"` to change). Constant columns and exact copies
   of a column are dropped.
2. **Copies of normal rows** are collapsed to one row (`normal_copies="cap"` or `"keep"` to change).
3. **Label conflicts:** every anomaly identical to any normal row of the source is removed.
4. **Repeated anomalies** are counted once.
5. **Split:** at most 6,000 normals, 60/20/20 into train, validation and test. No row occurs in two parts. All anomalies go to
   the test part.
6. **Easy anomalies** are removed: those that a simple threshold catches on one column, or on one axis after a PCA rotation.
   The rule measures how far a value lies in the tail, or in an empty gap, of the training normals, and takes the rarest
   column (or axis) of each row. The threshold lets 5% of the held-out normals through; no anomaly is used to set it. `easy="keep"` only reports them; `easy="drop-both"` also removes the normals the rule flags, as in
   a two-stage system.
7. **Anomaly rate** in the test part is capped at 50%.
8. **Verdict.** *Too trivial*: at least 90% of the anomalies were easy, or one column, or one axis after a PCA rotation, still separates
   the remaining ones with ROC-AUC of at least 0.95. The column is chosen on one half of the rows and scored on the other, so many columns
   and few anomalies do not look trivial by chance. *Too small*: fewer than 800 held-out normals or 100 test anomalies.
9. **Final check:** the guarantees are tested again from the finished arrays (`verify(task)`).

Every threshold is an option of `normalize()`, and the report records the options, the version and a fingerprint of the
output. The same input and options give the same task.

## Other tools

* `check_split(X_train, X_test, y_test)` audits a benchmark's own split without changing it: leaked rows, conflicts, repeats.
* `same_data({"a": Xa, "b": Xb})` finds datasets that share rows, even with rows and columns reordered.
* `one_feature_auc(X_normal, X_anomaly)` measures how much one column gives away.

## Read this before you use the verdicts

* Removing easy anomalies is a choice about what to measure: the cases a simple rule misses. Say so when you report results.
  With `easy="keep"` you measure the full mix.
* The one-column and one-axis check uses labels, and only to reject whole datasets.
* Rows are compared exactly. If your data was rounded or rescaled between copies, near-copies stay.
* `adnorm` does not scale features. Fit any scaler on `X_train`.
* Text columns in a `.csv` become integer codes. Encode them yourself if the order matters to your method.
* Tables only. Turn time series into feature rows first, and split them by time yourself: rows from overlapping windows are
  not identical, so step 5 does not separate them.

## The ADReal preset

`normalize(X, y, preset="adreal")` applies the construction rules of the ADReal benchmark. It differs from the default:
rows are compared after rounding to float32 and six decimals, copies of normals and useless columns stay, missing values
become zero, conflicts are checked only against the subsampled normals, and there is no one-column check. Use it to rebuild that benchmark, and the default for new
work: rounding merges different rows when a column holds timestamps or large ids.

## Tests

```
git clone https://github.com/apartsin/adnorm
cd adnorm
pip install ".[test]"
pytest
```

The tests plant each problem in synthetic data and require the exact planted count back.

MIT license.
