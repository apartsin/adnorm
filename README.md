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
and why). It also names datasets that hold the same rows under two names, and datasets whose columns hold the same values, which
are probably two versions of one source. For a `.csv` it prints what the label says (`status = fraud against paid (80%), open
(20%)`), so that you can judge whether the label names a real anomaly. Add `--drop-ids` to remove identifier columns
and `--drop-leaks` to remove columns that give the label away.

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

## Warnings

These checks never change the verdict, and by default they change no data. They are in `task.report["warnings"]`.

* **Identifier columns.** Columns that look like an id, by name (`customer_id`, `EmployeeID`, `PO Number`) or because they hold row
  numbers. An id tells a method nothing about a new record, and it hides copies: two equal rows with different ids look
  different. `id_columns="drop"` removes them before rows are compared. Pass the names with `columns=[...]` or give a data frame.
* **Repeated subjects.** An identifier whose rows mostly share one label, such as all visits of one patient. Records of one
  subject can then land in training and test, and a method can score well by recognizing the subject. `adnorm` does not split
  by subject; do that yourself before you use such a dataset.
* **Columns that give the label away.** Two checks, on columns of any name. *One label per value*: at least 98% of the rows that share
  a value also share the label, far above chance, so the value names a subject (a respondent's total answering time, a site's
  latitude). *Two columns compute the label*: their difference or ratio separates the classes almost perfectly (ROC-AUC of at
  least 0.99, scored on rows that did not choose the pair) and clearly better than any one column, as when "failed" means that
  the sum pledged is below the goal. `leaks="drop"` removes these columns before rows are compared: every column of the first
  kind, repeated subjects included, and for each pair the column that says more about the label on its own. `leaks="ignore"`
  skips the checks. A strong but genuine signal can look the same, so read the warning before you drop anything.
* **Anomaly diversity.** `report["diversity"]` describes the anomalies that remain. `spread` is the typical distance between two
  anomalies divided by that between two normals: about 1 when they scatter like the normals, and far below 1 when they form one
  tight cluster (warning below 0.5). `groups` is the effective number of groups they form. A result on one tight cluster speaks
  for one kind of anomaly.

## Other tools

* `check_split(X_train, X_test, y_test)` audits a benchmark's own split without changing it: leaked rows, conflicts, repeats.
* `same_data({"a": Xa, "b": Xb})` finds datasets that share rows, even with rows and columns reordered.
* `same_columns({"a": Xa, "b": Xb})` finds probable versions of one source that `same_data` misses, because columns were added or
  dropped or other rows were sampled. Check each reported pair by hand.
* `id_columns(X, names)`, `leak_columns(X, y)`, `anomaly_diversity(X_normal, X_anomaly)` and `label_values("claims.csv", "status", "fraud")` run the
  checks above on their own.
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

## Changes

* **0.4.0** Finds columns that give the label away, by one label per value or by a pair of columns; `leaks="drop"` and `--drop-leaks`
  remove them. With the default options the cleaned tasks and verdicts are those of 0.3.0.
* **0.3.0** Warnings for identifier columns and repeated subjects, `id_columns="drop"`, anomaly diversity, label values, and
  `same_columns`. With the default options the cleaned tasks and verdicts are those of 0.2.0.
* **0.2.0** A dataset is also too trivial when one axis after a PCA rotation separates its anomalies.
* **0.1.0** First release.

## Tests

```
git clone https://github.com/apartsin/adnorm
cd adnorm
pip install ".[test]"
pytest
```

The tests plant each problem in synthetic data and require the exact planted count back.

MIT license.
