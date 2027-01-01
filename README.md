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

Needs Python 3.10 or later, numpy, scipy, scikit-learn and pandas. For `.parquet`, `.xlsx` and MATLAB 7.3 files, add the packages that read
them: `pip install "adnorm[files] @ git+https://github.com/apartsin/adnorm"`.

## Quick start

```
$ adnorm claims.csv --label status --anomaly fraud --out normalized/
usable        claims
              label: status = fraud against paid (80%), open (20%)
1 of 1 usable; report: normalized/index.html
```

Open `normalized/index.html` for the report. The cleaned dataset is `normalized/claims.npz`.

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
report. `task.rows_train`, `task.rows_val` and `task.rows_test` say where each row stood in your table, and `task.removed_frame()` lists every
other row with the reason.

From the command line, for one file or a whole folder:

```
adnorm data/ --out normalized/
adnorm claims.csv --label status --anomaly fraud --drop claim_id --out normalized/
```

This writes into the output folder:

| File | Content |
|---|---|
| `index.html`, `reports/NAME.html` | the report to read: verdicts, what was removed step by step, the easy anomalies, the most telling columns |
| `NAME.npz` | one cleaned task per usable dataset; `--format csv` or `--format parquet` writes one table with the columns `part`, `label` and `source_row` |
| `removed/NAME.csv` | every removed row: its place in the file, the reason, and the row it equals. Rows are counted from 0, without the header line; the rows of a `--test` file follow those of the first file |
| `summary.csv`, `report.json` | the same facts for a spreadsheet and for a program |

![Report of one dataset](https://raw.githubusercontent.com/apartsin/adnorm/main/examples/report.png)

The pages need no internet and hold no scripts. `adnorm` also names datasets that hold the same rows under two names, and datasets whose columns hold the same values, which
are probably two versions of one source. For a `.csv` it prints what the label says (`status = fraud against paid (80%), open
(20%)`), so that you can judge whether the label names a real anomaly. Add `--drop-ids` to remove identifier columns
and `--drop-leaks` to remove columns that give the label away.

The command ends with exit code 0 when every dataset is usable and with 1 otherwise, so a script can tell. With `--audit`, 1 means that a file
could not be read. It never overwrites an input file, and it names datasets that an earlier run left in the output folder.

## Files it reads

| Ending | Layout |
|---|---|
| `.csv`, `.tsv` (also `.gz`, `.bz2`, `.xz`, `.zip`), `.parquet`, `.xlsx`, `.arff` | one row per record; `--label` names the label column. Text becomes integer codes, in the order listed under `codes` in `report.json` (columns with more than 1,000 different texts give only the count); dates become seconds, except that dates in text files count as text. An `.xlsx` file must hold one sheet with data |
| `.npz`, `.mat` | arrays `X` and `y` (0 = normal, 1 = anomaly) |
| `.npz`, `.mat` with a split | `train`, `test`, `train_labels`, `test_labels` |

* **Numbers with marks.** A column with at least 90% numbers is read as numbers. Other entries, such as `?`, count as missing, and a warning names them.
* **Missing values.** An empty cell is missing. In a column of numbers, `NA`, `NaN`, `None` and `null` are missing too. In a column of text they stay a value
  of their own, with a warning, because `None` is often a real category.
* **Numbers written as text.** `1,234`, `12%`, `$15` or `3,14` are read as text, in alphabetical order, with a warning. Write plain numbers.
* **Long whole numbers.** Beyond 2^53 a computer number no longer holds every digit. When different values would become equal, their rank order
  is used instead, with a warning.
* **Malformed files are refused:** rows with more fields than the first line has names, two columns with one name, or arrays whose numbers of rows and labels differ.
* **Labels 1 and -1** are refused unless you name the anomaly: `--anomaly=-1` for scikit-learn's convention, `--anomaly=1` for the reverse.
* **Which labels count.** Every value you name must occur in the file; spaces around a label are ignored. Repeat `--anomaly` for several values. `--normal paid` alone makes every other value an anomaly. With both, rows with
  any other label are left out.
* **Separate files.** `adnorm train.csv --test test.csv` joins the two and makes a clean split.
* **Audit only.** `adnorm train.csv --test test.csv --audit --out check/` writes the reports but no cleaned dataset, and says what is wrong
  with the split you have: rows in both parts, repeated anomalies, anomalies equal to a normal. In Python: `audit(X, y, is_train)`.

## Split by subject or by time

The default split is random. When several rows belong to one customer, patient or machine, or when the order in time matters:

```python
normalize(X, y, groups=customer)       # one value per row, or the name of a column
normalize(X, y, time=when)             # numbers or dates
```

On the command line: `--group customer_id` or `--time date`. The named column is not used as a feature.

* **By subject:** all rows of a subject land in one part. The test part takes the subjects that have anomalies first, so its normals and
  anomalies come from the same kind of subjects. If they do not all fit, the anomalies of the other subjects are left out.
* **By time:** the earliest 60% of the normals train, the next 20% validate, the latest test. Anomalies from before the test period are
  left out. Dates in text are read as year-month-day, or with the day or month first when the data settle which; otherwise the file is refused. A year needs four digits.
* Spaces around a subject's name do not count, and `7`, `7.0` and `007` are one subject.

## Example: the 47 ADBench tables

Get the 47 classical tables of [ADBench](https://github.com/Minqi824/ADBench) (about 86 MB) and run the default options on the folder. This takes a few minutes.

```
git clone --depth 1 --filter=blob:none --sparse https://github.com/Minqi824/ADBench
git -C ADBench sparse-checkout set adbench/datasets/Classical
adnorm ADBench/adbench/datasets/Classical --out normalized/
```

`adnorm` finds 13 usable, 11 too trivial and 23 too small. On `http`, `musk`, `shuttle` and `satimage-2` a simple rarity rule catches every anomaly. It also
reports that `satellite` and `satimage-2` hold the same data. The full output is in [examples](https://github.com/apartsin/adnorm/tree/main/examples).

How many of the tables have many errors, and how many have many easy anomalies?

```python
import pandas as pd

s = pd.read_csv("normalized/summary.csv")
errors, easy = s.errors_share >= 0.2, s.triviality_easy_share >= 0.2
print(len(s), errors.sum(), easy.sum(), (errors | easy).sum())   # 47 7 24 27
```

These are the ADBench numbers of Table 3 in the ADReal paper, *Anomaly-Detection Rankings Depend on Easy Anomalies*. On 11 of the tables, easy anomalies cannot be measured; a warning
says so, and they count as not easy here.

## What it does, in order

1. **Missing values** become the column median (`missing="zero"` or `"error"` to change). The median is taken over all rows of the table, because rows are
   compared before the split; fill the values yourself first if your study needs a median of the training rows only. Constant columns and exact copies
   of a column are dropped.
2. **Copies of normal rows** are collapsed to one row (`normal_copies="cap"` or `"keep"` to change).
3. **Label conflicts:** every anomaly identical to any normal row of the source is removed.
4. **Repeated anomalies** are counted once.
5. **Split:** at most 6,000 normals, 60/20/20 into train, validation and test, at random unless you name subjects or a time. No row occurs in two parts. All anomalies go to
   the test part.
6. **Easy anomalies** are removed: those that a simple threshold catches on one column, or on one axis after a PCA rotation.
   The rule measures how far a value lies in the tail, or in an empty gap, of the training normals (when they all share one value, any other
   value counts as a gap), and takes the rarest
   column (or axis) of each row. The threshold lets 5% of the held-out normals through; no anomaly is used to set it. `easy="keep"` only reports them; `easy="drop-both"` also removes the normals the rule flags, as in
   a two-stage system.
7. **Anomaly rate** in the test part is capped at 50%.
8. **Verdict.** *Too trivial*: at least 90% of the anomalies were easy, or one column, or one axis after a PCA rotation, still separates
   the remaining ones with ROC-AUC of at least 0.95. The column is chosen on one half of the rows and scored on the other, so many columns
   and few anomalies do not look trivial by chance. *Too small*: fewer than 800 held-out normals or 100 test anomalies.
9. **Final check:** the guarantees are tested again from the finished arrays (`verify(task)`).

Every threshold is an option of `normalize()`, and the report records the options, the version and a fingerprint of the
output. The same input and options give the same task.

## Share of errors

`task.report["errors"]` describes the data as it came, before any cleaning. `share` is the largest of three shares:

* `leak`: test normals with an exact copy in training, after a plain random split.
* `conflict`: anomalies identical to a normal row.
* `repeat`: anomalies that repeat another anomaly.

The report page shows them, and `summary.csv` holds them in the columns that start with `errors_`.

## Warnings

These checks never change the verdict, and by default they change no data. They are in `task.report["warnings"]`.

* **Identifier columns.** Columns that look like an id, by name (`customer_id`, `EmployeeID`, `PO Number`) or because they hold row
  numbers. An id tells a method nothing about a new record, and it hides copies: two equal rows with different ids look
  different. `id_columns="drop"` removes them before rows are compared. Pass the names with `columns=[...]` or give a data frame.
* **Repeated subjects.** An identifier whose rows mostly share one label, such as all visits of one patient. Records of one
  subject can then land in training and test, and a method can score well by recognizing the subject. Split by that column with
  `groups=` or `--group`.
* **Columns that give the label away.** Two checks, on columns of any name. *One label per value*: at least 98% of the rows that share
  a value also share the label, far above chance, so the value names a subject (a respondent's total answering time, a site's
  latitude). *Two columns compute the label*: their difference or ratio separates the classes almost perfectly (ROC-AUC of at
  least 0.99, scored on rows that did not choose the pair) and clearly better than any one column, as when "failed" means that
  the sum pledged is below the goal. `leaks="drop"` removes these columns before rows are compared: every column of the first
  kind, repeated subjects included, and for each pair the column that says more about the label on its own. `leaks="ignore"`
  skips the checks. A strong but genuine signal can look the same, so read the warning before you drop anything.
* **Short number format.** Many models and files store numbers as float32, which keeps about seven digits. The report warns when different rows, such as
  rows with time stamps, would become equal that way. Subtract the smallest value of the long column, or scale it, before you convert.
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
* `one_feature_auc(X_normal, X_anomaly)` measures how much the best single column gives away; `feature_aucs` gives the value of every column.
* `read_table(path, ...)` reads a file, `normalize_table(table)` cleans it, `html_report(task, name)` returns its page, and
  `task.export("name.parquet")` or `task.to_frame()` gives one table.

## Read this before you use the verdicts

* Removing easy anomalies is a choice about what to measure: the cases a simple rule misses. Say so when you report results.
  With `easy="keep"` you measure the full mix.
* The one-column and one-axis check uses labels, and only to reject whole datasets.
* Rows are compared exactly. If your data was rounded or rescaled between copies, near-copies stay.
* `adnorm` does not scale features. Fit any scaler on `X_train`.
* Text columns become integer codes. Encode them yourself if the order matters to your method.
* Tables only. Turn time series into feature rows first, and use `time=`: rows from overlapping windows are not identical, so a random
  split does not separate them. Windows that cross the border between two parts still overlap; leave a gap there yourself.

## The ADReal preset

`normalize(X, y, preset="adreal")` applies the construction rules of the ADReal benchmark. It differs from the default:
rows are compared after rounding to float32 and six decimals, copies of normals and useless columns stay, missing values
become zero, conflicts are checked only against the subsampled normals, and there is no one-column check. Use it to rebuild that benchmark, and the default for new
work: rounding merges different rows when a column holds timestamps or large ids.

## Changes

* **0.6.3** The report gives the share of errors in the data as it came. The fingerprint no longer depends on the NumPy version: with NumPy 1 on Windows, the same
  task had another fingerprint. The example now covers all 47 classical ADBench tables and says how to repeat it. Cleaned tasks and verdicts are those of 0.6.2.
* **0.6.2** Fixes after a third outside review. Text files with the labels 1 and -1 are refused until you name the anomaly, because scikit-learn uses 1 for the normal
  class; a warning when anomalies outnumber normals. Tables with repeated rows no longer cause false warnings about leaking columns. New warnings and clear
  messages for numbers with separators, units or currency signs, times without a date, files that are not UTF-8 or use `;`. The helper functions accept data frames
  and missing values. Cleaned tasks and verdicts are those of 0.6.1 for the same numbers.
* **0.6.1** Fixes for reading files, after a second outside review. Now refused: rows that end in an extra separator (the label could come from the wrong column),
  years of two digits, workbooks with several sheets, repeated column names. Now read correctly: long whole numbers in columns with gaps and in arrays, subjects whose
  names differ only by a space, `None` as a category, date columns of `.parquet` files. `check_split` checks its labels and allows missing values.
  Cleaned tasks and verdicts are those of 0.6.0 for the same numbers.
* **0.6.0** Fixes after an outside review. No input file is overwritten; subject ids that are read as numbers in one place and as text in another
  are one subject; numbers with a few text marks, decimals, durations and very long whole numbers are read correctly; ambiguous dates, label values that do
  not occur and array labels other than 0 and 1 are refused. **One change of the cleaning:** a value that differs from a column that is constant in training is now
  easy. This changes the output only for tables with such columns.
* **0.5.1** Fuller package details; the code is that of 0.5.0.
* **0.5.0** HTML reports; a list of every removed row and the source position of every kept one; more file formats, separate training and test
  files, several label values; export to `.csv` and `.parquet`; split by subject or time; audit only. With the default options the cleaned
  tasks and verdicts are those of 0.4.0, checked on 830 datasets.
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

The tests plant each problem in synthetic data and require the exact planted count and rows back, read the same table from every file format,
compare the HTML pages with the report, and run 40 randomly generated tables through random options, where every guarantee must hold.

MIT license.
