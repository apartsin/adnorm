"""Read a labeled table from .npz or .csv."""
import numpy as np


def load_table(path, label="label", anomaly="1", drop=()):
    """Return (X, y, column names). .npz: arrays X and y, or train / test with train_labels / test_labels. .csv: `label`
    names the label column and `anomaly` the value that marks an anomaly. Text columns become integer codes in sorted
    order; missing text stays missing."""
    if str(path).endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            if "X" in z.files: X, y = np.asarray(z["X"], float), np.asarray(z["y"]).ravel()
            else:
                X = np.vstack([np.asarray(z["train"], float), np.asarray(z["test"], float)])
                y = np.concatenate([np.asarray(z["train_labels"]).ravel(), np.asarray(z["test_labels"]).ravel()])
            try: names = [str(q) for q in z["feature_names"].ravel()] if "feature_names" in z.files else []
            except ValueError: names = []                                # names stored as Python objects are not loaded
        return X, y.astype(int), names if len(names) == X.shape[1] else [f"column {j}" for j in range(X.shape[1])]
    import pandas as pd
    df = pd.read_csv(path)
    if label not in df: raise ValueError(f"no label column '{label}'; columns: {', '.join(map(str, df.columns[:12]))}")
    y = df.pop(label)
    if y.isna().any(): raise ValueError("missing labels")
    num = pd.to_numeric(y, errors="coerce"); want = pd.to_numeric(pd.Series([anomaly]), errors="coerce")[0]
    y = (num == want) if num.notna().all() and want == want else (y.astype(str) == str(anomaly))
    df = df.drop(columns=list(drop))
    for c in df:
        if not pd.api.types.is_numeric_dtype(df[c]):
            q = pd.Categorical(df[c].astype("string")); df[c] = np.where(q.codes < 0, np.nan, q.codes)
    return df.to_numpy(float), y.to_numpy().astype(int), [str(c) for c in df]


def label_values(path, label="label", anomaly="1", top=5):
    """What the label of a .csv says: the column, the value that marks an anomaly, and the most frequent other values with their
    share of the normals. For a person to judge whether the label names a real anomaly. None for .npz files."""
    if str(path).endswith(".npz"): return None
    import pandas as pd
    y = pd.read_csv(path, usecols=[label])[label]; num = pd.to_numeric(y, errors="coerce"); want = pd.to_numeric(pd.Series([anomaly]), errors="coerce")[0]
    y = y[~((num == want) if num.notna().all() and want == want else (y.astype(str) == str(anomaly)))].astype(str); n = y.value_counts(normalize=True)
    return {"column": label, "anomaly": str(anomaly), "normal": {k: round(float(v), 3) for k, v in n.head(top).items()}, "normal_values": int(len(n))}
