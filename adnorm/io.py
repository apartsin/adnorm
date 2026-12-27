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
        return X, y.astype(int), [f"column {j}" for j in range(X.shape[1])]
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
