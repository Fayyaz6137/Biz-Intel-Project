import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, confusion_matrix

def evaluate(y, p, name, n_boot=1000, seed=42):
    """y: true labels (0/1), p: predicted P(positive). Returns a dict of metrics with a 95% CI."""
    y, p = np.asarray(y), np.asarray(p)
    yhat = (p >= 0.5).astype(int)              # balanced data: 0.5 is the natural threshold
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):                      # bootstrap: resample test reviews with replacement
        i = rng.integers(0, len(y), len(y))
        boots.append(f1_score(y[i], yhat[i], average="macro"))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"model": name,
            "macro_f1": f1_score(y, yhat, average="macro"), "ci95": (round(lo, 3), round(hi, 3)),
            "roc_auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, yhat),
            "confusion": confusion_matrix(y, yhat).tolist()}