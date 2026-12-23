"""Shared helpers for DLC Assignment 2: paths, seed, threshold rule and metrics."""
import json, os, random
from pathlib import Path

# Must be set before CUDA starts. Needed for repeatable results on the GPU.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
URL_CSV = ROOT / "data" / "phiusiil" / "PhiUSIIL_Phishing_URL_Dataset.csv"
HDFS = ROOT / "data" / "hdfs"
ART, RES, FIG, MOD = ROOT / "artifacts", ROOT / "results", ROOT / "figures", ROOT / "models"
for p in (ART, RES, FIG, MOD):
    p.mkdir(exist_ok=True)

# Debug switch: with DLC_DRYRUN=1 the test split is replaced by validation, so code can be
# debugged without looking at the test data. It is NOT set in the final run.
DRYRUN = os.environ.get("DLC_DRYRUN") == "1"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Without the next line, two GPU runs with seed 42 gave two different LSTMs.
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_split(kind, name):
    """kind = 'url' or 'log', name = 'train' / 'val' / 'test'."""
    if DRYRUN and name == "test":
        name = "val"
    return pd.read_parquet(ART / f"{kind}_{name}.parquet")


def best_f1_threshold(y_val, p_val):
    """The threshold with the highest F1 on VALIDATION."""
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def metrics(y, p, thr):
    """All metrics used in the report. y = true labels, p = scores, thr = alarm threshold."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(
        pr_auc=float(average_precision_score(y, p)),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        precision=tp / max(tp + fp, 1),        # how many alarms were real
        recall=tp / max(tp + fn, 1),           # how many attacks were found
        fpr=fp / max(fp + tn, 1),              # share of harmless inputs that were flagged
        tp=tp, fp=fp, tn=tn, fn=fn,
        n=len(y), n_pos=int(y.sum()), alerts=tp + fp, threshold=float(thr),
    )


def show(m, names=("pr_auc", "f1", "precision", "recall", "fpr")):
    """Short one-line view of a metrics dictionary."""
    return "  ".join(f"{k} {m[k]:.4f}" for k in names)


def save_json(obj, name):
    (RES / name).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def load_json(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))
