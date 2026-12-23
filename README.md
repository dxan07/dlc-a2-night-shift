# DLC Assignment 2: Operation Night Shift

Character-level CNN for phishing URLs (PhiUSIIL) and LSTM for HDFS log anomalies.
Deep Learning in Cybersecurity, Astana IT University. Team: Amangaliyev Dauletkhan, Berdibekuly Zhumakhan.

## Where to put the datasets (they are not included)

| Dataset | Source | Put the files here |
|---|---|---|
| PhiUSIIL Phishing URL Dataset | https://archive.ics.uci.edu/dataset/967 | `data/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv` |
| Loghub HDFS_v1 (`HDFS_v1.zip`, folder `preprocessed`) | https://zenodo.org/records/8196385 | `data/hdfs/Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` |

## Run order

1. Python 3.10 or newer. `pip install -r requirements.txt`. For an NVIDIA GPU, install PyTorch first:
   `pip install torch --index-url https://download.pytorch.org/whl/cu126`. A CPU is enough.
2. Run the notebooks from the `notebooks` folder, in this order:
   `01_urls_baseline` → `02_char_cnn` → `03_redteam` → `04_hdfs_rnn` → `05_handover`.
   Each notebook writes its numbers to `results/`, figures to `figures/` and models to `models/`.

## Score new data

```
python predict.py input.csv output.csv
```

The input needs a column `url` (CNN) or a column `events`, for example `E5 E22 E5 E11 E9` (LSTM).
The output has the same rows plus `score` (0 to 1) and `alert` (0 or 1). It works without the datasets.
URLs are treated as text and are never opened.

## Files

| Path | Content |
|---|---|
| `notebooks/` | Five executed notebooks with outputs |
| `predict.py`, `src/common.py` | Scoring tool; paths, metrics and the threshold rule used by the notebooks |
| `models/` | `cnn.pt`, `rnn.pt` (weights, vocabulary, maximum length, threshold), `tfidf_logreg.joblib`, `counts_logreg.joblib` (with thresholds) |
| `redteam/` | `redteam_urls.csv`, scored table and `predict.py` output |
| `handover/` | 20 random test blocks and `predict.py` output |
| `results/`, `figures/`, `logs/` | Numbers and figures used in the report (`repeated_runs.csv`: all three laptop runs), run log, determinism check |
| `local/check_determinism.py` | Trains both networks twice and requires identical weights |

Label convention: 1 = phishing / anomaly, 0 = legitimate / normal. Seed 42 everywhere.
The `.joblib` files need the scikit-learn version from `requirements.txt`.
