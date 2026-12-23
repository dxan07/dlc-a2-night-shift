# Operation Night Shift

Two detectors for a security operations centre, built for Assignment 2 of the course
Deep Learning in Cybersecurity (Astana IT University).

1. **Case 1, phishing links.** A CNN reads a URL character by character and decides if it looks like phishing.
2. **Case 2, silent Hadoop cluster.** An LSTM reads the log events of a storage block and decides if something went wrong.

Team: Amangaliyev Dauletkhan, Berdibekuly Zhumakhan.

## What we found

| Detector | PR-AUC (test) | F1 | False positive rate |
|---|---|---|---|
| URLs: TF-IDF + logistic regression | 0.9995 | 0.9980 | 0.035% |
| URLs: character CNN | 0.9993 | 0.9982 | 0.060% |
| Logs: event counts + logistic regression | 0.951 | 0.979 | 0.12% |
| Logs: LSTM | 0.977 | 0.978 | 0.08% |

- **The CNN has a high score for the wrong reason.** All legitimate URLs in the dataset look like `https://www.site.com`
  with nothing after it, and the CNN learned this format. When we add `/contact` to harmless URLs, it flags 100% of them.
- **The LSTM looks at real events.** It ranks blocks better than event counts, also on event sequences that it has never seen
  (0.931 against 0.890). When we shuffle the events, its PR-AUC falls to 0.050.
- **The forecast was checked on outside data.** On 10,608 URLs from another public dataset the CNN flags 99.5% of the
  legitimate ones (PR-AUC 0.725). On 425,061 HDFS blocks that we had not used, the LSTM keeps its quality (PR-AUC 0.981).
- **We would deploy the log detector and not the CNN.**

![Two stress tests: the CNN reacts to the format of a URL, the LSTM to the order of events](figures/stress_tests.png)

## Where to put the datasets (they are not included)

| Dataset | Source | Put the files here |
|---|---|---|
| PhiUSIIL Phishing URL Dataset | https://archive.ics.uci.edu/dataset/967 | `data/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv` |
| Loghub HDFS_v1 (`HDFS_v1.zip`, folder `preprocessed`) | https://zenodo.org/records/8196385 | `data/hdfs/Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` |
| Web page phishing detection, Hannousse and Yahiouche (only for notebook 06) | https://doi.org/10.17632/c2gw7fy2j4.3 | `data/external/dataset_B_05_2020.csv` |

## Run order

1. Python 3.10 or newer. `pip install -r requirements.txt`. For an NVIDIA GPU, install PyTorch first:
   `pip install torch --index-url https://download.pytorch.org/whl/cu126`. A CPU is enough.
2. Run the notebooks from the `notebooks` folder, in this order:
   `01_urls_baseline` → `02_char_cnn` → `03_redteam` → `04_hdfs_rnn` → `05_handover`.
   `06_external_check` is an extra check on outside data. It trains and tunes nothing.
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
| `DLC_A2_Amangaliyev_Berdibekuly_report.pdf` | Full report |
| `notebooks/` | Executed notebooks with explanations and outputs: 01 to 05 are the assignment, 06 is the extra check |
| `predict.py`, `src/common.py` | Scoring tool; paths, metrics and the threshold rule used by the notebooks |
| `models/` | `cnn.pt`, `rnn.pt` (weights, vocabulary, maximum length, threshold), `tfidf_logreg.joblib`, `counts_logreg.joblib` (with thresholds) |
| `redteam/` | `redteam_urls.csv`, scored table and `predict.py` output |
| `handover/` | 20 random test blocks and `predict.py` output |
| `results/`, `figures/`, `logs/` | Numbers and figures used in the report (`repeated_runs.csv`: all three laptop runs), run log, determinism check |
| `local/check_determinism.py` | Trains both networks twice and requires identical weights |

Label convention: 1 = phishing / anomaly, 0 = legitimate / normal. Seed 42 everywhere.
The `.joblib` files need the scikit-learn version from `requirements.txt`.
