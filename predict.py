"""Score new URLs or new HDFS log blocks with the saved detectors.

Usage:   python predict.py input.csv output.csv
Input:   a CSV with a column `url`    -> character-level CNN  (models/cnn.pt)
         or   a CSV with a column `events` -> LSTM            (models/rnn.pt)
         events look like  E5 E22 E5 E11 E9   (commas and [ ] are also accepted)
Output:  the same rows plus  score (0 to 1)  and  alert (0 or 1).
URLs are treated as plain text. They are never opened.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"
PAD, UNK = 0, 1


class CharCNN(nn.Module):
    def __init__(self, vocab_size, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.conv = nn.Conv1d(emb, filters, kernel)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters, 1)

    def forward(self, x):                      # x: (batch, L)
        h = self.emb(x).transpose(1, 2)        # (batch, 32, L)
        h = torch.relu(self.conv(h))           # (batch, 128, L-4)
        h = h.max(dim=2).values                # global max pooling -> (batch, 128)
        return self.out(self.drop(h)).squeeze(1)


class LogLSTM(nn.Module):
    def __init__(self, n_events, emb=16, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(n_events, emb, padding_idx=PAD)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):             # x: (batch, L), lengths: (batch,)
        packed = pack_padded_sequence(self.emb(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)          # h[-1]: hidden state after the last real event
        return self.out(h[-1]).squeeze(1)


def encode_urls(urls, vocab, L):
    """Characters -> indices. Longer URLs are cut to the first L characters, shorter ones padded with 0."""
    X = np.zeros((len(urls), L), dtype=np.int64)
    for i, u in enumerate(urls):
        ids = [vocab.get(c, UNK) for c in str(u).strip().lower()[:L]]   # the training data is all lower-case
        X[i, :len(ids)] = ids
    return torch.from_numpy(X)


def parse_events(text):
    return re.findall(r"E\d+", str(text).upper())


def encode_events(sequences, vocab, L):
    """Lists of event IDs -> (indices, lengths). Only the first L events are used."""
    X = np.zeros((len(sequences), L), dtype=np.int64)
    lengths = np.ones(len(sequences), dtype=np.int64)
    for i, seq in enumerate(sequences):
        ids = [vocab.get(e, UNK) for e in seq[:L]]
        X[i, :len(ids)] = ids
        lengths[i] = max(len(ids), 1)
    return torch.from_numpy(X), torch.from_numpy(lengths)


@torch.no_grad()
def score(model, *tensors, batch=2048):
    """Sigmoid scores for all rows, in batches, on the device where the model is."""
    model.eval()
    device = next(model.parameters()).device
    out = [torch.sigmoid(model(*[t[i:i + batch].to(device) for t in tensors]).double()).cpu()
           for i in range(0, len(tensors[0]), batch)]
    return torch.cat(out).numpy()


def load_detector(kind):
    ck = torch.load(MODELS / ("cnn.pt" if kind == "url" else "rnn.pt"), map_location="cpu", weights_only=True)
    model = CharCNN(len(ck["vocab"]) + 2) if kind == "url" else LogLSTM(len(ck["vocab"]) + 2)
    model.load_state_dict(ck["state_dict"])
    return model, ck["vocab"], ck["max_len"], ck["threshold"]


def predict_frame(df):
    cols = {c.strip().lower(): c for c in df.columns}
    if "url" in cols:
        model, vocab, L, thr = load_detector("url")
        urls = df[cols["url"]].astype(str)
        no_scheme = int((~urls.str.strip().str.lower().str.match(r"https?://")).sum())
        if no_scheme:
            print(f"NOTE: {no_scheme} URL(s) have no http:// or https://. All training URLs have one, so these scores are less reliable.")
        p = score(model, encode_urls(urls, vocab, L))
        kind = "url (CNN)"
    elif "events" in cols:
        model, vocab, L, thr = load_detector("log")
        seqs = [parse_events(t) for t in df[cols["events"]]]
        empty = sum(len(s) == 0 for s in seqs)
        if empty:
            print(f"NOTE: {empty} row(s) contain no event IDs such as E5. Check these rows by hand.")
        p = score(model, *encode_events(seqs, vocab, L))
        kind = "events (LSTM)"
    else:
        sys.exit("ERROR: the input CSV needs a column named 'url' or 'events'.")
    out = df.copy()
    out["score"] = np.round(p, 6)
    out["alert"] = (p >= thr).astype(int)
    print(f"input column: {kind} | rows: {len(out)} | threshold: {thr:.6f} | alerts: {int(out['alert'].sum())}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python predict.py input.csv output.csv")
    result = predict_frame(pd.read_csv(sys.argv[1], encoding="utf-8-sig"))
    result.to_csv(sys.argv[2], index=False)
    print("saved:", sys.argv[2])
