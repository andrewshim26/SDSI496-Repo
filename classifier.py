import gc
import argparse
import csv
import json
import itertools
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    precision_score, recall_score, f1_score,
)

parser = argparse.ArgumentParser(description="Train urban binary classifier")
parser.add_argument(
    "--init",
    action="store_true",
    help="(First-run only) Scan CSV to build state_populations.json and ./data/synthetic_sample.csv, then exit.",
)
parser.add_argument(
    "--sweep",
    action="store_true",
    help="Run all combinations of hidden_size, epochs, and lr, logging results to markdown.",
)
parser.add_argument(
    "--hidden_size",
    choices=["64", "128", "256"],
    default="128",
)
parser.add_argument(
    "--epochs",
    choices=["32", "64", "128"],
    default="32",
)
parser.add_argument(
    "--lr",
    choices=["0.1", "0.01", "0.001"],
    default="0.01",
)
parser.add_argument(
    "--samples_per_state",
    type=int,
    default=4000,
    help="Max rows to sample per state (stratified, equal per state). Default: 4000.",
)
parser.add_argument(
    "--folds",
    type=int,
    default=5,
    help="Number of cross-validation folds (default: 5).",
)

args = parser.parse_args()

HIDDEN_SIZE = int(args.hidden_size)
EPOCHS = int(args.epochs)
LR = float(args.lr)
SAMPLES_PER_STATE = args.samples_per_state
N_FOLDS = args.folds

CSV_PATH = "./data/synthetic_full.csv"
TARGET_COL = "is_urban"
TEST_SIZE = 0.20
RANDOM_SEED = 42
BATCH_SIZE = 256

# Dropped: SEX_Female, ETHN_Hispanic or Latino, HTYPE_Noninstitutional facilities, AGE_85 years and over, RACE_Two or More Races, due to overfitting issues
FEATURE_COLS = [
    "STATEA",
    "All Teeth Lost", "Annual Checkup", "Any Disability", "Arthritis",
    "Binge Drinking", "COPD", "Cancer (non-skin) or Melanoma",
    "Cholesterol Screening", "Cognitive Disability",
    "Colorectal Cancer Screening", "Coronary Heart Disease", "Current Asthma",
    "Current Cigarette Smoking", "Dental Visit", "Depression", "Diabetes",
    "Food Insecurity", "Food Stamps", "Frequent Mental Distress",
    "Frequent Physical Distress", "General Health", "Health Insurance",
    "Hearing Disability", "High Blood Pressure",
    "High Blood Pressure Medication", "High Cholesterol",
    "Housing Insecurity", "Independent Living Disability",
    "Lack of Social/Emotional Support", "Loneliness", "Mammography",
    "Mobility Disability", "Obesity", "Physical Inactivity",
    "Self-care Disability", "Short Sleep Duration", "Stroke",
    "Transportation Barriers", "Utility Services Threat", "Vision Disability",
    "HTYPE_Household", "HTYPE_Institutional facilities",
    "AGE_Under 5 years",
    "AGE_5 to 9 years", "AGE_10 to 14 years", "AGE_15 to 17 years",
    "AGE_18 and 19 years", "AGE_20 years", "AGE_21 years",
    "AGE_22 to 24 years", "AGE_25 to 29 years", "AGE_30 to 34 years",
    "AGE_35 to 39 years", "AGE_40 to 44 years", "AGE_45 to 49 years",
    "AGE_50 to 54 years", "AGE_55 to 59 years", "AGE_60 and 61 years",
    "AGE_62 to 64 years", "AGE_65 and 66 years", "AGE_67 to 69 years",
    "AGE_70 to 74 years", "AGE_75 to 79 years", "AGE_80 to 84 years",
    "ETHN_Not Hispanic or Latino",
    "RACE_White alone",
    "RACE_Black or African American alone",
    "RACE_American Indian and Alaska Native alone", "RACE_Asian alone",
    "RACE_Native Hawaiian and Other Pacific Islander alone",
    "RACE_Some Other Race alone",
    "SEX_Male",
]
STATEA_COL_IDX = FEATURE_COLS.index("STATEA")

# Reservoir sampling (memory-efficient, holds only num_states x 4000 rows in memory)
if args.init:
    print(f"--init: scanning {CSV_PATH} (samples_per_state={SAMPLES_PER_STATE}) ...")
    with open(CSV_PATH, newline="", encoding="utf-8") as _fh:
        _hdr = next(csv.reader(_fh))

    _col_idx = {n: i for i, n in enumerate(_hdr)}
    _sidx = _col_idx["STATEA"]
    _feat_idx = [_col_idx[c] for c in FEATURE_COLS if c in _col_idx]
    _target_idx = _col_idx[TARGET_COL]
    _hdr_out = ["STATEA"] + [c for c in FEATURE_COLS if c in _col_idx] + [TARGET_COL]
    _n_cols = len(_feat_idx) + 2

    _full_pop_counts: dict[str, int] = {}
    with open(CSV_PATH, newline="", encoding="utf-8") as _fh:
        _r = csv.reader(_fh)
        next(_r)
        for _row in _r:
            _sid = _row[_sidx]
            _full_pop_counts[_sid] = _full_pop_counts.get(_sid, 0) + 1

    _pop_log_path = "./log/state_populations.json"
    os.makedirs("./log", exist_ok=True)
    with open(_pop_log_path, "w") as _pop_fh:
        json.dump({"csv_path": CSV_PATH, "state_populations": _full_pop_counts}, _pop_fh, indent=2)
    print(f"  State populations logged  -> {_pop_log_path}")

    _rng = np.random.default_rng(RANDOM_SEED)
    _state_bufs: dict[str, np.ndarray] = {}
    _state_fill: dict[str, int] = {}

    for _sid, _cnt in _full_pop_counts.items():
        _cap = min(_cnt, SAMPLES_PER_STATE)
        _state_bufs[_sid] = np.empty((_cap, _n_cols), dtype=object)
        _state_fill[_sid] = 0

    _state_seen: dict[str, int] = {}

    with open(CSV_PATH, newline="", encoding="utf-8") as _fh:
        _r = csv.reader(_fh)
        next(_r)
        for _row in _r:
            _sid = _row[_sidx]
            _data = [_sid] + [_row[fi] for fi in _feat_idx] + [_row[_target_idx]]
            _seen = _state_seen.get(_sid, 0) + 1
            _state_seen[_sid] = _seen
            _buf = _state_bufs[_sid]
            _cap = _buf.shape[0]

            if _seen <= _cap:
                _buf[_seen - 1] = _data
                _state_fill[_sid] = _seen
            else:
                _j = _rng.integers(0, _seen)
                if _j < _cap:
                    _buf[_j] = _data

    _parts = [
        _buf[: _state_fill[_sid]]
        for _sid, _buf in _state_bufs.items()
    ]
    _sample_arr = np.concatenate(_parts, axis=0)
    _sample_path = "./data/synthetic_sample.csv"

    with open(_sample_path, "w", newline="", encoding="utf-8") as _csv_fh:
        _w = csv.writer(_csv_fh)
        _w.writerow(_hdr_out)
        _w.writerows(_sample_arr.tolist())

    print(f"  Dataset (X + y) written   -> {_sample_path}  ({len(_sample_arr):,} rows)")
    raise SystemExit(0)

SAMPLE_PATH = "./data/synthetic_sample.csv"
STATE_POP_LOG = "./log/state_populations.json"

print(f"Loading state populations from {STATE_POP_LOG} ...")
with open(STATE_POP_LOG) as _pop_fh:
    _pop_data = json.load(_pop_fh)
    STATE_POPULATIONS: dict[str, int] = _pop_data["state_populations"]

# Stores raw population count from the synthetic_full.csv
state_weight_map: dict[str, float] = {
    fips: float(pop) for fips, pop in STATE_POPULATIONS.items() if pop > 0
}

print(f"Loading dataset from {SAMPLE_PATH} ...")
_rows_X: list[list[float]] = []
_rows_y: list[float] = []

with open(SAMPLE_PATH, newline="", encoding="utf-8") as fh:
    reader = csv.reader(fh)
    header = next(reader)
    col_idx = {name: i for i, name in enumerate(header)}
    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in col_idx]
    if missing:
        raise ValueError(f"Missing columns in {SAMPLE_PATH}: {missing}")
    feat_idx = [col_idx[c] for c in FEATURE_COLS]
    target_idx = col_idx[TARGET_COL]
    for row in reader:
        _rows_X.append([float(row[fi]) for fi in feat_idx])
        _rows_y.append(float(row[target_idx]))

X = np.array(_rows_X, dtype=np.float32)
y = np.array(_rows_y, dtype=np.float32)
del _rows_X, _rows_y
gc.collect()

# One-hot encode STATEA
n_rows = len(y)
state_col = np.array([str(int(v)) for v in X[:, STATEA_COL_IDX]], dtype=object)
_unique_states = sorted(set(state_col))
_state_to_idx = {s: i for i, s in enumerate(_unique_states)}
_n_states = len(_unique_states)
_state_ohe = np.zeros((n_rows, _n_states - 1), dtype=np.float32)
for i, s in enumerate(state_col):
    idx = _state_to_idx[s]
    if idx < _n_states - 1:
        _state_ohe[i, idx] = 1.0
X = np.hstack([X[:, :STATEA_COL_IDX], X[:, STATEA_COL_IDX + 1:], _state_ohe])
del _state_ohe
gc.collect()

print(f"  Rows loaded : {n_rows:,}")
print(f"  Shape : {X.shape}  |  Label balance: {y.mean()*100:.1f}% positive")

# Population counts per state for survey weights
_state_sample_counts: dict[str, int] = {}
for s in state_col:
    _state_sample_counts[s] = _state_sample_counts.get(s, 0) + 1

_default_pop = float(max(STATE_POPULATIONS.values())) if STATE_POPULATIONS else 1.0
_default_sample = float(max(_state_sample_counts.values())) if _state_sample_counts else 1.0

row_weights = np.array(
    [
        state_weight_map.get(s, _default_pop) / _state_sample_counts.get(s, _default_sample)
        for s in state_col
    ],
    dtype=np.float32,
)

print(
    f"  Survey weights : min={row_weights.min():.6f}  "
    f"max={row_weights.max():.6f}  mean={row_weights.mean():.6f}"
)
print(
    f"  States in sample: {len(_state_sample_counts)}  "
    f"States in population log: {len(STATE_POPULATIONS)}"
)

# Stratify on the joint (state, label) stratum so each fold maintains class balance per state
strata = np.array(
    [f"{s}_{int(yi)}" for s, yi in zip(state_col, y.astype(np.int32))],
    dtype=object,
)
del state_col

INPUT_SIZE = X.shape[1]

print(f"\nTotal samples: {n_rows:,}  |  Folds: {N_FOLDS}")
print(f"Label balance: {y.mean()*100:.1f}% positive\n")

def make_loader(X_np, y_np, w_np, batch_size, shuffle):
    ds = TensorDataset(
        torch.from_numpy(X_np),
        torch.from_numpy(y_np),
        torch.from_numpy(w_np),
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
    )

def get_fold_loaders(fold_idx, train_idx, test_idx):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    w_train, w_test = row_weights[train_idx], row_weights[test_idx]
    print(f"  Fold {fold_idx+1}/{N_FOLDS}  train={len(train_idx):,}  val={len(test_idx):,}")
    train_loader = make_loader(X_train, y_train, w_train, BATCH_SIZE, shuffle=True)
    test_loader = make_loader(X_test, y_test, w_test, BATCH_SIZE * 4, shuffle=False)
    return train_loader, test_loader

class BinaryClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)

def weighted_bce_loss(logits, targets, sample_weights):
    """
    Survey-weighted BCE loss.

        L = ( Σ_{i∈B} w_i · BCE(ŷ_i, y_i) ) / Σ_{i∈B} w_i
    """
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, targets,
        reduction="none",
    )
    return (bce * sample_weights).sum() / sample_weights.sum()


def control_loss(logits, targets, sample_weights):
    """Unweighted BCE baseline — all survey weights set to 1."""
    ones = torch.ones_like(sample_weights)
    return weighted_bce_loss(logits, targets, ones)

def train_model(model, train_loader, test_loader, criterion_fn, label, hidden_size, epochs, lr):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = None
    patience = 25
    wait = 0

    print(f"\n{'─'*55}")
    print(f"  Training: {label}")
    print(f"  hidden_size={hidden_size}  epochs={epochs}  lr={lr}")
    print(f"{'─'*55}")
    print(f"{'Epoch':>6}  {'Train Loss':>11}  {'Val Loss':>9}  {'W-Val Acc':>9}")
    print(f"{'─'*42}")

    for epoch in range(1, epochs + 1):
        # train
        model.train()
        train_loss = 0.0
        train_w_sum = 0.0
        for xb, yb, wb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion_fn(model(xb), yb, wb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * wb.sum().item()
            train_w_sum += wb.sum().item()
        train_loss /= train_w_sum

        # validate
        model.eval()
        val_loss, val_w_sum = 0.0, 0.0
        all_preds, all_labels, _all_weights_val = [], [], []
        with torch.no_grad():
            for xb, yb, wb in test_loader:
                logits = model(xb)
                batch_loss = criterion_fn(logits, yb, wb)
                val_loss += batch_loss.item() * wb.sum().item()
                val_w_sum += wb.sum().item()
                preds = (torch.sigmoid(logits) >= 0.5).numpy()
                all_preds.extend(preds)
                all_labels.extend(yb.numpy())
                _all_weights_val.extend(wb.numpy())
        val_loss /= val_w_sum
        _wv = np.array(_all_weights_val, dtype=np.float32)
        _preds = np.array(all_preds)
        _labels = np.array(all_labels)
        val_acc = (_wv * (_preds == _labels)).sum() / _wv.sum()

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))

        # early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            print(f"{epoch:>6}  {train_loss:>11.6f}  {val_loss:>9.6f}  {val_acc:>9.4f}")

        # if wait >= patience:
        #     print(f"  Early stopping at epoch {epoch} (patience={patience})")
        #     break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"  Restored best weights (val_loss={best_val_loss:.6f})")

    return model, history


def evaluate(model, test_loader, label):
    """
    Weighted accuracy:  acc_w = ( Σ_i w_i · 1[ŷ_i == y_i] ) / Σ_i w_i
    Weighted precision: prec_w = ( Σ w_i · 1[ŷ_i==1] · 1[y_i==1] ) / ( Σ w_i · 1[ŷ_i==1] )
    """
    model.eval()
    all_probs, all_preds, all_labels, all_weights = [], [], [], []
    with torch.no_grad():
        for xb, yb, wb in test_loader:
            probs = torch.sigmoid(model(xb)).numpy()
            all_probs.extend(probs)
            all_preds.extend((probs >= 0.5).astype(int))
            all_labels.extend(yb.numpy())
            all_weights.extend(wb.numpy())

    preds = np.array(all_preds)
    labels = np.array(all_labels)
    probs = np.array(all_probs)
    w = np.array(all_weights)

    correct = (preds == labels).astype(float)
    weighted_acc = (w * correct).sum() / w.sum()
    unweighted_acc = accuracy_score(labels, preds)

    unweighted_prec = precision_score(labels, preds, zero_division=0)
    weighted_prec = precision_score(labels, preds, sample_weight=w, zero_division=0)
    unweighted_rec = recall_score(labels, preds, zero_division=0)
    weighted_rec = recall_score(labels, preds, sample_weight=w, zero_division=0)
    unweighted_f1 = f1_score(labels, preds, zero_division=0)
    weighted_f1 = f1_score(labels, preds, sample_weight=w, zero_division=0)

    unweighted_auc = roc_auc_score(labels, probs)
    weighted_auc = roc_auc_score(labels, probs, sample_weight=w)

    print(f"\n── {label} — Test Set Results {'─'*20}")
    print(f"  Unweighted  Acc={unweighted_acc:.4f}  Prec={unweighted_prec:.4f}  "
          f"Rec={unweighted_rec:.4f}  F1={unweighted_f1:.4f}  AUC={unweighted_auc:.4f}")
    print(f"  Weighted    Acc={weighted_acc:.4f}  Prec={weighted_prec:.4f}  "
          f"Rec={weighted_rec:.4f}  F1={weighted_f1:.4f}  AUC={weighted_auc:.4f}")

    return {
        "uw_acc": unweighted_acc, "w_acc": weighted_acc,
        "uw_prec": unweighted_prec, "w_prec": weighted_prec,
        "uw_rec": unweighted_rec, "w_rec": weighted_rec,
        "uw_f1": unweighted_f1, "w_f1": weighted_f1,
        "uw_auc": unweighted_auc, "w_auc": weighted_auc,
    }


SWEEP_HIDDEN_SIZES = [64, 128, 256]
SWEEP_EPOCHS = [64, 128, 256]
SWEEP_LRS = [0.01, 0.001, 0.0001]

METRIC_COLS = [
    "Uw Acc", "W Acc", "Uw Prec", "W Prec", "Uw Rec", "W Rec",
    "Uw F1", "W F1", "Uw AUC", "W AUC",
]
METRIC_KEYS = [
    "uw_acc", "w_acc", "uw_prec", "w_prec", "uw_rec", "w_rec",
    "uw_f1", "w_f1", "uw_auc", "w_auc",
]


def _metrics_row(metrics):
    """Format a dict of metrics into CSV cells."""
    return ",".join(f"{metrics[k]:.4f}" for k in METRIC_KEYS)


def _write_results_csv(csv_path, csv_lines):
    os.makedirs("./log", exist_ok=True)
    with open(csv_path, "w") as f:
        f.write("\n".join(csv_lines) + "\n")


def _csv_header():
    header_cols = "#,hidden_size,epochs,lr,Model," + ",".join(METRIC_COLS) + ",Time (s)"
    return [header_cols]


def _average_metrics(fold_metrics_list):
    """Average a list of metric dicts across folds."""
    avg = {}
    for k in METRIC_KEYS:
        avg[k] = np.mean([m[k] for m in fold_metrics_list])
    return avg


def run_sweep():
    """Train control + treatment for every (hidden_size, epochs, lr) combo with k-fold CV."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"./log/sweep_{timestamp}.csv"
    combos = list(itertools.product(SWEEP_HIDDEN_SIZES, SWEEP_EPOCHS, SWEEP_LRS))
    total = len(combos)

    csv_lines = _csv_header()

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    folds = list(skf.split(X, strata))

    print(f"\n{'═'*60}")
    print(f"  SWEEP MODE — {total} combinations × 2 models × {N_FOLDS} folds")
    print(f"{'═'*60}")

    for run_idx, (hs, ep, lr) in enumerate(combos, start=1):
        print(f"\n[{run_idx}/{total}]  hidden_size={hs}  epochs={ep}  lr={lr}")

        for model_label, criterion_fn, short_name in [
            ("Control  (unweighted BCE)", control_loss, "control"),
            ("Treatment (survey-weighted BCE)", weighted_bce_loss,  "treatment"),
        ]:
            t0 = time.time()
            fold_metrics = []

            for fold_i, (train_idx, test_idx) in enumerate(folds):
                train_loader, test_loader = get_fold_loaders(fold_i, train_idx, test_idx)

                model = BinaryClassifier(INPUT_SIZE, hs)

                model, history = train_model(
                    model, train_loader, test_loader,
                    criterion_fn, f"{model_label} [fold {fold_i+1}]",
                    hidden_size=hs, epochs=ep, lr=lr,
                )
                metrics = evaluate(model, test_loader, f"{model_label} [fold {fold_i+1}]")
                fold_metrics.append(metrics)

                del model, history, train_loader, test_loader
                gc.collect()

            avg_metrics = _average_metrics(fold_metrics)
            elapsed = time.time() - t0

            csv_lines.append(
                f"{run_idx},{hs},{ep},{lr},{short_name},"
                f"{_metrics_row(avg_metrics)},"
                f"{elapsed:.1f}"
            )

        _write_results_csv(csv_path, csv_lines)

    print(f"\nSweep complete. Results → {csv_path}")
    return csv_path


def run_single(hidden_size, epochs, lr):
    """Single-combo training run — trains control + treatment with k-fold CV."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"./log/run_{timestamp}.csv"
    csv_lines = _csv_header()

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    folds = list(skf.split(X, strata))

    for model_label, criterion_fn, short_name in [
        ("Control  (unweighted BCE)", control_loss, "control"),
        ("Treatment (survey-weighted BCE)", weighted_bce_loss,  "treatment"),
    ]:
        t0 = time.time()
        fold_metrics = []

        for fold_i, (train_idx, test_idx) in enumerate(folds):
            train_loader, test_loader = get_fold_loaders(fold_i, train_idx, test_idx)

            model = BinaryClassifier(INPUT_SIZE, hidden_size)

            model, history = train_model(
                model, train_loader, test_loader,
                criterion_fn, f"{model_label} [fold {fold_i+1}]",
                hidden_size=hidden_size, epochs=epochs, lr=lr,
            )
            metrics = evaluate(model, test_loader, f"{model_label} [fold {fold_i+1}]")
            fold_metrics.append(metrics)

            del model, history, train_loader, test_loader
            gc.collect()

        avg_metrics = _average_metrics(fold_metrics)
        elapsed = time.time() - t0

        csv_lines.append(
            f"1,{hidden_size},{epochs},{lr},{short_name},"
            f"{_metrics_row(avg_metrics)},"
            f"{elapsed:.1f}"
        )

    _write_results_csv(csv_path, csv_lines)
    print(f"\nResults → {csv_path}")

if args.sweep:
    run_sweep()
else:
    run_single(HIDDEN_SIZE, EPOCHS, LR)