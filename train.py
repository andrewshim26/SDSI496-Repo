import argparse
import csv
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# TODO, Equal amont per state for stratified sample, (4k per state) survey weight are based off population
# TODO, Add another hidden layer
# TODO, Document all logging
parser = argparse.ArgumentParser(description="Train urban binary classifier")
parser.add_argument(
    "--device",
    choices=["cpu", "gpu"],
    default="cpu",
)
parser.add_argument(
    "--hidden_size",
    choices=["64", "128", "256"],
    default = "128",
)
parser.add_argument(
    "--epochs",
    choices=["32", "64", "128"],
    default = "32",
)
parser.add_argument(
    "--lr",
    choices=["0.1", "0.01", "0.001"],
    default = "0.01",
)

args = parser.parse_args()

USE_GPU = args.device == "gpu"
HIDDEN_SIZE = int(args.hidden_size)
EPOCHS = int(args.epochs)
LR = float(args.lr)

# Try to feed more data, just don't make poor laptop blow up, max is 183,372,306
CPU_ROWS = 183_372_306

CSV_PATH = "./data/synthetic_full.csv"
TARGET_COL = "is_urban"
TEST_SIZE = 0.20
RANDOM_SEED = 42

BATCH_SIZE  = 2048 if USE_GPU else 256

# 77 feature columns
FEATURE_COLS = [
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
    "HTYPE_Noninstitutional facilities", "AGE_Under 5 years",
    "AGE_5 to 9 years", "AGE_10 to 14 years", "AGE_15 to 17 years",
    "AGE_18 and 19 years", "AGE_20 years", "AGE_21 years",
    "AGE_22 to 24 years", "AGE_25 to 29 years", "AGE_30 to 34 years",
    "AGE_35 to 39 years", "AGE_40 to 44 years", "AGE_45 to 49 years",
    "AGE_50 to 54 years", "AGE_55 to 59 years", "AGE_60 and 61 years",
    "AGE_62 to 64 years", "AGE_65 and 66 years", "AGE_67 to 69 years",
    "AGE_70 to 74 years", "AGE_75 to 79 years", "AGE_80 to 84 years",
    "AGE_85 years and over", "ETHN_Not Hispanic or Latino",
    "ETHN_Hispanic or Latino", "RACE_White alone",
    "RACE_Black or African American alone",
    "RACE_American Indian and Alaska Native alone", "RACE_Asian alone",
    "RACE_Native Hawaiian and Other Pacific Islander alone",
    "RACE_Some Other Race alone", "RACE_Two or More Races",
    "SEX_Male", "SEX_Female",
]

REQUIRED_COLS = FEATURE_COLS + [TARGET_COL, "STATEA"]

# On GPU we load the full dataset. On CPU we cap at CPU_ROWS
row_limit = None if USE_GPU else CPU_ROWS
limit_msg = "all rows" if USE_GPU else f"first {CPU_ROWS:,} rows (CPU test mode)"
print(f"Loading CSV → RAM  ({limit_msg}) ...")

vocab: dict[str, int] = {}

with open(CSV_PATH, newline="", encoding="utf-8") as fh:
    reader = csv.reader(fh)
    header = next(reader)
    col_idx = {name: i for i, name in enumerate(header)}
    missing = [c for c in REQUIRED_COLS if c not in col_idx]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    feat_idx = [col_idx[c] for c in FEATURE_COLS]
    target_idx = col_idx[TARGET_COL]
    state_idx  = col_idx["STATEA"]

    # Pre-allocate based on known or estimated row count
    n_alloc = row_limit if row_limit is not None else CPU_ROWS
    n_feats = len(feat_idx)
    X = np.zeros((n_alloc, n_feats), dtype=np.uint8)
    y = np.zeros(n_alloc, dtype=np.uint8)
    state_ids = np.zeros(n_alloc, dtype=np.uint8)

    n_rows = 0
    for row in reader:
        if n_rows >= n_alloc:
            break
        X[n_rows] = [float(row[fi]) for fi in feat_idx]
        y[n_rows] = float(row[target_idx])
        sid = row[state_idx]
        if sid not in vocab:
            vocab[sid] = len(vocab)
        state_ids[n_rows] = vocab[sid]
        n_rows += 1

print(f"  Rows loaded : {n_rows:,}")
print(f"  Shape : {X.shape}  |  Label balance: {y.mean()*100:.1f}% positive")

# Per-state survey weights  w_i = 1 / n_s 
counts = np.bincount(state_ids)
row_weights = (1.0 / counts[state_ids]).astype(np.float32)

id_to_state = {v: k for k, v in vocab.items()}
state_weight_map = {id_to_state[i]: 1.0 / float(c)
                    for i, c in enumerate(counts) if c > 0}

print(f"\nPer-state survey weights  (w_i = 1 / n_s)")
print(f"  Unique states : {len(vocab)}")
print(f"  Min w_i : {row_weights.min():.8f}  "
      f"(largest state,  n_s = {int(round(1/row_weights.min())):,})")
print(f"  Max w_i : {row_weights.max():.8f}  "
      f"(smallest state, n_s = {int(round(1/row_weights.max())):,})")
# Crashes w/ full size around here

# Stratify jointly on label × state so both splits mirror the full state × label distribution.
strat_key = (state_ids * 2 + y.astype(np.int16)).astype(np.int32)

idx = np.arange(n_rows, dtype=np.int32)
idx_train, idx_test = train_test_split(
    idx,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=strat_key,
)

X_train, X_test = X[idx_train], X[idx_test]
y_train, y_test = y[idx_train], y[idx_test]
w_train, w_test = row_weights[idx_train],  row_weights[idx_test]

print(f"\nTrain size : {len(idx_train):,}  |  Test size : {len(idx_test):,}")
print(f"Label balance (train): {y_train.mean()*100:.1f}% positive\n")

def make_loader(X_np, y_np, w_np, batch_size, shuffle, pin):
    ds = TensorDataset(
        torch.from_numpy(X_np),
        torch.from_numpy(y_np),
        torch.from_numpy(w_np),
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4 if USE_GPU else 0,
        pin_memory=pin,
        persistent_workers=USE_GPU,
    )

pin = USE_GPU and torch.cuda.is_available()
train_loader = make_loader(X_train, y_train, w_train, BATCH_SIZE,       shuffle=True,  pin=pin)
test_loader  = make_loader(X_test,  y_test,  w_test,  BATCH_SIZE * 4,   shuffle=False, pin=pin)

class BinaryClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def weighted_bce_loss(logits, targets, sample_weights, pos_weight):
    """
    Survey-weighted BCE loss.

        L = ( Σ_{i∈B} w_i · BCE(ŷ_i, y_i) ) / Σ_{i∈B} w_i

    Dividing by Σ w_i (not batch size) keeps the loss scale stable across
    batches that draw from rare vs. common states.
    """
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, targets,
        pos_weight=pos_weight,
        reduction="none",
    )
    return (bce * sample_weights).sum() / sample_weights.sum()


def control_loss(logits, targets, sample_weights, pos_weight):
    """Unweighted BCE baseline — all survey weights set to 1."""
    ones = torch.ones_like(sample_weights)
    return weighted_bce_loss(logits, targets, ones, pos_weight)


def train_model(model, train_loader, test_loader, criterion_fn, device, label):
    optimizer  = torch.optim.Adam(model.parameters(), lr=LR)
    pos_weight = torch.tensor(
        [(1 - y_train.mean()) / y_train.mean()], dtype=torch.float16
    ).to(device)

    # AMP: float16 forward pass on GPU gives ~2x throughput; disabled on CPU
    # because CPU AMP rarely helps and can slow things down.
    use_amp = USE_GPU and device.type == "cuda"
    scaler  = torch.amp.GradScaler(enabled=use_amp)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    print(f"\n{'─'*55}")
    print(f"  Training: {label}  (device={device}, AMP={use_amp})")
    print(f"{'─'*55}")
    print(f"{'Epoch':>6}  {'Train Loss':>11}  {'Val Loss':>9}  {'Val Acc':>8}")
    print(f"{'─'*42}")

    for epoch in range(1, EPOCHS + 1):
        # ── train ──
        model.train()
        train_loss  = 0.0
        train_w_sum = 0.0
        for xb, yb, wb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            wb = wb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion_fn(model(xb), yb, wb, pos_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss  += loss.item() * wb.sum().item()
            train_w_sum += wb.sum().item()
        train_loss /= train_w_sum

        # ── validate ──
        model.eval()
        val_loss, val_w_sum = 0.0, 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for xb, yb, wb in test_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                wb = wb.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(xb)
                    batch_loss = criterion_fn(logits, yb, wb, pos_weight)
                val_loss  += batch_loss.item() * wb.sum().item()
                val_w_sum += wb.sum().item()
                preds = (torch.sigmoid(logits) >= 0.5).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(yb.cpu().numpy())
        val_loss /= val_w_sum
        val_acc = accuracy_score(all_labels, all_preds)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if epoch % 5 == 0 or epoch == 1:
            print(f"{epoch:>6}  {train_loss:>11.6f}  {val_loss:>9.6f}  {val_acc:>8.4f}")

    return model, history


def evaluate(model, test_loader, device, label):
    """
    Reports both standard and survey-weighted metrics.

    All weighted metrics follow the paper's generalised form:
        metric_w = f(A; D_train, D_test)  with sample_weight = w_i

    Weighted accuracy:
        acc_w = ( Σ_i w_i · 1[ŷ_i == y_i] ) / Σ_i w_i

    Weighted ROC-AUC and precision/recall/F1 pass survey weights directly
    to scikit-learn via sample_weight
    """
    model.eval()
    all_probs, all_preds, all_labels, all_weights = [], [], [], []
    with torch.no_grad():
        for xb, yb, wb in test_loader:
            xb = xb.to(device)
            probs = torch.sigmoid(model(xb)).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend((probs >= 0.5).astype(int))
            all_labels.extend(yb.numpy())
            all_weights.extend(wb.numpy())

    w = np.array(all_weights)
    correct = (np.array(all_preds) == np.array(all_labels)).astype(float)
    weighted_acc = (w * correct).sum() / w.sum()

    print(f"\n── {label} — Test Set Results {'─'*20}")
    print("Unweighted metrics:")
    print(classification_report(all_labels, all_preds,
                                 target_names=["Not Urban", "Urban"]))
    print("Survey-weighted metrics:")
    print(classification_report(all_labels, all_preds,
                                 target_names=["Not Urban", "Urban"],
                                 sample_weight=w))
    print(f"Unweighted Accuracy : {accuracy_score(all_labels, all_preds):.4f}")
    print(f"Survey-Weighted Acc : {weighted_acc:.4f}")
    print(f"Unweighted ROC-AUC  : {roc_auc_score(all_labels, all_probs):.4f}")
    print(f"Survey-Weighted AUC : {roc_auc_score(all_labels, all_probs, sample_weight=w):.4f}")


INPUT_SIZE = X_train.shape[1]

if USE_GPU and torch.cuda.is_available():
    device = torch.device("cuda")
elif USE_GPU:
    print("Warning: --device gpu requested but no CUDA device found; falling back to CPU.")
    device = torch.device("cpu")
else:
    device = torch.device("cpu")

print(f"Device : {device}")

control_model = BinaryClassifier(INPUT_SIZE, HIDDEN_SIZE).to(device)
treatment_model = BinaryClassifier(INPUT_SIZE, HIDDEN_SIZE).to(device)

if USE_GPU and hasattr(torch, "compile"):
    control_model = torch.compile(control_model)
    treatment_model = torch.compile(treatment_model)
    print("torch.compile() enabled")

control_model, ctrl_history  = train_model(
    control_model, train_loader, test_loader,
    control_loss, device, "Control Model  (unweighted BCE)"
)
treatment_model, treat_history = train_model(
    treatment_model, train_loader, test_loader,
    weighted_bce_loss, device, "Treatment Model  (survey-weighted BCE)"
)

evaluate(control_model, test_loader, device, "Control Model")
evaluate(treatment_model, test_loader, device, "Treatment Model")

shared_meta = {
    "input_size" : INPUT_SIZE,
    "hidden_size" : HIDDEN_SIZE,
    "feature_cols" : FEATURE_COLS,
    "target_col" : TARGET_COL,
    "state_weight_map": {str(k): float(v) for k, v in state_weight_map.items()},
}

torch.save({"model_state_dict": control_model.state_dict(),
            "history": ctrl_history, **shared_meta},
           "./model/control_classifier.pt")

torch.save({"model_state_dict": treatment_model.state_dict(),
            "history": treat_history, **shared_meta},
           "./model/treatment_classifier.pt")

with open("./log/control_history.json",   "w") as f: json.dump(ctrl_history,  f)
with open("./log/treatment_history.json", "w") as f: json.dump(treat_history, f)

print("\nSaved → ./model/control_classifier.pt")
print("Saved → ./model/treatment_classifier.pt")
print("Saved → ./log/control_history.json")
print("Saved → ./log/treatment_history.json")
