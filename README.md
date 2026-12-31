# Federated Learning for ECG5000
# Google Colab: paste this whole file into one cell and run.
from IPython.display import display

# ===== Step 1 =====
import os, time, zipfile, io, urllib.request, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, roc_auc_score,
                             average_precision_score, confusion_matrix)

# ---------------- configuration ----------------
SEEDS           = [0, 1, 2]    # repeat everything with different splits / partitions / initialisations
NUM_CLIENTS     = 5            # K
ROUNDS          = 20           # R communication rounds
LOCAL_EPOCHS    = 2            # E local epochs per round
CLIENT_FRACTION = 1.0          # C, fraction of clients that take part in each round
BATCH_SIZE      = 64
LEARNING_RATE   = 1e-3
DIRICHLET_ALPHA = 0.5          # smaller = more skewed clients
FEDPROX_MU      = 0.01         # strength of the FedProx proximal term
TEST_SIZE       = 0.20         # global held-out test set
LOCAL_VAL_SIZE  = 0.20         # share of each client's shard kept for local validation

torch.set_num_threads(min(4, os.cpu_count() or 1))
DEVICE = torch.device("cpu")
os.makedirs("results", exist_ok=True)
os.makedirs("data", exist_ok=True)
sns.set_theme(style="whitegrid")

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

# ===== Step 2 =====
HF_URL  = "https://huggingface.co/datasets/sktime/tsc-datasets/resolve/main/ECG5000/{f}"
ZIP_URL = "https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip"
FILES   = ["ECG5000_TRAIN.ts", "ECG5000_TEST.ts"]

def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()

def ensure_data(data_dir="data"):
    if all(os.path.exists(os.path.join(data_dir, f)) for f in FILES):
        return
    try:
        for f in FILES:
            with open(os.path.join(data_dir, f), "wb") as fh:
                fh.write(_get(HF_URL.format(f=f)))
        print("Downloaded ECG5000 from Hugging Face mirror")
        return
    except Exception as e:
        print("Mirror 1 failed:", e)
    try:
        z = zipfile.ZipFile(io.BytesIO(_get(ZIP_URL)))
        for f in FILES:
            with open(os.path.join(data_dir, f), "wb") as fh:
                fh.write(z.read(f))
        print("Downloaded ECG5000 from timeseriesclassification.com")
        return
    except Exception as e:
        print("Mirror 2 failed:", e)
    raise RuntimeError("Could not download ECG5000. Put ECG5000_TRAIN.ts and ECG5000_TEST.ts in the data/ folder.")

def read_ts(path):
    """Read a univariate .ts file: each line after @data is 'v1,v2,...,vT:label'."""
    X, y, started = [], [], False
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not started:
                started = line.lower().startswith("@data")
                continue
            if not line:
                continue
            series, label = line.rsplit(":", 1)
            X.append([np.nan if v.strip() in ("?", "NaN", "nan", "") else float(v) for v in series.split(",")])
            y.append(label.strip())
    return np.array(X, dtype=np.float32), np.array(y)

ensure_data()
X_a, y_a = read_ts("data/ECG5000_TRAIN.ts")
X_b, y_b = read_ts("data/ECG5000_TEST.ts")
X_raw = np.vstack([X_a, X_b])
labels_raw = np.concatenate([y_a, y_b])
print("Beats:", X_raw.shape)

# ===== Step 3 =====
def clean_signals(X):
    X = X.copy()
    keep = ~np.isnan(X).all(axis=1)
    X = X[keep]
    n_missing = int(np.isnan(X).sum())
    if n_missing:
        for i in np.where(np.isnan(X).any(axis=1))[0]:
            row = X[i]; idx = np.arange(len(row)); ok = ~np.isnan(row)
            X[i] = np.interp(idx, idx[ok], row[ok])
    print(f"Dropped {(~keep).sum()} empty beats, interpolated {n_missing} missing values")
    return X, keep

X_clean, keep = clean_signals(X_raw)
labels_clean = labels_raw[keep]
classes = sorted(np.unique(labels_clean), key=lambda s: int(s))
label_to_int = {c: i for i, c in enumerate(classes)}
y_all = np.array([label_to_int[c] for c in labels_clean])
NUM_CLASSES = len(classes)

# per-beat z-score normalisation (each beat is scaled on its own, so nothing is shared between clinics)
X_all = (X_clean - X_clean.mean(axis=1, keepdims=True)) / (X_clean.std(axis=1, keepdims=True) + 1e-8)
X_all = X_all.astype(np.float32)

counts = pd.Series(y_all).value_counts().sort_index()
print("Class counts (original label -> count):", {classes[i]: int(c) for i, c in counts.items()})
print("Sequence length:", X_all.shape[1])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.barplot(x=[classes[i] for i in counts.index], y=counts.values, ax=axes[0], color="#4c78a8")
axes[0].set_title("Class distribution (all 5000 beats)"); axes[0].set_xlabel("Class"); axes[0].set_ylabel("Beats")
for c in range(NUM_CLASSES):
    axes[1].plot(X_all[y_all == c][:20].mean(axis=0), label=f"Class {classes[c]}")
axes[1].set_title("Average beat per class (first 20 beats)"); axes[1].legend()
plt.tight_layout(); plt.savefig("results/01_data_overview.png", dpi=150); plt.show()

# ===== Step 4 =====
def iid_partition(y, K, rng):
    parts = [[] for _ in range(K)]
    for c in np.unique(y):
        ids = np.where(y == c)[0]; rng.shuffle(ids)
        for k, chunk in enumerate(np.array_split(ids, K)):
            parts[k] += chunk.tolist()
    return [np.array(p) for p in parts]

def dirichlet_partition(y, K, alpha, rng, min_size=30):
    while True:  # resample until every client has a usable amount of data
        parts = [[] for _ in range(K)]
        for c in np.unique(y):
            ids = np.where(y == c)[0]; rng.shuffle(ids)
            p = rng.dirichlet(alpha * np.ones(K))
            cuts = (np.cumsum(p) * len(ids)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(ids, cuts)):
                parts[k] += chunk.tolist()
        if min(len(p) for p in parts) >= min_size:
            return [np.array(p) for p in parts]

def to_tensors(X, y):
    return torch.tensor(X).unsqueeze(1), torch.tensor(y, dtype=torch.long)

def make_clients(parts, X, y, seed):
    clients = []
    for k, idx in enumerate(parts):
        try:
            tr, va = train_test_split(idx, test_size=LOCAL_VAL_SIZE, stratify=y[idx], random_state=seed + k)
        except ValueError:  # some class has a single beat on this client
            tr, va = train_test_split(idx, test_size=LOCAL_VAL_SIZE, random_state=seed + k)
        Xtr, ytr = to_tensors(X[tr], y[tr]); Xva, yva = to_tensors(X[va], y[va])
        clients.append(dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva))
    return clients

def class_counts(clients):
    return np.array([np.bincount(np.concatenate([c["ytr"].numpy(), c["yva"].numpy()]), minlength=NUM_CLASSES) for c in clients])

# ===== Step 5 =====
class ECGNet(nn.Module):
    def __init__(self, n_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), nn.GroupNorm(4, 16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.GroupNorm(4, 32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4, 64), nn.ReLU(),
                                        nn.Dropout(0.3), nn.Linear(64, n_classes))
    def forward(self, x):
        return self.classifier(self.features(x))

N_PARAMS = sum(p.numel() for p in ECGNet().parameters())
print("Trainable parameters:", N_PARAMS)

# ===== Step 6 =====
def local_class_weights(y):
    cnt = np.bincount(y.numpy(), minlength=NUM_CLASSES).astype(np.float64)
    w = 1.0 / np.sqrt(cnt + 1.0)
    return torch.tensor(w / w.mean(), dtype=torch.float32)

def local_train(global_state, Xtr, ytr, epochs, mu=0.0, seed=0):
    model = ECGNet(); model.load_state_dict(global_state); model.train()
    ref = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    w = local_class_weights(ytr)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH_SIZE, shuffle=True, generator=g)
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb, weight=w)
            if mu > 0:
                loss = loss + (mu / 2) * sum(((p - r) ** 2).sum() for p, r in zip(model.parameters(), ref))
            loss.backward(); opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}

def fedavg_aggregate(states, sizes):
    total = float(sum(sizes))
    return {k: sum(s[k] * (n / total) for s, n in zip(states, sizes)) for k in states[0]}

# ===== Step 7 =====
@torch.no_grad()
def predict_proba(model, X):
    model.eval()
    p = F.softmax(model(X), dim=1).double().numpy()
    return p / p.sum(axis=1, keepdims=True)

def compute_metrics(y_true, proba):
    y_pred = proba.argmax(axis=1)
    out = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ["macro", "weighted"]:
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = p, r, f
    Y = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    out["roc_auc_macro"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=list(range(NUM_CLASSES)))
    out["pr_auc_macro"] = average_precision_score(Y, proba, average="macro")
    return out, y_pred

def evaluate_round(model, data, rnd, method, seed):
    m, _ = compute_metrics(data["yte"].numpy(), predict_proba(model, data["Xte"]))
    pv = predict_proba(model, data["Xva"]); yv = data["yva"].numpy()
    row = {"method": method, "seed": seed, "round": rnd, **m,
           "val_accuracy": accuracy_score(yv, pv.argmax(1)),
           "val_f1_macro": precision_recall_fscore_support(yv, pv.argmax(1), average="macro", zero_division=0)[2]}
    return row

def run_federated(method, clients, data, init_state, mu, seed):
    rng = np.random.default_rng(seed + 1000)
    global_model = ECGNet(); global_model.load_state_dict(init_state)
    history, t0 = [], time.time()
    n_part = max(1, int(round(CLIENT_FRACTION * len(clients))))
    for rnd in range(1, ROUNDS + 1):
        chosen = rng.choice(len(clients), size=n_part, replace=False)
        states, sizes = [], []
        for k in chosen:
            c = clients[k]
            states.append(local_train(global_model.state_dict(), c["Xtr"], c["ytr"], LOCAL_EPOCHS, mu, seed * 100000 + rnd * 100 + int(k)))
            sizes.append(len(c["ytr"]))
        global_model.load_state_dict(fedavg_aggregate(states, sizes))
        history.append(evaluate_round(global_model, data, rnd, method, seed))
    seconds = time.time() - t0
    comm_mb = ROUNDS * n_part * 2 * N_PARAMS * 4 / 1e6   # weights down and up, float32
    return global_model, history, {"method": method, "seed": seed, "seconds": seconds, "comm_MB_total": comm_mb}

def run_centralized(method, clients, data, init_state, seed):
    Xtr = torch.cat([c["Xtr"] for c in clients]); ytr = torch.cat([c["ytr"] for c in clients])
    model = ECGNet(); model.load_state_dict(init_state)
    state, history, t0 = init_state, [], time.time()
    for rnd in range(1, ROUNDS + 1):  # one "round" = LOCAL_EPOCHS epochs, so the curves line up with FL
        state = local_train(state, Xtr, ytr, LOCAL_EPOCHS, 0.0, seed * 100000 + rnd)
        model.load_state_dict(state)
        history.append(evaluate_round(model, data, rnd, method, seed))
    return model, history, {"method": method, "seed": seed, "seconds": time.time() - t0, "comm_MB_total": 0.0}

# ===== Step 8 =====
all_hist, sys_rows, per_class_rows = [], [], []
cm_sum, dist_example = {}, {}
METHODS = ["FedAvg (IID)", "FedAvg (Non-IID)", "FedProx (Non-IID)", "Centralized"]

for seed in SEEDS:
    print(f"=== seed {seed} ===")
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    idx_pool, idx_test = train_test_split(np.arange(len(y_all)), test_size=TEST_SIZE, stratify=y_all, random_state=seed)
    Xte, yte = to_tensors(X_all[idx_test], y_all[idx_test])

    X_pool, y_pool = X_all[idx_pool], y_all[idx_pool]
    parts = {"IID": iid_partition(y_pool, NUM_CLIENTS, rng),
             "Non-IID": dirichlet_partition(y_pool, NUM_CLIENTS, DIRICHLET_ALPHA, rng)}
    clients = {s: make_clients(p, X_pool, y_pool, seed) for s, p in parts.items()}
    if seed == SEEDS[0]:
        dist_example = {s: class_counts(c) for s, c in clients.items()}

    torch.manual_seed(seed)
    init_state = {k: v.clone() for k, v in ECGNet().state_dict().items()}

    plan = [("FedAvg (IID)", "IID", 0.0), ("FedAvg (Non-IID)", "Non-IID", 0.0), ("FedProx (Non-IID)", "Non-IID", FEDPROX_MU)]
    for method, scheme, mu in plan + [("Centralized", "IID", None)]:
        cl = clients[scheme]
        data = {"Xte": Xte, "yte": yte,
                "Xva": torch.cat([c["Xva"] for c in cl]), "yva": torch.cat([c["yva"] for c in cl])}
        if mu is None:
            model, hist, sysm = run_centralized(method, cl, data, init_state, seed)
        else:
            model, hist, sysm = run_federated(method, cl, data, init_state, mu, seed)
        all_hist += hist; sys_rows.append(sysm)

        proba = predict_proba(model, Xte)
        _, y_pred = compute_metrics(yte.numpy(), proba)
        cm = confusion_matrix(yte.numpy(), y_pred, labels=list(range(NUM_CLASSES)))
        cm_sum[method] = cm_sum.get(method, 0) + cm
        p, r, f, s = precision_recall_fscore_support(yte.numpy(), y_pred, labels=list(range(NUM_CLASSES)), zero_division=0)
        for c in range(NUM_CLASSES):
            per_class_rows.append({"method": method, "seed": seed, "class": classes[c],
                                   "precision": p[c], "recall": r[c], "f1": f[c], "support": int(s[c])})
        last = hist[-1]
        print(f"  {method:20s} acc={last['accuracy']:.4f}  macroF1={last['f1_macro']:.4f}  time={sysm['seconds']:.0f}s")

hist_df = pd.DataFrame(all_hist)
hist_df.to_csv("results/history_all_rounds.csv", index=False)

# ===== Step 9 =====
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, (scheme, cnt) in zip(axes, dist_example.items()):
    bottom = np.zeros(NUM_CLIENTS)
    for c in range(NUM_CLASSES):
        ax.bar([f"Client {k+1}" for k in range(NUM_CLIENTS)], cnt[:, c], bottom=bottom, label=f"Class {classes[c]}")
        bottom += cnt[:, c]
    ax.set_title(f"{scheme} partition"); ax.set_ylabel("Beats")
axes[1].legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout(); plt.savefig("results/02_client_distributions.png", dpi=150); plt.show()

# ===== Step 10 =====
METRICS = ["accuracy", "precision_macro", "precision_weighted", "recall_macro", "recall_weighted",
           "f1_macro", "f1_weighted", "roc_auc_macro", "pr_auc_macro"]
final = hist_df[hist_df["round"] == ROUNDS]
agg = final.groupby("method")[METRICS].agg(["mean", "std"]).reindex(METHODS)
summary = pd.DataFrame({m: agg[m]["mean"].map("{:.4f}".format) + " +/- " + agg[m]["std"].map("{:.4f}".format) for m in METRICS})
summary.to_csv("results/summary_final_metrics.csv")
display(summary)

# ===== Step 11 =====
mean = final.groupby("method")[METRICS].mean()
gap = pd.DataFrame({
    "FedAvg IID minus Non-IID": mean.loc["FedAvg (IID)"] - mean.loc["FedAvg (Non-IID)"],
    "FedProx minus FedAvg (Non-IID)": mean.loc["FedProx (Non-IID)"] - mean.loc["FedAvg (Non-IID)"],
    "Centralized minus FedAvg (IID)": mean.loc["Centralized"] - mean.loc["FedAvg (IID)"],
}).round(4)
gap.to_csv("results/iid_vs_noniid_gap.csv")
display(gap)

# ===== Step 12 =====
pc = pd.DataFrame(per_class_rows)
pc_mean = pc.groupby(["method", "class"])[["precision", "recall", "f1", "support"]].mean().round(4).reindex(METHODS, level=0)
pc_mean.to_csv("results/per_class_metrics.csv")
display(pc_mean)

# ===== Step 13 =====
sysdf = pd.DataFrame(sys_rows).groupby("method")[["seconds", "comm_MB_total"]].mean().reindex(METHODS).round(2)
sysdf.insert(0, "parameters", N_PARAMS)
sysdf["comm_MB_per_round"] = (sysdf["comm_MB_total"] / ROUNDS).round(3)
sysdf.to_csv("results/system_metrics.csv")
display(sysdf)

# ===== Step 14 =====
colors = {"FedAvg (IID)": "#4c78a8", "FedAvg (Non-IID)": "#e45756", "FedProx (Non-IID)": "#f58518", "Centralized": "#54a24b"}
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for ax, (col, title) in zip(axes, [("accuracy", "Test accuracy"), ("f1_macro", "Test macro F1"), ("val_accuracy", "Pooled local validation accuracy")]):
    for m in METHODS:
        g = hist_df[hist_df["method"] == m].groupby("round")[col].agg(["mean", "std"]).fillna(0)
        ax.plot(g.index, g["mean"], label=m, color=colors[m], lw=2)
        ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=colors[m], alpha=0.15)
    ax.set_title(title + " vs round"); ax.set_xlabel("Communication round")
axes[0].legend()
plt.tight_layout(); plt.savefig("results/03_metrics_vs_round.png", dpi=150); plt.show()

# ===== Step 15 =====
fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
for ax, m in zip(axes, METHODS):
    cm = cm_sum[m]
    norm = cm / cm.sum(axis=1, keepdims=True)
    sns.heatmap(norm, annot=cm, fmt="d", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                xticklabels=classes, yticklabels=classes)
    ax.set_title(m); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
plt.tight_layout(); plt.savefig("results/04_confusion_matrices.png", dpi=150); plt.show()

# ===== Step 16 =====
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, col in zip(axes, ["recall", "f1"]):
    sns.barplot(data=pc, x="class", y=col, hue="method", hue_order=METHODS, palette=colors, errorbar="sd", ax=ax)
    ax.set_title(f"Per-class {col} (final round)"); ax.set_xlabel("Class"); ax.set_ylim(0, 1.05)
axes[0].legend_.remove()
plt.tight_layout(); plt.savefig("results/05_per_class_scores.png", dpi=150); plt.show()
