import torch, torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from dataset import get_dataloader
from model import Mcformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

CSV = r"C:\Users\Nidhish Nair\Desktop\NIT\mcformer\UserBehavior.csv"

BINS = [
    (5,   20,  "5_20"),
    (20,  40,  "20_40"),
    (40,  60,  "40_60"),
    (60,  80,  "60_80"),
    (80,  100, "80_100"),
    (100, 120, "100_120"),
]

# ── Load and preprocess ───────────────────────────────────────
print("Reading CSV...")
df = pd.read_csv(CSV, header=None,
                 names=["user_id","item_id","cate_id","action","timestamp"])

print("Preprocessing...")
action_map = {"pv": 1, "cart": 2, "fav": 3, "buy": 4}
df["action_id"] = df["action"].map(action_map).astype(np.int8)
df["hour"]      = (pd.to_datetime(df["timestamp"], unit="s").dt.hour).astype(np.int8)

# Re-index IDs to compact integers
print("Re-indexing IDs...")
item_vals           = df["item_id"].unique()
cate_vals           = df["cate_id"].unique()
item_encoder        = pd.Series(np.arange(1, len(item_vals)+1), index=item_vals)
cate_encoder        = pd.Series(np.arange(1, len(cate_vals)+1), index=cate_vals)
df["item_id"]       = item_encoder[df["item_id"].values].values
df["cate_id"]       = cate_encoder[df["cate_id"].values].values
N_ITEMS             = len(item_vals) + 2
N_CATES             = len(cate_vals) + 2
print(f"Items: {N_ITEMS} | Cates: {N_CATES}")

# Sort once
print("Sorting...")
df = df.sort_values(["user_id","timestamp"]).reset_index(drop=True)

# ── Fast sequence building using numpy ───────────────────────
print("Building sequences (fast mode)...")

items_arr   = df["item_id"].values
cates_arr   = df["cate_id"].values
actions_arr = df["action_id"].values
hours_arr   = df["hour"].values
times_arr   = df["timestamp"].values
users_arr   = df["user_id"].values

# Find boundaries between users
user_change = np.where(np.diff(users_arr) != 0)[0] + 1
user_starts = np.concatenate([[0], user_change])
user_ends   = np.concatenate([user_change, [len(users_arr)]])

all_samples = []
total_users = len(user_starts)
checkpoint  = total_users // 10

for idx, (us, ue) in enumerate(zip(user_starts, user_ends)):
    if idx % checkpoint == 0:
        print(f"  Processing users: {idx:,}/{total_users:,} "
              f"| Samples so far: {len(all_samples):,}")

    items   = items_arr[us:ue].tolist()
    cates   = cates_arr[us:ue].tolist()
    actions = actions_arr[us:ue].tolist()
    hours   = hours_arr[us:ue].tolist()
    times   = times_arr[us:ue].tolist()

    start = 0
    for i, act in enumerate(actions):
        if act == 4:
            t      = times[start:i+1]
            length = i + 1 - start
            if length >= 5:
                all_samples.append({
                    "item_seq":      items[start:i+1],
                    "cate_seq":      cates[start:i+1],
                    "action_seq":    actions[start:i+1],
                    "hour_seq":      hours[start:i+1],
                    "time_interval": [0]+[t[j]-t[j-1] for j in range(1,len(t))],
                    "label":  1,
                    "length": length
                })
            start = i + 1

    length = len(items) - start
    if length >= 5:
        t = times[start:]
        all_samples.append({
            "item_seq":      items[start:],
            "cate_seq":      cates[start:],
            "action_seq":    actions[start:],
            "hour_seq":      hours[start:],
            "time_interval": [0]+[t[j]-t[j-1] for j in range(1,len(t))],
            "label":  0,
            "length": length
        })

print(f"Total samples: {len(all_samples):,}")

# ── Batch runner ──────────────────────────────────────────────
def run_batch(model, batch):
    return model(
        batch["item_seq"].to(DEVICE),       batch["item_seq_s"].to(DEVICE),
        batch["cate_seq"].to(DEVICE),       batch["cate_seq_s"].to(DEVICE),
        batch["action_seq"].to(DEVICE),     batch["action_seq_s"].to(DEVICE),
        batch["hour_seq"].to(DEVICE),       batch["hour_seq_s"].to(DEVICE),
        batch["time_interval"].to(DEVICE),  batch["time_interval_s"].to(DEVICE),
    )

# ── Evaluation ────────────────────────────────────────────────
def evaluate(model, loader):
    model.eval()
    labels, probs = [], []
    with torch.no_grad():
        for batch in loader:
            p = torch.sigmoid(run_batch(model, batch)).cpu().tolist()
            probs  += p
            labels += batch["label"].tolist()
    preds = [1 if p >= 0.5 else 0 for p in probs]
    return (accuracy_score(labels, preds),
            f1_score(labels, preds, zero_division=0),
            roc_auc_score(labels, probs))

# ── Train one subdataset ──────────────────────────────────────
def train_subdataset(train_s, val_s, test_s, max_len, name):
    print(f"  Train: {len(train_s):,} | Val: {len(val_s):,} | Test: {len(test_s):,}")

    model = Mcformer(
        n_items=N_ITEMS, n_cates=N_CATES,
        embed_dim=32, d_model=128,
        nhead=4, num_layers=2,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, betas=(0.9, 0.999))
    loss_fn   = nn.BCEWithLogitsLoss()

    train_loader = get_dataloader(train_s, max_len=max_len, batch_size=16, shuffle=True)
    val_loader   = get_dataloader(val_s,   max_len=max_len, batch_size=16, shuffle=False)
    test_loader  = get_dataloader(test_s,  max_len=max_len, batch_size=16, shuffle=False)

    best_auc = 0
    for epoch in range(1, 11):
        model.train()
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(run_batch(model, batch), batch["label"].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

        acc, f1, auc = evaluate(model, val_loader)
        print(f"    Epoch {epoch:02d} | Loss {total_loss/len(train_loader):.4f} "
              f"| Val Acc {acc:.4f} | Val F1 {f1:.4f} | Val AUC {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), f"best_{name}.pt")

    model.load_state_dict(torch.load(f"best_{name}.pt"))
    acc, f1, auc = evaluate(model, test_loader)

    del model
    torch.cuda.empty_cache()
    return acc, f1, auc

# ── Main loop ─────────────────────────────────────────────────
results = {}
paper_auc = {
    "5_20": 0.940, "20_40": 0.942, "40_60": 0.937,
    "60_80": 0.928, "80_100": 0.922, "100_120": 0.914,
}

for low, high, name in BINS:
    subset = [s for s in all_samples if low <= s["length"] < high]
    print(f"\n{'='*50}")
    print(f"Subdataset {name} | Samples: {len(subset):,}")

    if len(subset) < 100:
        print("Not enough samples, skipping.")
        continue

    train_s, temp    = train_test_split(subset, test_size=0.2,  random_state=42)
    val_s,   test_s  = train_test_split(temp,   test_size=0.5,  random_state=42)

    acc, f1, auc = train_subdataset(train_s, val_s, test_s, max_len=high, name=name)
    results[name] = (acc, f1, auc)
    print(f"  >> {name} TEST | Acc {acc:.4f} | F1 {f1:.4f} | AUC {auc:.4f}")

# ── Final summary ─────────────────────────────────────────────
print(f"\n{'='*50}")
print("FINAL TEST RESULTS (80/10/10 split)")
print(f"{'Dataset':<12} {'Accuracy':<12} {'F1':<12} {'AUC':<12} {'Paper AUC':<12} {'Diff':<10}")
for name, (acc, f1, auc) in results.items():
    diff = auc - paper_auc.get(name, 0)
    sign = "+" if diff >= 0 else ""
    print(f"{name:<12} {acc:<12.4f} {f1:<12.4f} {auc:<12.4f} "
          f"{paper_auc.get(name,'N/A'):<12} {sign}{diff:.4f}")