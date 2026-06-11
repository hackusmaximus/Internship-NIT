import torch
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from dataset import get_dataloader
from model import Mcformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CSV = r"C:\Users\Nidhish Nair\Desktop\NIT\mcformer\UserBehavior.csv"

# Load and preprocess (same as run.py)
print("Reading CSV...")
df = pd.read_csv(CSV, header=None,
                 names=["user_id","item_id","cate_id","action","timestamp"])

print("Preprocessing...")
action_map = {"pv": 1, "cart": 2, "fav": 3, "buy": 4}
df["action_id"] = df["action"].map(action_map).astype(np.int8)
df["hour"] = pd.to_datetime(df["timestamp"], unit="s").dt.hour.astype(np.int8)

item_vals = df["item_id"].unique()
cate_vals = df["cate_id"].unique()
item_encoder = pd.Series(np.arange(1, len(item_vals)+1), index=item_vals)
cate_encoder = pd.Series(np.arange(1, len(cate_vals)+1), index=cate_vals)
df["item_id"] = item_encoder[df["item_id"].values].values
df["cate_id"] = cate_encoder[df["cate_id"].values].values
N_ITEMS = len(item_vals) + 2
N_CATES = len(cate_vals) + 2

df = df.sort_values(["user_id","timestamp"]).reset_index(drop=True)

# Build sequences
print("Building sequences...")
items_arr   = df["item_id"].values
cates_arr   = df["cate_id"].values
actions_arr = df["action_id"].values
hours_arr   = df["hour"].values
times_arr   = df["timestamp"].values
users_arr   = df["user_id"].values

user_change = np.where(np.diff(users_arr) != 0)[0] + 1
user_starts = np.concatenate([[0], user_change])
user_ends   = np.concatenate([user_change, [len(users_arr)]])

all_samples = []
for us, ue in zip(user_starts, user_ends):
    items   = items_arr[us:ue].tolist()
    cates   = cates_arr[us:ue].tolist()
    actions = actions_arr[us:ue].tolist()
    hours   = hours_arr[us:ue].tolist()
    times   = times_arr[us:ue].tolist()

    start = 0
    for i, act in enumerate(actions):
        if act == 4:
            t = times[start:i+1]
            length = i + 1 - start
            if length >= 5:
                all_samples.append({
                    "item_seq":      items[start:i+1],
                    "cate_seq":      cates[start:i+1],
                    "action_seq":    actions[start:i+1],
                    "hour_seq":      hours[start:i+1],
                    "time_interval": [0]+[t[j]-t[j-1] for j in range(1,len(t))],
                    "label": 1, "length": length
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
            "label": 0, "length": length
        })

print(f"Total samples: {len(all_samples):,}")

# Get 5_20 test set with same random seed
from sklearn.model_selection import train_test_split
subset = [s for s in all_samples if 5 <= s["length"] < 20]
print(f"5_20 samples: {len(subset):,}")
_, temp   = train_test_split(subset, test_size=0.2, random_state=42)
_, test_s = train_test_split(temp,   test_size=0.5, random_state=42)
print(f"Test samples: {len(test_s):,}")

test_loader = get_dataloader(test_s, max_len=20, batch_size=16, shuffle=False)

# Load saved model
model = Mcformer(
    n_items=N_ITEMS, n_cates=N_CATES,
    embed_dim=32, d_model=128,
    nhead=4, num_layers=2,
).to(DEVICE)

model.load_state_dict(torch.load("best_5_20.pt", map_location=DEVICE))
model.eval()

# Evaluate
labels, probs = [], []
with torch.no_grad():
    for batch in test_loader:
        logits = model(
            batch["item_seq"].to(DEVICE),      batch["item_seq_s"].to(DEVICE),
            batch["cate_seq"].to(DEVICE),      batch["cate_seq_s"].to(DEVICE),
            batch["action_seq"].to(DEVICE),    batch["action_seq_s"].to(DEVICE),
            batch["hour_seq"].to(DEVICE),      batch["hour_seq_s"].to(DEVICE),
            batch["time_interval"].to(DEVICE), batch["time_interval_s"].to(DEVICE),
        )
        p = torch.sigmoid(logits).cpu().tolist()
        probs  += p
        labels += batch["label"].tolist()

preds = [1 if p >= 0.5 else 0 for p in probs]
acc = accuracy_score(labels, preds)
f1  = f1_score(labels, preds, zero_division=0)
auc = roc_auc_score(labels, probs)

print(f"\n{'='*50}")
print(f"5_20 TEST RESULTS (from saved model)")
print(f"Accuracy : {acc:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"AUC      : {auc:.4f}")
print(f"Paper AUC: 0.9400")
print(f"Diff     : {auc - 0.940:+.4f}")