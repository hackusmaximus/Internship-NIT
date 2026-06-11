"""
Dataset and DataLoader utilities for the Taobao clickstream dataset.
Matches the preprocessing described in Section 4 of the paper.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional


class ClickstreamDataset(Dataset):
    """
    Dataset for multi-attribute clickstream sequences.

    Each sample corresponds to one subsequence ending in a purchase/non-purchase
    event (label 1 / 0), as described in Section 4.

    Expected data format — list of dicts, each with:
        item_seq      : List[int]   — item IDs (1-indexed)
        cate_seq      : List[int]   — category IDs
        action_seq    : List[int]   — action types (1–4)
        hour_seq      : List[int]   — hour of day (0–23)
        time_interval : List[float] — time deltas (Δt_1=0, Δt_k = t_k - t_{k-1})
        label         : int         — 1 if purchase, 0 otherwise
    """

    # Special token IDs
    PAD_IDX   = 0
    START_IDX = 1   # [S] start-of-sequence mark fed to decoder
    UNK_IDX   = 2   # [U] unknown / masked token

    def __init__(
        self,
        samples: List[dict],
        max_len: int = 120,
        mask_last_action: bool = True,
    ):
        """
        Parameters
        ----------
        samples          : list of sample dicts (see class docstring).
        max_len          : maximum sequence length; longer seqs are truncated
                           from the left (keep most recent clicks).
        mask_last_action : if True, replace the last action token with UNK_IDX
                           in the encoder input to prevent target leakage.
        """
        self.samples          = samples
        self.max_len          = max_len
        self.mask_last_action = mask_last_action

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.samples)

    # ------------------------------------------------------------------
    @staticmethod
    def _pad_or_truncate(seq: List, max_len: int, pad_val: int = 0) -> List:
        """Left-truncate if too long, right-pad with pad_val if too short."""
        seq = seq[-max_len:]                          # keep most recent
        seq = seq + [pad_val] * (max_len - len(seq)) # right-pad
        return seq

    @staticmethod
    def _normalize_interval(intervals: List[float]) -> List[float]:
        """Min-max normalise time intervals to [0, 1]."""
        arr = np.array(intervals, dtype=np.float32)
        denom = arr.max() - arr.min()
        if denom < 1e-8:
            return arr.tolist()
        return ((arr - arr.min()) / denom).tolist()

    @staticmethod
    def _shift_right(seq: List[int], start_idx: int = 1) -> List[int]:
        """
        Right-shift sequence by one position and prepend START_IDX.
        Used to construct decoder input  (Eq. 3 / Section 3.3.1).
        seq_s = [START, seq[0], seq[1], ..., seq[n-2]]
        """
        return [start_idx] + seq[:-1]

    # ------------------------------------------------------------------
    def __getitem__(self, idx: int) -> dict:
        s   = self.samples[idx]
        L   = self.max_len

        # ── Encoder sequences (original, possibly truncated/padded) ──
        item_seq   = self._pad_or_truncate(s["item_seq"],   L, self.PAD_IDX)
        cate_seq   = self._pad_or_truncate(s["cate_seq"],   L, self.PAD_IDX)
        action_seq = self._pad_or_truncate(s["action_seq"], L, self.PAD_IDX)
        hour_seq   = self._pad_or_truncate(s["hour_seq"],   L, self.PAD_IDX)

        # Normalise and pad time interval
        ti_norm = self._normalize_interval(s["time_interval"])
        ti_seq  = self._pad_or_truncate(ti_norm, L, 0.0)

        # Mask last action token to prevent target leakage (Section 3.3.1)
        if self.mask_last_action:
            # Find true last non-pad position
            for i in range(L - 1, -1, -1):
                if action_seq[i] != self.PAD_IDX:
                    action_seq[i] = self.UNK_IDX
                    break

        # ── Decoder (shifted) sequences ──
        item_seq_s   = self._shift_right(item_seq,   self.START_IDX)
        cate_seq_s   = self._shift_right(cate_seq,   self.START_IDX)
        action_seq_s = self._shift_right(action_seq, self.START_IDX)
        hour_seq_s   = self._shift_right(hour_seq,   self.START_IDX)
        ti_seq_s     = [0.0] + ti_seq[:-1]   # shift interval the same way

        return {
            "item_seq":       torch.tensor(item_seq,   dtype=torch.long),
            "item_seq_s":     torch.tensor(item_seq_s, dtype=torch.long),
            "cate_seq":       torch.tensor(cate_seq,   dtype=torch.long),
            "cate_seq_s":     torch.tensor(cate_seq_s, dtype=torch.long),
            "action_seq":     torch.tensor(action_seq,   dtype=torch.long),
            "action_seq_s":   torch.tensor(action_seq_s, dtype=torch.long),
            "hour_seq":       torch.tensor(hour_seq,   dtype=torch.long),
            "hour_seq_s":     torch.tensor(hour_seq_s, dtype=torch.long),
            "time_interval":  torch.tensor(ti_seq,   dtype=torch.float),
            "time_interval_s":torch.tensor(ti_seq_s, dtype=torch.float),
            "label":          torch.tensor(s["label"], dtype=torch.float),
        }


# ─────────────────────────────────────────────────────────────
# Collate function (default PyTorch collate works; provided for clarity)
# ─────────────────────────────────────────────────────────────
def collate_fn(batch: List[dict]) -> dict:
    keys = batch[0].keys()
    return {k: torch.stack([b[k] for b in batch]) for k in keys}


def get_dataloader(
    samples:  List[dict],
    max_len:  int  = 120,
    batch_size: int = 128,
    shuffle:  bool = True,
    num_workers: int = 0,
) -> DataLoader:
    ds = ClickstreamDataset(samples, max_len=max_len)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )
import pandas as pd

def load_taobao_csv(filepath, min_len=5):
    action_map = {"pv": 1, "cart": 2, "fav": 3, "buy": 4}

    df = pd.read_csv(filepath, header=None,
                     names=["user_id","item_id","cate_id","action","timestamp"])
    df["action_id"] = df["action"].map(action_map)
    df["hour"]      = pd.to_datetime(df["timestamp"], unit="s").dt.hour
    df = df.sort_values(["user_id","timestamp"])

    samples = []
    for _, group in df.groupby("user_id"):
        items   = group["item_id"].tolist()
        cates   = group["cate_id"].tolist()
        actions = group["action_id"].tolist()
        hours   = group["hour"].tolist()
        times   = group["timestamp"].tolist()

        start = 0
        for i, act in enumerate(actions):
            if act == 4:
                sub = slice(start, i+1)
                t   = times[start:i+1]
                if (i+1-start) >= min_len:
                    samples.append({
                        "item_seq":      items[sub],
                        "cate_seq":      cates[sub],
                        "action_seq":    actions[sub],
                        "hour_seq":      hours[sub],
                        "time_interval": [0]+[t[j]-t[j-1] for j in range(1,len(t))],
                        "label": 1
                    })
                start = i + 1

        if len(items[start:]) >= min_len:
            t = times[start:]
            samples.append({
                "item_seq":      items[start:],
                "cate_seq":      cates[start:],
                "action_seq":    actions[start:],
                "hour_seq":      hours[start:],
                "time_interval": [0]+[t[j]-t[j-1] for j in range(1,len(t))],
                "label": 0
            })
    return samples