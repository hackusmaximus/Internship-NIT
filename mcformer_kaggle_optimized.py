"""
Mcformer Kaggle training script with stability hardening.

This is still the same practical Mcformer-style pipeline:
- chunked Taobao UserBehavior.csv streaming
- reservoir sampling per sequence-length bin
- three encoder-decoder Transformer channels: item, category, action
- cross-fusion with action-item and action-category attention
- Kaggle Tesla T4 compatible mixed precision and optional multi-GPU

The modifications are intentionally stability-focused and commented where they
matter: fp32 attention in risky places, finite checks, robust interval scaling,
warmup + cosine decay, safer initialization, and automatic bad-batch skipping.

Kaggle usage:
    !python mcformer_kaggle_optimized.py
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import time
import glob
import argparse
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

try:
    import psutil
except ImportError:  # Kaggle normally has psutil, but keep the script portable.
    psutil = None


# ----------------------------- Config -----------------------------

SEED = 42
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.environ.get("MCFORMER_CSV", os.path.join(PROJECT_DIR, "UserBehavior.csv"))
OUT_DIR = os.environ.get("MCFORMER_OUT_DIR", os.path.join(PROJECT_DIR, "outputs"))
MODEL_DIR = os.path.join(OUT_DIR, "models")
RESULTS_PATH = os.path.join(OUT_DIR, "mcformer_results.json")

# Data knobs: keep these bounded on Kaggle's 15 GB RAM.
CHUNK_SIZE = 750_000
ROW_LIMIT: Optional[int] = None          # Set for a quick smoke run, e.g. 20_000_000.
MAX_SAMPLES_PER_BIN = 150_000           # Reservoir cap for the current bin only.
MAX_TRAIN_PER_BIN = 100_000             # Train subset cap after 70/20/10 split.
MIN_SAMPLES_TO_TRAIN = 500

BINS = [
    (5, 20, "5_20"),
    (20, 40, "20_40"),
    (40, 60, "40_60"),
    (60, 80, "60_80"),
    (80, 100, "80_100"),
    (100, 120, "100_120"),
]

# Model knobs. If CUDA OOMs on T4, lower D_MODEL to 192 before changing depth.
EMBED_DIM = 64
D_MODEL = 256
N_HEAD = 4
N_LAYERS = 2
DROPOUT = 0.15

# Training knobs. LR is intentionally lower than the previous unstable run.
BATCH = 64
ACCUM_STEPS = 2
EPOCHS = 10
LR = 1e-4
MIN_LR_RATIO = 0.05
WARMUP_RATIO = 0.08
WEIGHT_DECAY = 1e-4
CLIP_NORM = 1.0
PATIENCE = 3
MAX_POS_WEIGHT = 20.0

NUM_WORKERS = 2
PERSISTENT_WORKERS = False
USE_DATA_PARALLEL = True

# AMP is kept, but risky math is forced to fp32 and AMP can disable itself after
# repeated non-finite batches.
ENABLE_AMP = True
AUTO_DISABLE_AMP_ON_NAN = True
NAN_BATCH_LIMIT_BEFORE_AMP_OFF = 3

LOG_EVERY = 100
DEBUG_FIRST_N_BATCHES = 2
EPS = 1e-6


# ----------------------------- Repro/device -----------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CUDA = DEVICE.type == "cuda"
if CUDA:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print(f"CUDA GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name}, {props.total_memory / 1e9:.1f} GB")
else:
    print("CUDA not available; running on CPU.")


# ----------------------------- Diagnostics -----------------------------

PEAK_RSS_GB = 0.0


def ram_snapshot(label: str) -> None:
    """Print current, available, and peak RSS memory for Kaggle debugging."""
    global PEAK_RSS_GB
    if psutil is None:
        print(f"[RAM] {label}: psutil unavailable")
        return
    process = psutil.Process(os.getpid())
    rss_gb = process.memory_info().rss / (1024 ** 3)
    vm = psutil.virtual_memory()
    avail_gb = vm.available / (1024 ** 3)
    PEAK_RSS_GB = max(PEAK_RSS_GB, rss_gb)
    print(f"[RAM] {label}: used={rss_gb:.2f} GB | available={avail_gb:.2f} GB | peak={PEAK_RSS_GB:.2f} GB")


def cleanup_memory(label: str, *objects: object) -> None:
    """Release references, collect Python garbage, and clear CUDA cache."""
    for obj in objects:
        del obj
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    ram_snapshot(label)

def tensor_stats(name: str, x: torch.Tensor) -> str:
    """Small debug helper that never throws on empty/non-float tensors."""
    with torch.no_grad():
        y = x.detach()
        if y.numel() == 0:
            return f"{name}: empty"
        yf = y.float()
        return (
            f"{name}: shape={tuple(y.shape)} dtype={y.dtype} "
            f"finite={torch.isfinite(yf).all().item()} "
            f"min={yf.nan_to_num().min().item():.4g} "
            f"max={yf.nan_to_num().max().item():.4g} "
            f"mean={yf.nan_to_num().mean().item():.4g}"
        )


def is_finite_tensor(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all().item())


def module_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    base = model.module if isinstance(model, nn.DataParallel) else model
    return base.state_dict()


def base_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


# ----------------------------- Model -----------------------------

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.pow(1000.0, torch.arange(0, d_model, 2).float() / d_model)
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position / div_term)
        pe[:, 1::2] = torch.cos(position / div_term[: pe[:, 1::2].shape[1]])

        # Keeping PE in fp32 avoids half-precision sin/cos artifacts. It is cast
        # to the activation dtype only at the addition point.
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pe = self.pe[:, : x.size(1)].to(dtype=x.dtype, device=x.device)
        return self.dropout(x + pe)


class SingleChannelTransformer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
    ):
        super().__init__()
        # norm_first=True gives a pre-norm Transformer, which is materially more
        # stable for deeper/longer sequence training than post-norm.
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            layer_norm_eps=1e-5,
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            layer_norm_eps=1e-5,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model, eps=1e-5)

    @staticmethod
    def causal_mask(size: int, device: torch.device) -> torch.Tensor:
        # Boolean mask matches the boolean padding masks and avoids PyTorch's
        # mixed mask-type warning. True means "do not attend".
        return torch.triu(torch.ones((size, size), dtype=torch.bool, device=device), diagonal=1)

    @staticmethod
    def all_pad_to_none(mask: torch.Tensor) -> torch.Tensor:
        # PyTorch attention returns NaN when every key is masked for a row.
        # This should be rare because sequences are length-filtered, but this
        # guard makes corrupted/edge batches harmless.
        if mask.ndim == 2:
            all_pad = mask.all(dim=1)
            if all_pad.any():
                mask = mask.clone()
                mask[all_pad, 0] = False
        return mask

    def forward(
        self,
        enc_input: torch.Tensor,
        dec_input: torch.Tensor,
        enc_pad_mask: torch.Tensor,
        dec_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        enc_pad_mask = self.all_pad_to_none(enc_pad_mask)
        dec_pad_mask = self.all_pad_to_none(dec_pad_mask)
        tgt_mask = self.causal_mask(dec_input.size(1), dec_input.device)
        memory = self.encoder(enc_input, src_key_padding_mask=enc_pad_mask)
        out = self.decoder(
            dec_input,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=dec_pad_mask,
            memory_key_padding_mask=enc_pad_mask,
        )
        return self.out_norm(out)


class CrossFusionLayer(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.scale = math.sqrt(float(d_model))
        self.dropout = nn.Dropout(dropout)
        self.w = nn.Parameter(torch.zeros(5))
        self.norm = nn.LayerNorm(d_model, eps=1e-5)

    @staticmethod
    def normalize(x: torch.Tensor) -> torch.Tensor:
        # The paper uses min-max normalization. We keep that, but compute it in
        # fp32 and sanitize degenerate ranges so constant samples do not create
        # NaNs or infs under AMP.
        x32 = x.float()
        x_min = x32.amin(dim=(1, 2), keepdim=True)
        x_max = x32.amax(dim=(1, 2), keepdim=True)
        y = (x32 - x_min) / (x_max - x_min).clamp_min(EPS)
        return torch.nan_to_num(y, nan=0.0, posinf=1.0, neginf=0.0).to(dtype=x.dtype)

    def attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # Cross-fusion attention was a high-risk NaN source. Force fp32,
        # subtract max before softmax, clamp extreme scores, then cast back.
        dtype = q.dtype
        q32, k32, v32 = q.float(), k.float(), v.float()
        score = torch.bmm(q32, k32.transpose(1, 2)) / self.scale
        score = torch.nan_to_num(score, nan=0.0, posinf=50.0, neginf=-50.0)
        score = (score - score.amax(dim=-1, keepdim=True)).clamp(min=-50.0, max=50.0)
        alpha = torch.softmax(score, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0, posinf=1.0, neginf=0.0)
        out = torch.bmm(alpha, v32).to(dtype=dtype)
        return self.dropout(out)

    def forward(self, item: torch.Tensor, action: torch.Tensor, cate: torch.Tensor) -> torch.Tensor:
        action_item = self.attn(action, item, action)
        action_cate = self.attn(action, cate, action)
        feats = torch.stack(
            [
                item.mean(dim=1),
                action.mean(dim=1),
                cate.mean(dim=1),
                action_cate.mean(dim=1),
                action_item.mean(dim=1),
            ],
            dim=1,
        )
        weights = torch.softmax(self.w.float(), dim=0).to(dtype=feats.dtype).view(1, 5, 1)
        fused = (self.normalize(feats) * weights).sum(dim=1)
        return self.norm(fused.float()).to(dtype=fused.dtype)


class Mcformer(nn.Module):
    def __init__(
        self,
        n_items: int,
        n_cates: int,
        n_actions: int = 4,
        n_hours: int = 24,
        embed_dim: int = EMBED_DIM,
        d_model: int = D_MODEL,
        nhead: int = N_HEAD,
        num_layers: int = N_LAYERS,
        dropout: float = DROPOUT,
        max_len: int = 128,
    ):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 2, embed_dim, padding_idx=0)
        self.cate_emb = nn.Embedding(n_cates + 2, embed_dim, padding_idx=0)
        self.action_emb = nn.Embedding(n_actions + 2, embed_dim, padding_idx=0)
        self.hour_emb = nn.Embedding(n_hours + 2, embed_dim, padding_idx=0)

        in_dim = embed_dim * 2 + 1
        self.item_proj = nn.Linear(in_dim, d_model)
        self.cate_proj = nn.Linear(in_dim, d_model)
        self.action_proj = nn.Linear(in_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        tf_kwargs = dict(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=d_model * 4,
            dropout=dropout,
        )
        self.item_tf = SingleChannelTransformer(**tf_kwargs)
        self.cate_tf = SingleChannelTransformer(**tf_kwargs)
        self.action_tf = SingleChannelTransformer(**tf_kwargs)
        self.cross_fusion = CrossFusionLayer(d_model, dropout)
        self.classifier = nn.Linear(d_model, 1)
        self.init_weights()

    def init_weights(self) -> None:
        # Xavier is less explosive than Kaiming for Transformer projections with
        # GELU + residual paths. The final classifier is deliberately small so
        # BCEWithLogitsLoss starts near linear territory.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
        nn.init.normal_(self.classifier.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.classifier.bias)

    def channel(self, attr: torch.Tensor, hour: torch.Tensor, interval: torch.Tensor, proj: nn.Linear) -> torch.Tensor:
        x = torch.cat([attr, hour, interval.unsqueeze(-1)], dim=-1)
        # Clamp interval feature in-model too; this protects against any bad
        # dataset row that slipped through preprocessing.
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0).clamp(min=-5.0, max=5.0)
        return self.pos_enc(self.input_norm(proj(x)))

    def forward(
        self,
        item: torch.Tensor,
        item_s: torch.Tensor,
        cate: torch.Tensor,
        cate_s: torch.Tensor,
        action: torch.Tensor,
        action_s: torch.Tensor,
        hour: torch.Tensor,
        hour_s: torch.Tensor,
        interval: torch.Tensor,
        interval_s: torch.Tensor,
    ) -> torch.Tensor:
        item_mask = item.eq(0)
        item_s_mask = item_s.eq(0)
        cate_mask = cate.eq(0)
        cate_s_mask = cate_s.eq(0)
        action_mask = action.eq(0)
        action_s_mask = action_s.eq(0)

        item_enc = self.channel(self.item_emb(item), self.hour_emb(hour), interval, self.item_proj)
        item_dec = self.channel(self.item_emb(item_s), self.hour_emb(hour_s), interval_s, self.item_proj)
        cate_enc = self.channel(self.cate_emb(cate), self.hour_emb(hour), interval, self.cate_proj)
        cate_dec = self.channel(self.cate_emb(cate_s), self.hour_emb(hour_s), interval_s, self.cate_proj)
        action_enc = self.channel(self.action_emb(action), self.hour_emb(hour), interval, self.action_proj)
        action_dec = self.channel(self.action_emb(action_s), self.hour_emb(hour_s), interval_s, self.action_proj)

        out_item = self.item_tf(item_enc, item_dec, item_mask, item_s_mask)
        out_cate = self.cate_tf(cate_enc, cate_dec, cate_mask, cate_s_mask)
        out_action = self.action_tf(action_enc, action_dec, action_mask, action_s_mask)
        fused = self.cross_fusion(out_item, out_action, out_cate)
        logits = self.classifier(fused.float()).squeeze(-1)
        return torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0)

    @property
    def feature_weights(self) -> Dict[str, float]:
        w = torch.softmax(self.cross_fusion.w.detach().float(), dim=0).cpu().tolist()
        return dict(zip(["w_item", "w_action", "w_cate", "w_action_cate", "w_action_item"], w))


# ----------------------------- Data -----------------------------

Sample = Tuple[List[int], List[int], List[int], List[int], List[float], int, int, int]


class Reservoir:
    def __init__(self, cap: int):
        self.cap = cap
        self.data: List[Sample] = []
        self.seen = 0

    def add(self, sample: Sample) -> None:
        self.seen += 1
        if len(self.data) < self.cap:
            self.data.append(sample)
            return
        j = random.randrange(self.seen)
        if j < self.cap:
            self.data[j] = sample


class IdMapper:
    def __init__(self):
        self.item: Dict[int, int] = {}
        self.cate: Dict[int, int] = {}

    @staticmethod
    def encode_array(values: np.ndarray, mapping: Dict[int, int]) -> np.ndarray:
        unique = pd.unique(values)
        for raw in unique:
            raw_i = int(raw)
            if raw_i not in mapping:
                mapping[raw_i] = len(mapping) + 1
        return np.fromiter((mapping[int(v)] for v in values), dtype=np.int32, count=len(values))


def compact_remap_samples(samples: List[Sample]) -> Tuple[int, int, Dict[int, int], Dict[int, int]]:
    """Remap only kept reservoir IDs, not every raw ID in the 100M-row CSV."""
    item_map: Dict[int, int] = {}
    cate_map: Dict[int, int] = {}

    for item_seq, cate_seq, *_ in samples:
        for raw in item_seq:
            if raw not in item_map:
                item_map[raw] = len(item_map) + 1
        for raw in cate_seq:
            if raw not in cate_map:
                cate_map[raw] = len(cate_map) + 1

    for item_seq, cate_seq, *_ in samples:
        for i, raw in enumerate(item_seq):
            item_seq[i] = item_map[raw]
        for i, raw in enumerate(cate_seq):
            cate_seq[i] = cate_map[raw]

    n_items = len(item_map)
    n_cates = len(cate_map)
    gc.collect()
    return n_items, n_cates, item_map, cate_map


def add_segment(
    reservoir: Reservoir,
    low: int,
    high: int,
    items: List[int],
    cates: List[int],
    actions: List[int],
    hours: List[int],
    times: List[int],
    label: int,
    user_id: int,
) -> None:
    length = len(items)
    if not (low <= length < high):
        return
    # Negative or absurd timestamp gaps are clipped later, but clamp the raw
    # generation path here too.
    intervals = [0.0] + [float(max(0, times[i] - times[i - 1])) for i in range(1, len(times))]
    reservoir.add((items, cates, actions, hours, intervals, int(label), length, int(user_id)))


def iter_chunks(csv_path: str) -> Iterable[pd.DataFrame]:
    names = ["user_id", "item_id", "cate_id", "action", "timestamp"]
    dtype = {
        "user_id": "int64",
        "item_id": "int64",
        "cate_id": "int64",
        "action": "category",
        "timestamp": "int64",
    }
    read_rows = 0
    pending_user = None
    pending_parts = []
    user_ordered = True
    for chunk in pd.read_csv(
        csv_path,
        header=None,
        names=names,
        usecols=[0, 1, 2, 3, 4],
        dtype=dtype,
        chunksize=CHUNK_SIZE,
    ):
        if ROW_LIMIT is not None:
            remaining = ROW_LIMIT - read_rows
            if remaining <= 0:
                break
            chunk = chunk.iloc[:remaining]
        read_rows += len(chunk)
        if not chunk.empty:
            if pending_user is not None:
                chunk = pd.concat([pd.concat(pending_parts, ignore_index=True), chunk], ignore_index=True)
                if (chunk["user_id"].diff().dropna() < 0).any():
                    user_ordered = False
            pending_user = chunk.iloc[-1]["user_id"]
            pending_parts = [chunk.loc[chunk["user_id"] == pending_user].copy()]
            completed = chunk.loc[chunk["user_id"] != pending_user]
            if not completed.empty:
                if not user_ordered:
                    raise ValueError(
                        "The training CSV must be sorted by user_id so chunk boundaries can be joined safely."
                    )
                yield completed.copy()
        if ROW_LIMIT is not None and read_rows >= ROW_LIMIT:
            break
    if pending_parts:
        yield pd.concat(pending_parts, ignore_index=True)


def build_samples_for_bin(csv_path: str, low: int, high: int, name: str) -> Tuple[List[Sample], int, int, Dict[int, int], Dict[int, int]]:
    """Build exactly one length-bin reservoir, then release chunk temporaries.

    This is the core RAM fix: the previous pipeline kept all six reservoirs
    resident at once. With MAX_SAMPLES_PER_BIN=150k, six Python-list reservoirs
    can easily consume multiple GB. This function holds only one reservoir at a
    time, then compacts IDs using only the kept samples.
    """
    print(f"\nBuilding reservoir for bin {name} ({low} <= length < {high})")
    ram_snapshot(f"{name} preprocessing start")
    reservoir = Reservoir(MAX_SAMPLES_PER_BIN)
    action_map = {"pv": 1, "cart": 2, "fav": 3, "buy": 4}
    rows_seen = 0
    t0 = time.time()

    for chunk_idx, chunk in enumerate(iter_chunks(csv_path), start=1):
        rows_seen += len(chunk)
        chunk["action_id"] = chunk["action"].map(action_map).astype("int8")
        chunk.dropna(subset=["action_id"], inplace=True)
        chunk["hour"] = pd.to_datetime(chunk["timestamp"], unit="s").dt.hour.astype("int8")
        chunk.sort_values(["user_id", "timestamp"], inplace=True, kind="mergesort")

        cols = ["item_id", "cate_id", "action_id", "hour", "timestamp"]
        for _, user_df in chunk.groupby("user_id", sort=False, observed=True):
            arr = user_df[cols].to_numpy()
            if len(arr) < 5:
                continue
            start = 0
            actions = arr[:, 2]
            for i, act in enumerate(actions):
                if int(act) == 4:
                    seg = arr[start : i + 1]
                    if len(seg) >= 5:
                        add_segment(
                            reservoir,
                            low,
                            high,
                            seg[:, 0].astype(int).tolist(),
                            seg[:, 1].astype(int).tolist(),
                            seg[:, 2].astype(int).tolist(),
                            seg[:, 3].astype(int).tolist(),
                            seg[:, 4].astype(int).tolist(),
                            1,
                            int(user_df.iloc[0]["user_id"]),
                        )
                    start = i + 1
            seg = arr[start:]
            if len(seg) >= 5:
                add_segment(
                    reservoir,
                    low,
                    high,
                    seg[:, 0].astype(int).tolist(),
                    seg[:, 1].astype(int).tolist(),
                    seg[:, 2].astype(int).tolist(),
                    seg[:, 3].astype(int).tolist(),
                    seg[:, 4].astype(int).tolist(),
                    0,
                    int(user_df.iloc[0]["user_id"]),
                )

        if chunk_idx % 5 == 0:
            print(
                f"  chunk {chunk_idx:,} | rows {rows_seen:,} | "
                f"{name}:{len(reservoir.data):,}/{reservoir.seen:,} seen | "
                f"{(time.time() - t0) / 60:.1f} min"
            )
            ram_snapshot(f"{name} chunk {chunk_idx}")
        del chunk
        gc.collect()

    print(f"Finished streaming {rows_seen:,} rows.")
    pos = sum(s[5] for s in reservoir.data)
    print(f"  {name}: {len(reservoir.data):,} kept | {reservoir.seen:,} seen | pos {pos:,} | neg {len(reservoir.data) - pos:,}")
    print(f"Compacting IDs for kept {name} samples only...")
    n_items, n_cates, item_map, cate_map = compact_remap_samples(reservoir.data)
    print(f"Compact vocabulary: items={n_items:,}, categories={n_cates:,}")
    ram_snapshot(f"{name} preprocessing complete")
    samples = reservoir.data
    del reservoir
    gc.collect()
    return samples, n_items, n_cates, item_map, cate_map


class ClickstreamDataset(Dataset):
    PAD = 0
    START = 1
    UNK = 2

    def __init__(self, samples: List[Sample], max_len: int):
        self.samples = samples
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def pad(seq: List[int], max_len: int, value: int = 0) -> List[int]:
        seq = seq[-max_len:]
        return seq + [value] * (max_len - len(seq))

    @staticmethod
    def pad_float(seq: List[float], max_len: int) -> List[float]:
        seq = seq[-max_len:]
        if not seq:
            return [0.0] * max_len

        # Robust interval normalization:
        # 1. remove non-finite values
        # 2. clamp negative gaps
        # 3. log1p compress heavy-tailed time gaps
        # 4. percentile-scale instead of min-max over extreme outliers
        arr = np.asarray(seq, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr = np.maximum(arr, 0.0)
        arr = np.log1p(arr)
        hi = float(np.percentile(arr, 95)) if arr.size > 1 else float(arr.max())
        if hi <= EPS:
            arr = np.zeros_like(arr, dtype=np.float32)
        else:
            arr = np.clip(arr / hi, 0.0, 1.0).astype(np.float32)
        out = arr.tolist()
        return out + [0.0] * (max_len - len(out))

    @staticmethod
    def shift(seq: List[int]) -> List[int]:
        return [ClickstreamDataset.START] + seq[:-1]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item, cate, action, hour, interval, label, _, _ = self.samples[idx]
        L = self.max_len
        item = self.pad(item, L)
        cate = self.pad(cate, L)
        action = self.pad(action, L)
        hour = self.pad(hour, L)
        interval = self.pad_float(interval, L)

        # Mask the last non-padding action to avoid leaking the target action.
        action_masked = list(action)
        for i in range(L - 1, -1, -1):
            if action_masked[i] != self.PAD:
                action_masked[i] = self.UNK
                break

        def long_tensor(x: List[int]) -> torch.Tensor:
            return torch.tensor(x, dtype=torch.long)

        return {
            "item": long_tensor(item),
            "item_s": long_tensor(self.shift(item)),
            "cate": long_tensor(cate),
            "cate_s": long_tensor(self.shift(cate)),
            "action": long_tensor(action_masked),
            "action_s": long_tensor(self.shift(action_masked)),
            "hour": long_tensor(hour),
            "hour_s": long_tensor(self.shift(hour)),
            "interval": torch.tensor(interval, dtype=torch.float32),
            "interval_s": torch.tensor([0.0] + interval[:-1], dtype=torch.float32),
            "label": torch.tensor(float(label), dtype=torch.float32),
        }


def make_loader(samples: List[Sample], max_len: int, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = ClickstreamDataset(samples, max_len=max_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=CUDA,
        persistent_workers=NUM_WORKERS > 0 and PERSISTENT_WORKERS,
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
    )


# ----------------------------- Training -----------------------------

def to_device(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}


def forward_batch(model: nn.Module, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    return model(
        batch["item"],
        batch["item_s"],
        batch["cate"],
        batch["cate_s"],
        batch["action"],
        batch["action_s"],
        batch["hour"],
        batch["hour_s"],
        batch["interval"],
        batch["interval_s"],
    )


def make_warmup_cosine_scheduler(optimizer: torch.optim.Optimizer, total_steps: int) -> LambdaLR:
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def checkpoint_path(name: str, kind: str) -> str:
    os.makedirs(MODEL_DIR, exist_ok=True)
    return os.path.join(MODEL_DIR, f"mcformer_{name}_{kind}.pt")


def vocabulary_path(name: str) -> str:
    os.makedirs(MODEL_DIR, exist_ok=True)
    return os.path.join(MODEL_DIR, f"mcformer_{name}_vocab.json")


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    epoch: int,
    best_auc: float,
    n_items: int,
    n_cates: int,
    item_map: Dict[int, int],
    cate_map: Dict[int, int],
    max_len: int,
) -> None:
    """Save a compact training checkpoint only.

    Deliberately excludes samples, metrics histories, vocab maps, config blobs,
    predictions, and cloned best_state dictionaries to keep storage/RAM low.
    """
    state = {
        "model_state_dict": {k: v.detach().cpu() for k, v in module_state_dict(model).items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "best_auc": float(best_auc),
        "n_items": int(n_items),
        "n_cates": int(n_cates),
        "item_map": item_map,
        "cate_map": cate_map,
        "max_len": int(max_len),
        "config": {"embed_dim": EMBED_DIM, "d_model": D_MODEL, "n_head": N_HEAD, "n_layers": N_LAYERS},
    }
    torch.save(state, path)
    del state
    gc.collect()


def load_checkpoint_if_available(
    name: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
) -> Tuple[int, float]:
    """Resume from the latest checkpoint for this bin if present."""
    latest_path = checkpoint_path(name, "latest")
    if not os.path.exists(latest_path):
        return 1, -1.0
    ckpt = torch.load(latest_path, map_location=DEVICE)
    try:
        base_model(model).load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    except RuntimeError as exc:
        print(f"  Checkpoint {latest_path} is incompatible with current compact vocabulary; starting fresh.")
        print(f"  Load error: {exc}")
        del ckpt
        gc.collect()
        return 1, -1.0
    start_epoch = int(ckpt["epoch"]) + 1
    best_auc = float(ckpt.get("best_auc", -1.0))
    print(f"  Resumed {name} from {latest_path} at epoch {start_epoch} with best_auc={best_auc:.4f}")
    del ckpt
    gc.collect()
    return start_epoch, best_auc


def load_best_model_for_eval(name: str, model: nn.Module) -> bool:
    best_path = checkpoint_path(name, "best")
    if not os.path.exists(best_path):
        return False
    ckpt = torch.load(best_path, map_location=DEVICE)
    try:
        base_model(model).load_state_dict(ckpt["model_state_dict"])
    except RuntimeError as exc:
        print(f"  Best checkpoint {best_path} is incompatible; cannot use it for eval.")
        print(f"  Load error: {exc}")
        del ckpt
        gc.collect()
        return False
    del ckpt
    gc.collect()
    return True


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, amp_enabled: bool) -> Tuple[float, float, float]:
    model.eval()
    labels: List[float] = []
    probs: List[float] = []
    skipped = 0
    for batch in loader:
        batch = to_device(batch)
        with autocast(device_type="cuda", enabled=CUDA and amp_enabled):
            logits = forward_batch(model, batch)
        if not is_finite_tensor(logits):
            skipped += 1
            continue
        probs.extend(torch.sigmoid(logits.float()).detach().cpu().tolist())
        labels.extend(batch["label"].detach().cpu().tolist())

    if not labels:
        print("  WARNING: evaluation had no finite batches.")
        return 0.0, 0.0, 0.5
    if skipped:
        print(f"  WARNING: skipped {skipped} non-finite validation/test batches.")

    preds = [1 if p >= 0.5 else 0 for p in probs]
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, zero_division=0)
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = 0.5
    return float(acc), float(f1), float(auc)


def split_samples(samples: List[Sample]) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    # Keep every session from a user in one split to prevent identity leakage.
    groups = np.asarray([s[7] for s in samples])
    labels = np.asarray([s[5] for s in samples])
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, temp_idx = next(first.split(samples, labels, groups))
    train = [samples[i] for i in train_idx]
    temp = [samples[i] for i in temp_idx]
    temp_groups = groups[temp_idx]
    second = GroupShuffleSplit(n_splits=1, test_size=(1.0 / 3.0), random_state=SEED)
    val_idx, test_idx = next(second.split(temp, [s[5] for s in temp], temp_groups))
    val = [temp[i] for i in val_idx]
    test = [temp[i] for i in test_idx]

    if len(train) > MAX_TRAIN_PER_BIN:
        selected = np.random.RandomState(SEED).choice(len(train), size=MAX_TRAIN_PER_BIN, replace=False)
        train = [train[i] for i in selected]
    return train, val, test


def train_one_bin(
    name: str,
    samples: List[Sample],
    max_len: int,
    n_items: int,
    n_cates: int,
    item_map: Dict[int, int],
    cate_map: Dict[int, int],
) -> Optional[Tuple[float, float, float]]:
    if len(samples) < MIN_SAMPLES_TO_TRAIN:
        print(f"Skipping {name}: only {len(samples):,} samples.")
        return None

    train_s, val_s, test_s = split_samples(samples)
    with open(vocabulary_path(name), "w", encoding="utf-8") as vocab_file:
        json.dump({"item_map": item_map, "cate_map": cate_map}, vocab_file)
    samples.clear()
    gc.collect()
    ram_snapshot(f"{name} after split; original reservoir list cleared")
    pos = sum(s[5] for s in train_s)
    neg = len(train_s) - pos
    raw_pos_weight = neg / max(pos, 1)
    pos_weight = min(max(raw_pos_weight, 1.0), MAX_POS_WEIGHT)
    print(
        f"\n{name}: train={len(train_s):,}, val={len(val_s):,}, test={len(test_s):,}, "
        f"pos={pos:,}, neg={neg:,}, pos_weight={pos_weight:.3f} raw={raw_pos_weight:.3f}"
    )

    train_loader = make_loader(train_s, max_len, BATCH, True)
    val_loader = make_loader(val_s, max_len, BATCH * 2, False)
    test_loader = make_loader(test_s, max_len, BATCH * 2, False)
    ram_snapshot(f"{name} loaders created")

    model: nn.Module = Mcformer(n_items=n_items, n_cates=n_cates, max_len=max_len).to(DEVICE)
    if CUDA and USE_DATA_PARALLEL and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.999), weight_decay=WEIGHT_DECAY)
    total_optimizer_steps = max(1, math.ceil(len(train_loader) / ACCUM_STEPS) * EPOCHS)
    scheduler = make_warmup_cosine_scheduler(optimizer, total_optimizer_steps)

    # BCEWithLogitsLoss is numerically stable, but compute it in fp32 so AMP
    # does not magnify large pos_weight/logit combinations.
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=DEVICE))
    amp_enabled = ENABLE_AMP and CUDA
    scaler = GradScaler("cuda", enabled=amp_enabled)

    start_epoch, best_auc = load_checkpoint_if_available(name, model, optimizer, scheduler)
    stale = 0
    optimizer_steps = 0
    global_nan_batches = 0

    if start_epoch > EPOCHS:
        print(f"  {name}: latest checkpoint already reached epoch {EPOCHS}; evaluating best checkpoint.")

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        finite_batches = 0
        skipped_batches = 0
        grad_norms: List[float] = []
        t0 = time.time()

        for step, batch in enumerate(train_loader, start=1):
            batch = to_device(batch)
            if step <= DEBUG_FIRST_N_BATCHES:
                print(
                    f"    debug batch {step}: "
                    f"{tensor_stats('interval', batch['interval'])}; "
                    f"labels_pos={batch['label'].sum().item():.0f}/{batch['label'].numel()}"
                )

            with autocast(device_type="cuda", enabled=amp_enabled):
                logits = forward_batch(model, batch)

            # Required finite check after every forward pass.
            if not is_finite_tensor(logits):
                skipped_batches += 1
                global_nan_batches += 1
                print(f"    WARNING {name} epoch {epoch} step {step}: non-finite logits; skipping batch.")
                print("      " + tensor_stats("logits", logits))
                optimizer.zero_grad(set_to_none=True)
                if AUTO_DISABLE_AMP_ON_NAN and amp_enabled and global_nan_batches >= NAN_BATCH_LIMIT_BEFORE_AMP_OFF:
                    amp_enabled = False
                    scaler = GradScaler("cuda", enabled=False)
                    print("    AMP disabled automatically after repeated non-finite batches.")
                continue

            # Loss calculation in explicit fp32.
            loss = criterion(logits.float(), batch["label"].float())

            # Required finite check after loss calculation.
            if not is_finite_tensor(loss):
                skipped_batches += 1
                global_nan_batches += 1
                print(f"    WARNING {name} epoch {epoch} step {step}: non-finite loss; skipping batch.")
                print("      " + tensor_stats("logits", logits))
                print("      " + tensor_stats("label", batch["label"]))
                optimizer.zero_grad(set_to_none=True)
                if AUTO_DISABLE_AMP_ON_NAN and amp_enabled and global_nan_batches >= NAN_BATCH_LIMIT_BEFORE_AMP_OFF:
                    amp_enabled = False
                    scaler = GradScaler("cuda", enabled=False)
                    print("    AMP disabled automatically after repeated non-finite batches.")
                continue

            scaled_loss = loss / ACCUM_STEPS
            scaler.scale(scaled_loss).backward()
            running += float(loss.detach().cpu())
            finite_batches += 1

            should_step = finite_batches % ACCUM_STEPS == 0 or step == len(train_loader)
            if should_step:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=CLIP_NORM,
                    error_if_nonfinite=False,
                )
                grad_norm_value = float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm)

                # Required gradient norm logging and non-finite optimizer gate.
                if not math.isfinite(grad_norm_value):
                    skipped_batches += 1
                    global_nan_batches += 1
                    print(f"    WARNING {name} epoch {epoch} step {step}: non-finite grad norm; optimizer step skipped.")
                    optimizer.zero_grad(set_to_none=True)
                    if AUTO_DISABLE_AMP_ON_NAN and amp_enabled and global_nan_batches >= NAN_BATCH_LIMIT_BEFORE_AMP_OFF:
                        amp_enabled = False
                        scaler = GradScaler("cuda", enabled=False)
                        print("    AMP disabled automatically after repeated non-finite batches.")
                    continue

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                optimizer_steps += 1
                grad_norms.append(grad_norm_value)

            if step % LOG_EVERY == 0:
                lr = optimizer.param_groups[0]["lr"]
                avg_loss = running / max(finite_batches, 1)
                avg_grad = float(np.mean(grad_norms[-LOG_EVERY:])) if grad_norms else 0.0
                print(
                    f"    step {step:>5}/{len(train_loader)} | loss {avg_loss:.4f} | "
                    f"grad_norm {avg_grad:.3f} | lr {lr:.2e} | "
                    f"skipped {skipped_batches} | amp={amp_enabled}"
                )

        val_acc, val_f1, val_auc = evaluate(model, val_loader, amp_enabled)
        avg_loss = running / max(finite_batches, 1)
        grad_mean = float(np.mean(grad_norms)) if grad_norms else 0.0
        grad_max = float(np.max(grad_norms)) if grad_norms else 0.0
        print(
            f"  epoch {epoch:02d}/{EPOCHS} | loss {avg_loss:.4f} | "
            f"val acc {val_acc:.4f} f1 {val_f1:.4f} auc {val_auc:.4f} | "
            f"grad mean/max {grad_mean:.3f}/{grad_max:.3f} | "
            f"skipped {skipped_batches} | amp={amp_enabled} | {time.time() - t0:.0f}s"
        )
        ram_snapshot(f"{name} after epoch {epoch}")

        if val_auc > best_auc and math.isfinite(val_auc):
            best_auc = val_auc
            stale = 0
            save_checkpoint(checkpoint_path(name, "best"), model, optimizer, scheduler, epoch, best_auc,
                            n_items, n_cates, item_map, cate_map, max_len)
            print(f"    best validation AUC -> {best_auc:.4f}")
        else:
            stale += 1
            print(f"    no improvement ({stale}/{PATIENCE})")
            if stale >= PATIENCE:
                print("    early stopping")
                save_checkpoint(checkpoint_path(name, "latest"), model, optimizer, scheduler, epoch, best_auc,
                                n_items, n_cates, item_map, cate_map, max_len)
                break

        # Always write a compact latest checkpoint after best_auc has been
        # updated, so resume state and early-stopping state stay consistent.
        save_checkpoint(checkpoint_path(name, "latest"), model, optimizer, scheduler, epoch, best_auc,
                        n_items, n_cates, item_map, cate_map, max_len)

    if not load_best_model_for_eval(name, model):
        print(f"No usable checkpoint for {name}.")
        del model, optimizer, scheduler, criterion, scaler, train_loader, val_loader, test_loader, train_s, val_s, test_s
        cleanup_memory(f"{name} cleanup after missing checkpoint")
        return None

    test_acc, test_f1, test_auc = evaluate(model, test_loader, amp_enabled)
    print(f"  test acc {test_acc:.4f} f1 {test_f1:.4f} auc {test_auc:.4f}")
    print(f"  fusion weights: {base_model(model).feature_weights}")

    del model, optimizer, scheduler, criterion, scaler
    del train_loader, val_loader, test_loader
    del train_s, val_s, test_s
    cleanup_memory(f"{name} completed bin cleanup")
    return test_acc, test_f1, test_auc


def load_results() -> Dict[str, Tuple[float, float, float]]:
    if not os.path.exists(RESULTS_PATH):
        return {}
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: tuple(v) for k, v in raw.items()}


def save_results(results: Dict[str, Tuple[float, float, float]]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({k: list(v) for k, v in results.items()}, f, indent=2)


def reset_bin_seed(bin_index: int) -> None:
    # Makes each one-bin reservoir deterministic even if the notebook resumes
    # from the middle of the bin list.
    seed = SEED + bin_index * 1009
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Mcformer on Taobao clickstream data.")
    parser.add_argument("--data", default=CSV_PATH, help="Five-column UserBehavior.csv file")
    parser.add_argument("--output", default=OUT_DIR, help="Directory for checkpoints and metrics")
    parser.add_argument("--row-limit", type=int, default=ROW_LIMIT, help="Optional row limit for a smoke run")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--bins", nargs="*", default=None, help="Optional bin names, e.g. 5_20")
    return parser.parse_args()


def main() -> None:
    global CSV_PATH, OUT_DIR, MODEL_DIR, RESULTS_PATH, ROW_LIMIT, EPOCHS
    args = parse_args()
    CSV_PATH = os.path.abspath(args.data)
    OUT_DIR = os.path.abspath(args.output)
    MODEL_DIR = os.path.join(OUT_DIR, "models")
    RESULTS_PATH = os.path.join(OUT_DIR, "mcformer_results.json")
    ROW_LIMIT = args.row_limit
    EPOCHS = args.epochs
    if not os.path.isfile(CSV_PATH):
        raise FileNotFoundError(f"Clickstream CSV not found: {CSV_PATH}")
    os.makedirs(MODEL_DIR, exist_ok=True)
    results: Dict[str, Tuple[float, float, float]] = load_results()
    start = time.time()
    ram_snapshot("startup")

    selected_bins = [entry for entry in BINS if not args.bins or entry[2] in args.bins]
    if args.bins:
        unknown_bins = sorted(set(args.bins) - {entry[2] for entry in BINS})
        if unknown_bins:
            raise ValueError(f"Unknown bin names: {unknown_bins}")
    for bin_index, (low, high, name) in enumerate(selected_bins):
        print(f"\n{'=' * 72}\nProcessing bin {name}\n{'=' * 72}")
        if name in results and os.path.exists(checkpoint_path(name, "best")):
            acc, f1, auc = results[name]
            print(f"Skipping completed bin {name}: acc={acc:.4f}, f1={f1:.4f}, auc={auc:.4f}")
            ram_snapshot(f"{name} skipped completed")
            continue
        reset_bin_seed(bin_index)

        samples: Optional[List[Sample]] = None
        try:
            samples, n_items, n_cates, item_map, cate_map = build_samples_for_bin(CSV_PATH, low, high, name)
            ram_snapshot(f"{name} after preprocessing")
            result = train_one_bin(
                name=name,
                samples=samples,
                max_len=high,
                n_items=n_items,
                n_cates=n_cates,
                item_map=item_map,
                cate_map=cate_map,
            )
            if result is not None:
                results[name] = result
                save_results(results)
        finally:
            # Explicitly drop the current bin reservoir and vocabulary sizes
            # before the next CSV scan starts.
            if samples is not None:
                del samples
            gc.collect()
            if CUDA:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            ram_snapshot(f"{name} completed and released")

    print("\nFINAL RESULTS")
    print(f"{'bin':<10}{'accuracy':>12}{'f1':>12}{'auc':>12}")
    for name, (acc, f1, auc) in results.items():
        print(f"{name:<10}{acc:>12.4f}{f1:>12.4f}{auc:>12.4f}")
    print(f"Total time: {(time.time() - start) / 3600:.2f} hours")


if __name__ == "__main__":
    main()
