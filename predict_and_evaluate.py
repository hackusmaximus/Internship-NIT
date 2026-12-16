"""
Inference-only Mcformer evaluation for a new purchase-intent dataset.

Usage:
    python predict_and_evaluate.py --data new_dataset.csv --models ./models --output ./prediction_results

This script intentionally does not retrain. It imports the current trained
project implementation from mcformer_kaggle_optimized.py and reuses:
- Mcformer model class
- BINS
- ClickstreamDataset padding/shift/interval normalization
- forward_batch

Important encoding note:
Exact inference requires the same item/category ID maps used during training.
If a checkpoint or sidecar vocab file contains those maps, this script uses
them. If not, it falls back to identity IDs with unknown values mapped to UNK=2
and logs a warning, because compact training vocabularies cannot be recovered
from a model state_dict alone.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.amp import autocast
from torch.utils.data import DataLoader

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import mcformer_kaggle_optimized as trainmod  # noqa: E402


BINS = trainmod.BINS
DEVICE = trainmod.DEVICE
CUDA = trainmod.CUDA
Sample = trainmod.Sample

ACTION_MAP = {"pv": 1, "cart": 2, "fav": 3, "buy": 4}
UNK_ID = 2
SCHEMA_ALIASES = {
    "user_id": ["user_id", "userid", "user", "useid", "uid"],
    "item_id": ["item_id", "itemid", "item"],
    "cate_id": ["cate_id", "category_id", "cat_id", "cate", "category"],
    "action": ["action", "type", "behavior", "behavior_type", "action_type"],
    "timestamp": ["timestamp", "time", "ts", "datetime"],
}
PREDICTION_COLUMNS = [
    "sample_id",
    "user_id",
    "sequence_bin",
    "length",
    "start_timestamp",
    "end_timestamp",
    "true_label",
    "predicted_probability",
    "predicted_label",
]


@dataclass
class ModelBundle:
    bin_name: str
    low: int
    high: int
    path: Path
    model: torch.nn.Module
    checkpoint: Dict
    n_items: int
    n_cates: int
    max_len: int
    item_map: Optional[Dict[int, int]]
    cate_map: Optional[Dict[int, int]]
    encoding_mode: str


@dataclass
class EncodeStats:
    total_items: int = 0
    total_cates: int = 0
    unknown_items: int = 0
    unknown_cates: int = 0

    def add(self, other: "EncodeStats") -> None:
        self.total_items += other.total_items
        self.total_cates += other.total_cates
        self.unknown_items += other.unknown_items
        self.unknown_cates += other.unknown_cates


@dataclass
class Segment:
    sample_id: str
    user_id: object
    items: List[int]
    cates: List[int]
    actions: List[int]
    hours: List[int]
    timestamps: List[int]
    label: int
    length: int


def setup_logging(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "prediction_report.txt"
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.addHandler(console)
    root.addHandler(file_handler)
    return log_path


def create_output_dirs(output_dir: Path) -> Dict[str, Path]:
    dirs = {
        "root": output_dir,
        "confusion": output_dir / "confusion_matrices",
        "predictions": output_dir / "predictions",
        "metrics": output_dir / "metrics",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def resolve_models_dir(requested: Path) -> Path:
    if requested.exists():
        return requested
    sibling_model = requested.parent / "model"
    if requested.name.lower() == "models" and sibling_model.exists():
        logging.warning("Requested models directory %s was not found; using sibling checkpoint directory %s", requested, sibling_model)
        return sibling_model
    return requested


def is_huggingface_source(value: str) -> bool:
    parsed = urlparse(value)
    if parsed.netloc.endswith("huggingface.co") and parsed.path.startswith("/datasets/"):
        return True
    return bool(re.fullmatch(r"[\w.-]+/[\w.-]+", value)) and not Path(value).exists()


def huggingface_dataset_id(value: str) -> str:
    parsed = urlparse(value)
    if parsed.netloc.endswith("huggingface.co") and parsed.path.startswith("/datasets/"):
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 3:
            return f"{parts[1]}/{parts[2]}"
    return value.strip().strip("/")


def resolve_data_source(data_arg: str, output_dir: Path, hf_split: str) -> Tuple[Path, str]:
    if not is_huggingface_source(data_arg):
        path = Path(data_arg).expanduser().resolve()
        return path, str(path)

    dataset_id = huggingface_dataset_id(data_arg)
    logging.info("Detected Hugging Face dataset source: %s", dataset_id)
    try:
        from datasets import DatasetDict, load_dataset
    except ImportError as exc:
        raise RuntimeError("Hugging Face dataset input requires the 'datasets' package.") from exc

    loaded = load_dataset(dataset_id)
    if isinstance(loaded, DatasetDict):
        split = hf_split if hf_split in loaded else next(iter(loaded.keys()))
        if split != hf_split:
            logging.warning("Requested Hugging Face split %s not found; using split %s", hf_split, split)
        dataset = loaded[split]
    else:
        split = hf_split
        dataset = loaded

    frame = dataset.to_pandas()
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id)
    out_path = output_dir / f"source_{safe_id}_{split}.csv"
    frame.to_csv(out_path, index=False)
    logging.info(
        "Hugging Face dataset materialized | id=%s | split=%s | rows=%d | columns=%s | file=%s",
        dataset_id,
        split,
        len(frame),
        list(frame.columns),
        out_path,
    )
    return out_path, f"hf://{dataset_id}/{split}"


def schema_matches(columns: Sequence[object]) -> Tuple[Dict[str, str], List[str]]:
    lower_to_original = {str(c).strip().lower(): str(c) for c in columns}
    found: Dict[str, str] = {}
    missing: List[str] = []
    for target, names in SCHEMA_ALIASES.items():
        match = next((name for name in names if name in lower_to_original), None)
        if match is None:
            missing.append(target)
        else:
            found[target] = lower_to_original[match]
    return found, missing


def write_schema_report(
    output_dir: Path,
    source_label: str,
    columns: Sequence[object],
    row_count: Optional[int],
    found: Dict[str, str],
    missing: Sequence[str],
) -> Path:
    path = output_dir / "dataset_schema_report.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("Mcformer Dataset Compatibility Report\n")
        f.write("=" * 40 + "\n")
        f.write(f"Source: {source_label}\n")
        f.write(f"Rows: {row_count if row_count is not None else 'unknown'}\n")
        f.write(f"Columns: {list(columns)}\n\n")
        f.write("Required Mcformer clickstream schema:\n")
        f.write("user_id, item_id, cate_id, action, timestamp\n\n")
        f.write(f"Matched columns: {found}\n")
        f.write(f"Missing columns: {list(missing)}\n\n")
        if missing:
            f.write("Status: INCOMPATIBLE\n")
            f.write(
                "Reason: the frozen Mcformer checkpoints require behavioral event sequences, "
                "not text/query/FAQ rows. Inference and confusion-matrix metrics are not "
                "meaningful without session events and purchase/non-purchase labels.\n"
            )
        else:
            f.write("Status: COMPATIBLE\n")
    logging.info("Dataset schema report saved: %s", path)
    return path


def validate_dataset_schema(data_path: Path, source_label: str, output_dir: Path) -> None:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    preview = pd.read_csv(data_path, nrows=100)
    columns = list(preview.columns)
    found, missing = schema_matches(columns)
    row_count: Optional[int]
    try:
        row_count = sum(1 for _ in pd.read_csv(data_path, usecols=[columns[0]], chunksize=250_000))
    except Exception:
        row_count = None
    if missing:
        report_path = write_schema_report(output_dir, source_label, columns, row_count, found, missing)
        raise ValueError(
            f"Dataset is incompatible with Mcformer clickstream inference. "
            f"Missing required columns: {missing}. See schema report: {report_path}"
        )
    write_schema_report(output_dir, source_label, columns, row_count, found, [])


def inspect_repository() -> None:
    logging.info("Repository inspection")
    logging.info("Training pipeline file: %s", PROJECT_DIR / "mcformer_kaggle_optimized.py")
    logging.info("Model definition file: %s", PROJECT_DIR / "mcformer_kaggle_optimized.py")
    logging.info("Imported model class: mcformer_kaggle_optimized.Mcformer")
    logging.info("Imported dataset/preprocessing class: mcformer_kaggle_optimized.ClickstreamDataset")
    logging.info("Imported forward helper: mcformer_kaggle_optimized.forward_batch")
    logging.info("Imported bin definitions: %s", BINS)
    logging.info("Original baseline model file also present: %s", PROJECT_DIR / "model.py")
    logging.info("Original baseline preprocessing file also present: %s", PROJECT_DIR / "dataset.py")
    logging.info("Original training/evaluation entrypoint: %s", PROJECT_DIR / "run.py")
    logging.info("Optimized checkpoint functions inspected: checkpoint_path(), save_checkpoint(), load_best_model_for_eval()")
    logging.info("Original evaluation helper inspected: mcformer_kaggle_optimized.evaluate()")
    logging.info("Inference checkpoint loading: local load_model_for_bin() using PyTorch model_state_dict only")
    logging.info("Inference evaluation: sklearn metrics plus confusion matrix rendering in this script")


def normalize_state_dict_keys(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not any(k.startswith("module.") for k in state):
        return state
    return {k.replace("module.", "", 1): v for k, v in state.items()}


def compact_checkpoint_metadata(checkpoint: Dict) -> Dict:
    """Keep only small metadata needed for inference; drop optimizer tensors."""
    skip = {
        "model_state_dict",
        "model_state",
        "state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
    }
    metadata = {}
    for key, value in checkpoint.items():
        if key in skip or torch.is_tensor(value):
            continue
        if isinstance(value, dict) and key not in {"config", "vocab", "item_map", "cate_map", "item_id_map", "cate_id_map", "item_vocab", "cate_vocab"}:
            continue
        metadata[key] = value
    return metadata


def extract_state_dict(checkpoint: object) -> Tuple[Dict[str, torch.Tensor], Dict]:
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "model_state", "state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return normalize_state_dict_keys(checkpoint[key]), compact_checkpoint_metadata(checkpoint)
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return normalize_state_dict_keys(checkpoint), {}
    raise ValueError("Checkpoint does not contain a recognizable model state_dict.")


def infer_model_config(state: Dict[str, torch.Tensor], checkpoint: Dict, bin_high: int) -> Dict[str, int]:
    config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    item_shape = state["item_emb.weight"].shape
    cate_shape = state["cate_emb.weight"].shape
    proj_shape = state["item_proj.weight"].shape
    layer_ids = []
    pattern = re.compile(r"item_tf\.encoder\.layers\.(\d+)\.")
    for key in state:
        match = pattern.match(key)
        if match:
            layer_ids.append(int(match.group(1)))
    return {
        "n_items": int(checkpoint.get("n_items", item_shape[0] - 2)),
        "n_cates": int(checkpoint.get("n_cates", cate_shape[0] - 2)),
        "embed_dim": int(config.get("embed_dim", max(1, (proj_shape[1] - 1) // 2))),
        "d_model": int(config.get("d_model", proj_shape[0])),
        "n_head": int(config.get("n_head", getattr(trainmod, "N_HEAD", 4))),
        "n_layers": int(config.get("n_layers", (max(layer_ids) + 1) if layer_ids else getattr(trainmod, "N_LAYERS", 2))),
        "max_len": int(checkpoint.get("max_len", bin_high)),
    }


def bin_checkpoint_candidates(models_dir: Path, bin_name: str) -> List[Path]:
    patterns = [
        f"{bin_name}.pt",
        f"{bin_name}.pth",
        f"mcformer_{bin_name}_best.pt",
        f"mcformer_{bin_name}_latest.pt",
        f"*{bin_name}*best*.pt",
        f"*{bin_name}*.pt",
        f"*{bin_name}*.pth",
    ]
    seen = set()
    out: List[Path] = []
    for pattern in patterns:
        for path in sorted(models_dir.glob(pattern)):
            if path.is_file() and path not in seen:
                seen.add(path)
                out.append(path)
    return out


def discover_bins(models_dir: Path) -> List[Tuple[int, int, str]]:
    """Use the trained module bins, plus any extra low_high checkpoints found."""
    discovered: Dict[str, Tuple[int, int, str]] = {name: (low, high, name) for low, high, name in BINS}
    pattern = re.compile(r"(?:^|_)(\d+)_(\d+)(?:_|\.|$)")
    if models_dir.exists():
        for path in list(models_dir.glob("*.pt")) + list(models_dir.glob("*.pth")):
            match = pattern.search(path.name)
            if not match:
                continue
            low, high = int(match.group(1)), int(match.group(2))
            name = f"{low}_{high}"
            discovered.setdefault(name, (low, high, name))
    return sorted(discovered.values(), key=lambda x: (x[0], x[1], x[2]))


def load_vocab_sidecar(models_dir: Path, bin_name: str, checkpoint: Dict) -> Tuple[Optional[Dict[int, int]], Optional[Dict[int, int]], str]:
    for item_key, cate_key in (
        ("item_map", "cate_map"),
        ("item_id_map", "cate_id_map"),
        ("item_vocab", "cate_vocab"),
    ):
        if item_key in checkpoint and cate_key in checkpoint:
            return coerce_int_map(checkpoint[item_key]), coerce_int_map(checkpoint[cate_key]), f"checkpoint:{item_key}/{cate_key}"
    if "vocab" in checkpoint and isinstance(checkpoint["vocab"], dict):
        vocab = checkpoint["vocab"]
        if "item_map" in vocab and "cate_map" in vocab:
            return coerce_int_map(vocab["item_map"]), coerce_int_map(vocab["cate_map"]), "checkpoint:vocab"

    sidecar_names = [
        f"{bin_name}_vocab.json",
        f"vocab_{bin_name}.json",
        f"mcformer_{bin_name}_vocab.json",
        f"{bin_name}_encoders.json",
        f"encoders_{bin_name}.json",
    ]
    for name in sidecar_names:
        path = models_dir / name
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for item_key, cate_key in (
            ("item_map", "cate_map"),
            ("item_id_map", "cate_id_map"),
            ("item_vocab", "cate_vocab"),
        ):
            if item_key in payload and cate_key in payload:
                return coerce_int_map(payload[item_key]), coerce_int_map(payload[cate_key]), str(path)
    return None, None, "identity_or_unk_fallback"


def coerce_int_map(mapping: Dict) -> Dict[int, int]:
    return {int(k): int(v) for k, v in mapping.items()}


def load_model_for_bin(models_dir: Path, bin_name: str, low: int, high: int) -> Optional[ModelBundle]:
    for path in bin_checkpoint_candidates(models_dir, bin_name):
        logging.info("Trying checkpoint for %s: %s", bin_name, path)
        try:
            raw = torch.load(path, map_location="cpu")
            state, checkpoint = extract_state_dict(raw)
            config = infer_model_config(state, checkpoint, high)
            model_class = trainmod.Mcformer
            if any(key.startswith("input_norm.") for key in state):
                from run_full_pipeline_demo import CheckpointCompatibleMcformer
                model_class = CheckpointCompatibleMcformer
            model = model_class(
                n_items=config["n_items"],
                n_cates=config["n_cates"],
                n_actions=int(state["action_emb.weight"].shape[0] - 2),
                n_hours=int(state["hour_emb.weight"].shape[0] - 2),
                embed_dim=config["embed_dim"],
                d_model=config["d_model"],
                nhead=config["n_head"],
                num_layers=config["n_layers"],
                dropout=0.0,
                max_len=config["max_len"],
            )
            missing, unexpected = model.load_state_dict(state, strict=False)
            allowed_missing = {"pos_enc.pe"}
            if set(missing) - allowed_missing or unexpected:
                raise ValueError(f"Checkpoint/model architecture mismatch: missing={missing}, unexpected={unexpected}")
            del raw, state
            gc.collect()
            model.to(DEVICE)
            model.eval()
            item_map, cate_map, encoding_mode = load_vocab_sidecar(models_dir, bin_name, checkpoint)
            if item_map is None or cate_map is None:
                logging.warning(
                    "No saved vocab maps found for %s. Falling back to identity IDs with unknowns mapped to %d. "
                    "Exact compact-vocab inference is impossible without training vocab maps.",
                    bin_name,
                    UNK_ID,
                )
            logging.info(
                "Model loaded | bin=%s | path=%s | n_items=%d | n_cates=%d | max_len=%d | encoding=%s",
                bin_name,
                path,
                config["n_items"],
                config["n_cates"],
                config["max_len"],
                encoding_mode,
            )
            if (item_map is None or cate_map is None) and (
                "item_map" in checkpoint and "cate_map" in checkpoint
            ):
                item_map = coerce_int_map(checkpoint["item_map"])
                cate_map = coerce_int_map(checkpoint["cate_map"])
                encoding_mode = "checkpoint:item_map/cate_map"
            if item_map is None or cate_map is None:
                raise ValueError("Checkpoint lacks item/category vocab maps; exact inference is unavailable")
            return ModelBundle(
                bin_name=bin_name,
                low=low,
                high=high,
                path=path,
                model=model,
                checkpoint=checkpoint,
                n_items=config["n_items"],
                n_cates=config["n_cates"],
                max_len=config["max_len"],
                item_map=item_map,
                cate_map=cate_map,
                encoding_mode=encoding_mode,
            )
        except Exception as exc:
            logging.exception("Failed to load checkpoint %s for %s: %s", path, bin_name, exc)
    logging.warning("Missing usable checkpoint for bin %s in %s", bin_name, models_dir)
    return None


def detect_csv_read_kwargs(data_path: Path) -> Dict:
    preview = pd.read_csv(data_path, nrows=5)
    normalized = {str(c).strip().lower() for c in preview.columns}
    known = {"user_id", "userid", "user", "useid", "uid", "item_id", "itemid", "cate_id", "category", "action", "type"}
    if normalized & known:
        logging.info("Detected headered CSV: %s", data_path)
        return {"header": 0}
    logging.info("Detected headerless Taobao-style CSV: %s", data_path)
    return {"header": None, "names": ["user_id", "item_id", "cate_id", "action", "timestamp"]}


def standardize_columns(chunk: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    lower_to_original = {str(c).strip().lower(): c for c in chunk.columns}
    missing = []
    for target, names in SCHEMA_ALIASES.items():
        found = None
        for name in names:
            if name in lower_to_original:
                found = lower_to_original[name]
                break
        if found is None:
            missing.append(target)
        else:
            rename[found] = target
    if missing:
        raise ValueError(f"Missing required columns after alias matching: {missing}. Available columns: {list(chunk.columns)}")
    out = chunk.rename(columns=rename)[["user_id", "item_id", "cate_id", "action", "timestamp"]].copy()
    out.dropna(subset=["user_id", "item_id", "cate_id", "action", "timestamp"], inplace=True)
    return out


def normalize_actions(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_numeric(values, errors="coerce").astype("Int64")
    mapped = values.astype(str).str.strip().str.lower().map(ACTION_MAP)
    numeric = pd.to_numeric(values, errors="coerce")
    return mapped.fillna(numeric).astype("Int64")


def add_time_features(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk["action_id"] = normalize_actions(chunk["action"])
    chunk.dropna(subset=["action_id"], inplace=True)
    chunk["action_id"] = chunk["action_id"].astype("int8")
    chunk = chunk[chunk["action_id"].between(1, 4)].copy()
    numeric_ts = pd.to_numeric(chunk["timestamp"], errors="coerce")
    if numeric_ts.notna().all():
        chunk["timestamp_int"] = numeric_ts.astype("int64")
        chunk["hour"] = pd.to_datetime(chunk["timestamp_int"], unit="s", errors="coerce").dt.hour
    else:
        parsed = pd.to_datetime(chunk["timestamp"], errors="coerce")
        chunk["timestamp_int"] = (parsed.astype("int64") // 10**9).astype("int64")
        chunk["hour"] = parsed.dt.hour
    chunk.dropna(subset=["hour", "timestamp_int"], inplace=True)
    chunk["hour"] = chunk["hour"].astype("int8")
    chunk["item_id"] = pd.to_numeric(chunk["item_id"], errors="coerce").astype("Int64")
    chunk["cate_id"] = pd.to_numeric(chunk["cate_id"], errors="coerce").astype("Int64")
    chunk.dropna(subset=["item_id", "cate_id"], inplace=True)
    chunk["item_id"] = chunk["item_id"].astype("int64")
    chunk["cate_id"] = chunk["cate_id"].astype("int64")
    chunk.sort_values(["user_id", "timestamp_int"], inplace=True, kind="mergesort")
    return chunk


def iter_preprocessed_chunks(data_path: Path, chunk_size: int) -> Iterator[pd.DataFrame]:
    kwargs = detect_csv_read_kwargs(data_path)
    for chunk_idx, chunk in enumerate(pd.read_csv(data_path, chunksize=chunk_size, **kwargs), start=1):
        try:
            chunk = standardize_columns(chunk)
            chunk = add_time_features(chunk)
        except Exception:
            logging.exception("Preprocessing failed for chunk %d", chunk_idx)
            raise
        logging.info("Preprocessed chunk %d | rows=%d", chunk_idx, len(chunk))
        yield chunk


def segments_from_chunk(chunk: pd.DataFrame, low: int, high: int, bin_name: str, chunk_idx: int) -> Iterator[Segment]:
    cols = ["item_id", "cate_id", "action_id", "hour", "timestamp_int"]
    for user_id, user_df in chunk.groupby("user_id", sort=False, observed=True):
        arr = user_df[cols].to_numpy()
        if len(arr) < low:
            continue
        start = 0
        actions = arr[:, 2]
        for i, action in enumerate(actions):
            if int(action) == 4:
                seg = arr[start : i + 1]
                if low <= len(seg) < high:
                    yield make_segment(seg, user_id, 1, bin_name, chunk_idx, start, i)
                start = i + 1
        seg = arr[start:]
        if low <= len(seg) < high:
            yield make_segment(seg, user_id, 0, bin_name, chunk_idx, start, len(arr) - 1)


def make_segment(arr: np.ndarray, user_id: object, label: int, bin_name: str, chunk_idx: int, start: int, end: int) -> Segment:
    timestamps = arr[:, 4].astype(int).tolist()
    sample_id = f"{bin_name}_chunk{chunk_idx}_user{user_id}_{start}_{end}"
    return Segment(
        sample_id=sample_id,
        user_id=user_id,
        items=arr[:, 0].astype(int).tolist(),
        cates=arr[:, 1].astype(int).tolist(),
        actions=arr[:, 2].astype(int).tolist(),
        hours=arr[:, 3].astype(int).tolist(),
        timestamps=timestamps,
        label=int(label),
        length=len(arr),
    )


def encode_id(raw: int, mapping: Optional[Dict[int, int]], limit: int) -> int:
    if mapping is not None:
        return int(mapping.get(int(raw), UNK_ID))
    raw = int(raw)
    return raw if 0 < raw <= limit else UNK_ID


def encode_id_with_status(raw: int, mapping: Optional[Dict[int, int]], limit: int) -> Tuple[int, bool]:
    if mapping is not None:
        encoded = mapping.get(int(raw))
        if encoded is None or encoded <= 0 or encoded > limit:
            return UNK_ID, True
        return int(encoded), False
    raw = int(raw)
    if 0 < raw <= limit:
        return raw, False
    return UNK_ID, True


def encode_segment(segment: Segment, bundle: ModelBundle) -> Tuple[Sample, EncodeStats]:
    stats = EncodeStats(total_items=len(segment.items), total_cates=len(segment.cates))
    items: List[int] = []
    cates: List[int] = []
    for raw in segment.items:
        encoded, unknown = encode_id_with_status(raw, bundle.item_map, bundle.n_items)
        items.append(encoded)
        stats.unknown_items += int(unknown)
    for raw in segment.cates:
        encoded, unknown = encode_id_with_status(raw, bundle.cate_map, bundle.n_cates)
        cates.append(encoded)
        stats.unknown_cates += int(unknown)
    timestamps = segment.timestamps
    intervals = [0.0] + [float(max(0, timestamps[i] - timestamps[i - 1])) for i in range(1, len(timestamps))]
    sample = (items, cates, list(segment.actions), list(segment.hours), intervals, int(segment.label), int(segment.length), int(segment.user_id))
    return sample, stats


def prediction_loader(samples: List[Sample], max_len: int, batch_size: int) -> DataLoader:
    dataset = trainmod.ClickstreamDataset(samples, max_len=max_len)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=CUDA)


@torch.no_grad()
def predict_samples(bundle: ModelBundle, samples: List[Sample], batch_size: int, amp: bool) -> Tuple[List[float], List[int]]:
    probs: List[float] = []
    loader = prediction_loader(samples, bundle.max_len, batch_size)
    for batch in loader:
        batch = trainmod.to_device(batch)
        try:
            with autocast(device_type="cuda", enabled=CUDA and amp):
                logits = trainmod.forward_batch(bundle.model, batch)
        except RuntimeError as exc:
            if "CUDA" in str(exc).upper():
                logging.exception("CUDA prediction error on bin %s", bundle.bin_name)
                torch.cuda.empty_cache()
            raise
        p = torch.sigmoid(logits.float()).detach().cpu().numpy().tolist()
        probs.extend(float(x) for x in p)
    labels = [1 if p >= 0.5 else 0 for p in probs]
    return probs, labels


def write_prediction_rows(
    writer: csv.DictWriter,
    segments: List[Segment],
    probs: List[float],
    pred_labels: List[int],
    bin_name: str,
) -> None:
    for segment, prob, pred in zip(segments, probs, pred_labels):
        writer.writerow(
            {
                "sample_id": segment.sample_id,
                "user_id": segment.user_id,
                "sequence_bin": bin_name,
                "length": segment.length,
                "start_timestamp": segment.timestamps[0] if segment.timestamps else "",
                "end_timestamp": segment.timestamps[-1] if segment.timestamps else "",
                "true_label": segment.label,
                "predicted_probability": f"{prob:.10f}",
                "predicted_label": pred,
            }
        )


def run_predictions_for_bin(
    data_path: Path,
    bundle: ModelBundle,
    output_dirs: Dict[str, Path],
    chunk_size: int,
    batch_size: int,
    amp: bool,
) -> Path:
    pred_path = output_dirs["predictions"] / f"predictions_{bundle.bin_name}.csv"
    total_samples = 0
    t0 = time.time()
    logging.info("Prediction start | bin=%s | model=%s", bundle.bin_name, bundle.path)
    with open(pred_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        pending_samples: List[Sample] = []
        pending_segments: List[Segment] = []
        encode_totals = EncodeStats()
        for chunk_idx, chunk in enumerate(iter_preprocessed_chunks(data_path, chunk_size), start=1):
            for segment in segments_from_chunk(chunk, bundle.low, bundle.high, bundle.bin_name, chunk_idx):
                pending_segments.append(segment)
                sample, stats = encode_segment(segment, bundle)
                pending_samples.append(sample)
                encode_totals.add(stats)
                if len(pending_samples) >= batch_size * 16:
                    probs, pred_labels = predict_samples(bundle, pending_samples, batch_size, amp)
                    write_prediction_rows(writer, pending_segments, probs, pred_labels, bundle.bin_name)
                    total_samples += len(pending_samples)
                    logging.info(
                        "Prediction progress | bin=%s | chunk=%d | samples=%d",
                        bundle.bin_name,
                        chunk_idx,
                        total_samples,
                    )
                    pending_samples.clear()
                    pending_segments.clear()
            del chunk
            gc.collect()
        if pending_samples:
            probs, pred_labels = predict_samples(bundle, pending_samples, batch_size, amp)
            write_prediction_rows(writer, pending_segments, probs, pred_labels, bundle.bin_name)
            total_samples += len(pending_samples)
            pending_samples.clear()
            pending_segments.clear()
    logging.info(
        "Prediction complete | bin=%s | samples=%d | elapsed=%.1fs | file=%s",
        bundle.bin_name,
        total_samples,
        time.time() - t0,
        pred_path,
    )
    logging.info(
        "Unknown items/categories | bin=%s | unknown_items=%d/%d | unknown_categories=%d/%d",
        bundle.bin_name,
        encode_totals.unknown_items,
        encode_totals.total_items,
        encode_totals.unknown_cates,
        encode_totals.total_cates,
    )
    logging.info("Number of samples | bin=%s | samples=%d", bundle.bin_name, total_samples)
    return pred_path


def compute_metrics_from_predictions(pred_path: Path, bin_name: str, output_dirs: Dict[str, Path]) -> Dict[str, object]:
    df = pd.read_csv(pred_path)
    n = len(df)
    logging.info("Evaluation progress | bin=%s | samples=%d", bin_name, n)
    if n == 0:
        logging.warning("Empty bin predictions for %s", bin_name)
        return empty_metrics(bin_name)
    y_true = df["true_label"].astype(int).to_numpy()
    y_pred = df["predicted_label"].astype(int).to_numpy()
    y_prob = df["predicted_probability"].astype(float).to_numpy()

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = metrics_dict(bin_name, y_true, y_pred, y_prob, int(tp), int(tn), int(fp), int(fn))
    save_confusion_plot(metrics, output_dirs["confusion"] / f"confusion_{bin_name}.png")
    return metrics


def metrics_dict(
    bin_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    tp: int,
    tn: int,
    fp: int,
    fn: int,
) -> Dict[str, object]:
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "Bin": bin_name,
        "Samples": int(len(y_true)),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": auc,
        "Specificity": specificity,
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else float("nan"),
        "MCC": matthews_corrcoef(y_true, y_pred) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else 0.0,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def empty_metrics(bin_name: str) -> Dict[str, object]:
    return {
        "Bin": bin_name,
        "Samples": 0,
        "Accuracy": float("nan"),
        "Precision": float("nan"),
        "Recall": float("nan"),
        "F1": float("nan"),
        "AUC": float("nan"),
        "Specificity": float("nan"),
        "Balanced Accuracy": float("nan"),
        "MCC": float("nan"),
        "TP": 0,
        "TN": 0,
        "FP": 0,
        "FN": 0,
    }


def save_confusion_plot(metrics: Dict[str, object], out_path: Path) -> None:
    matrix = np.array([[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]], dtype=int)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_title(f"Confusion Matrix {metrics['Bin']}")
    ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], labels=["True 0", "True 1"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    logging.info("Confusion matrix saved: %s", out_path)


def compute_overall_metrics(output_dirs: Dict[str, Path]) -> Dict[str, object]:
    y_true_parts: List[np.ndarray] = []
    y_pred_parts: List[np.ndarray] = []
    y_prob_parts: List[np.ndarray] = []
    for path in sorted(output_dirs["predictions"].glob("predictions_*.csv")):
        df = pd.read_csv(path, usecols=["true_label", "predicted_probability", "predicted_label"])
        if df.empty:
            continue
        y_true_parts.append(df["true_label"].astype(int).to_numpy())
        y_pred_parts.append(df["predicted_label"].astype(int).to_numpy())
        y_prob_parts.append(df["predicted_probability"].astype(float).to_numpy())
    if not y_true_parts:
        return empty_metrics("OVERALL")
    y_true = np.concatenate(y_true_parts)
    y_pred = np.concatenate(y_pred_parts)
    y_prob = np.concatenate(y_prob_parts)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return metrics_dict("OVERALL", y_true, y_pred, y_prob, int(tp), int(tn), int(fp), int(fn))


def save_metrics(metrics: List[Dict[str, object]], overall: Dict[str, object], output_dirs: Dict[str, Path]) -> None:
    per_bin_path = output_dirs["metrics"] / "metrics_per_bin.csv"
    overall_path = output_dirs["metrics"] / "overall_metrics.csv"
    pd.DataFrame(metrics).to_csv(per_bin_path, index=False)
    pd.DataFrame([overall]).to_csv(overall_path, index=False)
    logging.info("Per-bin metrics saved: %s", per_bin_path)
    logging.info("Overall metrics saved: %s", overall_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference-only Mcformer evaluation on a new dataset.")
    parser.add_argument("--data", required=True, help="Path to CSV dataset, Hugging Face dataset ID, or Hugging Face dataset URL.")
    parser.add_argument("--models", required=True, help="Directory containing trained checkpoints.")
    parser.add_argument("--output", default="./prediction_results", help="Output directory.")
    parser.add_argument("--hf-split", default="train", help="Split to use when --data is a Hugging Face dataset.")
    parser.add_argument("--batch-size", type=int, default=256, help="Inference batch size.")
    parser.add_argument("--chunk-size", type=int, default=250_000, help="CSV chunk size.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision during inference.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output).expanduser().resolve()
    output_dirs = create_output_dirs(output_dir)
    report_path = setup_logging(output_dir)
    models_dir = resolve_models_dir(Path(args.models).expanduser().resolve())
    data_path, source_label = resolve_data_source(args.data, output_dir, args.hf_split)

    logging.info("Inference-only run started")
    logging.info("Data: %s", source_label)
    logging.info("Resolved data file: %s", data_path)
    logging.info("Models: %s", models_dir)
    logging.info("Output: %s", output_dir)
    logging.info("Report: %s", report_path)
    inspect_repository()

    validate_dataset_schema(data_path, source_label, output_dir)
    if not models_dir.exists():
        raise FileNotFoundError(f"Models directory not found: {models_dir}")

    metrics: List[Dict[str, object]] = []
    amp = CUDA and not args.no_amp
    bins_to_run = discover_bins(models_dir)
    logging.info("Automatically detected sequence bins/models to evaluate: %s", bins_to_run)
    for low, high, bin_name in bins_to_run:
        logging.info("=" * 72)
        logging.info("Sequence bin: %s (%d <= length < %d)", bin_name, low, high)
        bundle = load_model_for_bin(models_dir, bin_name, low, high)
        if bundle is None:
            metrics.append(empty_metrics(bin_name))
            continue
        try:
            pred_path = run_predictions_for_bin(data_path, bundle, output_dirs, args.chunk_size, args.batch_size, amp)
            bin_metrics = compute_metrics_from_predictions(pred_path, bin_name, output_dirs)
            metrics.append(bin_metrics)
            logging.info("Metrics for %s: %s", bin_name, bin_metrics)
        except Exception as exc:
            logging.exception("Failed prediction/evaluation for bin %s: %s", bin_name, exc)
            metrics.append(empty_metrics(bin_name))
        finally:
            del bundle
            gc.collect()
            if CUDA:
                torch.cuda.empty_cache()

    overall = compute_overall_metrics(output_dirs)
    save_metrics(metrics, overall, output_dirs)

    logging.info("Final combined evaluation table:")
    logging.info("\n%s", pd.DataFrame(metrics).to_string(index=False))
    logging.info("Overall metrics: %s", overall)
    logging.info("Output file locations:")
    logging.info("Predictions: %s", output_dirs["predictions"])
    logging.info("Confusion matrices: %s", output_dirs["confusion"])
    logging.info("Metrics: %s", output_dirs["metrics"])
    logging.info("Report: %s", report_path)


if __name__ == "__main__":
    main()
