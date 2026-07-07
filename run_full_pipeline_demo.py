import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from complaint_intelligence import (
    ComplaintIntelligenceLayer,
    FaissComplaintRetriever,
    McformerComplaintPipeline,
    McformerInference,
    OpenAIResponseGenerator,
    SentenceTransformerEncoder,
    TemplateResponseGenerator,
)
from dataset import ClickstreamDataset
import torch.nn as nn

from model import CrossFusionLayer, Mcformer, SingleChannelTransformer


BINS = {
    "5_20": (5, 20),
    "20_40": (20, 40),
    "40_60": (40, 60),
    "60_80": (60, 80),
    "80_100": (80, 100),
    "100_120": (100, 120),
}

CHECKPOINTS = {
    "5_20": "model/mcformer_5_20_best.pt",
    "20_40": "model/mcformer_20_40_best.pt",
    "40_60": "model/mcformer_40_60_best.pt",
    "60_80": "model/mcformer_60_80_best.pt",
    "80_100": "model/mcformer_80_100_best.pt",
    "100_120": "model/mcformer_100_120_best.pt",
}


class SingleChannelTransformerWithOutputNorm(SingleChannelTransformer):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, dropout=0.1):
        super().__init__(d_model, nhead, num_layers, dim_feedforward, dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, enc_input, dec_input):
        return self.out_norm(super().forward(enc_input, dec_input))


class CrossFusionLayerWithNorm(CrossFusionLayer):
    def __init__(self, d_model, dropout=0.1):
        super().__init__(d_model, dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, O_I, O_A, O_C):
        return self.norm(super().forward(O_I, O_A, O_C))


class CheckpointCompatibleMcformer(Mcformer):
    """Mcformer loader for checkpoints that include extra LayerNorm weights."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        d_model = self.d_model
        self.input_norm = nn.LayerNorm(d_model)
        tf_kwargs = dict(
            d_model=d_model,
            nhead=kwargs.get("nhead", 4),
            num_layers=kwargs.get("num_layers", 2),
            dim_feedforward=d_model * 4,
            dropout=kwargs.get("dropout", 0.1),
        )
        self.item_tf = SingleChannelTransformerWithOutputNorm(**tf_kwargs)
        self.cate_tf = SingleChannelTransformerWithOutputNorm(**tf_kwargs)
        self.action_tf = SingleChannelTransformerWithOutputNorm(**tf_kwargs)
        self.cross_fusion = CrossFusionLayerWithNorm(d_model, dropout=kwargs.get("dropout", 0.1))

    def _build_channel_input(self, attr_emb, hour_emb, time_interval, proj):
        return self.input_norm(super()._build_channel_input(attr_emb, hour_emb, time_interval, proj))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Mcformer -> Complaint Intelligence -> RAG -> response generation."
    )
    parser.add_argument("--csv", default="UserBehavior.csv")
    parser.add_argument("--bin", default="5_20", choices=sorted(BINS))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--complaint-layer", default="artifacts/complaint_layer.joblib")
    parser.add_argument("--rag-index", default="artifacts/rag")
    parser.add_argument("--max-rows", type=int, default=1_000_000)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--complaint-text",
        default="My order was delayed and support has not responded even after multiple attempts.",
    )
    parser.add_argument("--use-openai", "--use-llm", dest="use_llm", action="store_true")
    parser.add_argument("--llm-api-key", default=None)
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-model", default=None)
    return parser.parse_args()


def checkpoint_state(path: Path) -> Dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu")
    for key in ("model_state_dict", "model_state", "state_dict"):
        if isinstance(checkpoint, dict) and key in checkpoint:
            return checkpoint[key]
    if isinstance(checkpoint, dict) and "item_emb.weight" in checkpoint:
        return checkpoint
    raise ValueError(f"Could not find a model state dict in {path}")


def build_model_from_state(state: Dict[str, torch.Tensor], max_len: int, device: torch.device) -> Mcformer:
    embed_dim = int(state["item_emb.weight"].shape[1])
    d_model = int(state["classifier.weight"].shape[1])
    model_cls = CheckpointCompatibleMcformer if "input_norm.weight" in state else Mcformer
    model = model_cls(
        n_items=int(state["item_emb.weight"].shape[0] - 2),
        n_cates=int(state["cate_emb.weight"].shape[0] - 2),
        n_actions=int(state["action_emb.weight"].shape[0] - 2),
        n_hours=int(state["hour_emb.weight"].shape[0] - 2),
        embed_dim=embed_dim,
        d_model=d_model,
        nhead=4,
        num_layers=2,
        max_len=max_len,
    ).to(device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {"pos_enc.pe"}
    if any(key not in allowed_missing for key in missing):
        raise RuntimeError(f"Unexpected missing Mcformer checkpoint keys: {missing}")
    if unexpected:
        print(f"Warning: ignored checkpoint-only keys: {unexpected}")
    model.eval()
    return model


def encode_prefix(csv_path: Path, max_rows: int) -> pd.DataFrame:
    action_map = {"pv": 1, "cart": 2, "fav": 3, "buy": 4}
    df = pd.read_csv(
        csv_path,
        header=None,
        names=["user_id", "item_id", "cate_id", "action", "timestamp"],
        nrows=max_rows,
    )
    if df.empty:
        raise ValueError(f"No rows were read from {csv_path}")
    df["action_id"] = df["action"].map(action_map)
    df = df[df["action_id"].notna()].copy()
    df["action_id"] = df["action_id"].astype(np.int8)
    df["hour"] = pd.to_datetime(df["timestamp"], unit="s").dt.hour.astype(np.int8)

    item_encoder = pd.Series(np.arange(1, df["item_id"].nunique() + 1), index=df["item_id"].unique())
    cate_encoder = pd.Series(np.arange(1, df["cate_id"].nunique() + 1), index=df["cate_id"].unique())
    df["item_id"] = item_encoder[df["item_id"].values].values
    df["cate_id"] = cate_encoder[df["cate_id"].values].values
    return df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)


def build_samples(df: pd.DataFrame, low: int, high: int) -> List[dict]:
    samples = []
    for _, group in df.groupby("user_id", sort=False):
        items = group["item_id"].astype(int).tolist()
        cates = group["cate_id"].astype(int).tolist()
        actions = group["action_id"].astype(int).tolist()
        hours = group["hour"].astype(int).tolist()
        times = group["timestamp"].astype(int).tolist()
        start = 0
        for i, action in enumerate(actions):
            if action == 4:
                sample = make_sample(items, cates, actions, hours, times, start, i + 1, label=1)
                if low <= sample["length"] < high:
                    samples.append(sample)
                start = i + 1
        sample = make_sample(items, cates, actions, hours, times, start, len(items), label=0)
        if low <= sample["length"] < high:
            samples.append(sample)
    return samples


def make_sample(
    items: List[int],
    cates: List[int],
    actions: List[int],
    hours: List[int],
    times: List[int],
    start: int,
    end: int,
    label: int,
) -> dict:
    t = times[start:end]
    intervals = [0] + [t[i] - t[i - 1] for i in range(1, len(t))] if t else []
    return {
        "item_seq": items[start:end],
        "cate_seq": cates[start:end],
        "action_seq": actions[start:end],
        "hour_seq": hours[start:end],
        "time_interval": intervals,
        "label": label,
        "length": end - start,
    }


def sample_to_mcformer_batch(sample: dict, max_len: int) -> Dict[str, torch.Tensor]:
    row = ClickstreamDataset([sample], max_len=max_len)[0]
    return {key: value.unsqueeze(0) for key, value in row.items() if key != "label"}


def complaint_features(sample: dict) -> Dict[str, float]:
    actions = sample["action_seq"]
    length = int(sample["length"])
    n_pv = int(sum(action == 1 for action in actions))
    n_cart = int(sum(action == 2 for action in actions))
    n_fav = int(sum(action == 3 for action in actions))
    n_buy = int(sum(action == 4 for action in actions))
    item_diversity = int(len(set(sample["item_seq"])))
    cat_diversity = int(len(set(sample["cate_seq"])))
    repeat_view_rate = 1.0 - (item_diversity / max(n_pv, 1)) if n_pv else 0.0
    intervals = sample["time_interval"]
    return {
        "length": length,
        "n_pv": n_pv,
        "n_cart": n_cart,
        "n_fav": n_fav,
        "n_buy": n_buy,
        "cart_abandon_rate": float(n_cart > 0 and n_buy == 0),
        "fav_no_buy_rate": float(n_fav > 0 and n_buy == 0),
        "item_diversity": item_diversity,
        "cat_diversity": cat_diversity,
        "repeat_view_rate": float(max(0.0, repeat_view_rate)),
        "effort_clicks": length,
        "time_span_sec": float(sum(intervals)),
        "max_gap_sec": float(max(intervals) if intervals else 0.0),
        "converted": int(n_buy > 0),
    }


def main():
    args = parse_args()
    low, high = BINS[args.bin]
    checkpoint_path = Path(args.checkpoint or CHECKPOINTS[args.bin])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state = checkpoint_state(checkpoint_path)
    model = build_model_from_state(state, max_len=high, device=device)
    mcformer = McformerInference(model, device=device)

    df = encode_prefix(Path(args.csv), args.max_rows)
    samples = build_samples(df, low, high)
    if not samples:
        raise ValueError(
            f"No {args.bin} samples found in the first {args.max_rows:,} rows. "
            "Increase --max-rows or choose another --bin."
        )
    sample = samples[args.sample_index % len(samples)]
    mcformer_batch = sample_to_mcformer_batch(sample, max_len=high)

    complaint_layer = ComplaintIntelligenceLayer.load(args.complaint_layer)
    encoder = SentenceTransformerEncoder()
    retriever = FaissComplaintRetriever.load(args.rag_index, encoder)
    generator = (
        OpenAIResponseGenerator(
            api_key=args.llm_api_key,
            base_url=args.llm_base_url,
            model=args.llm_model,
        )
        if args.use_llm
        else TemplateResponseGenerator()
    )
    pipeline = McformerComplaintPipeline(
        mcformer=mcformer,
        complaint_layer=complaint_layer,
        retriever=retriever,
        response_generator=generator,
        top_k=args.top_k,
    )

    result = pipeline.predict(
        mcformer_batch=mcformer_batch,
        complaint_features=complaint_features(sample),
        complaint_text=args.complaint_text,
    )
    payload = result.to_dict()
    payload["mcformer_bin"] = args.bin
    payload["checkpoint"] = str(checkpoint_path)
    payload["source_rows_read"] = len(df)
    payload["candidate_samples_found"] = len(samples)
    payload["selected_sample_label"] = int(sample["label"])
    payload["selected_sample_length"] = int(sample["length"])
    payload["complaint_features"] = complaint_features(sample)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
