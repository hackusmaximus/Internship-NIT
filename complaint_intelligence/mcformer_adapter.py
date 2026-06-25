from typing import Dict, Tuple

import torch


MCFORMER_INPUT_KEYS = (
    "item_seq",
    "item_seq_s",
    "cate_seq",
    "cate_seq_s",
    "action_seq",
    "action_seq_s",
    "hour_seq",
    "hour_seq_s",
    "time_interval",
    "time_interval_s",
)


class McformerInference:
    """Read-only adapter around the original Mcformer prediction path."""

    def __init__(self, model: torch.nn.Module, device=None, threshold: float = 0.5):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.threshold = threshold

    def predict(self, batch: Dict[str, torch.Tensor]) -> Tuple[float, int]:
        missing = [key for key in MCFORMER_INPUT_KEYS if key not in batch]
        if missing:
            raise ValueError(f"Mcformer batch is missing fields: {missing}")
        self.model.eval()
        with torch.no_grad():
            logits = self.model(*(batch[key].to(self.device) for key in MCFORMER_INPUT_KEYS))
            probabilities = torch.sigmoid(logits).detach().cpu().flatten()
        if probabilities.numel() != 1:
            raise ValueError("End-to-end inference expects one user sequence at a time")
        probability = float(probabilities.item())
        return probability, int(probability >= self.threshold)
