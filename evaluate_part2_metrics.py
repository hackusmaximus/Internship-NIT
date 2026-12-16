import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from complaint_intelligence import ComplaintIntelligenceLayer, TemplateResponseGenerator
from complaint_intelligence.layer import RESOLUTION_LABELS, SEVERITY_LABELS
from complaint_intelligence.rag import SentenceTransformerEncoder
from complaint_intelligence.schemas import ComplaintPrediction, RetrievedCase


NUMERIC_FEATURES = [
    "length",
    "n_pv",
    "n_cart",
    "n_fav",
    "n_buy",
    "cart_abandon_rate",
    "fav_no_buy_rate",
    "item_diversity",
    "cat_diversity",
    "repeat_view_rate",
    "effort_clicks",
    "time_span_sec",
    "max_gap_sec",
    "converted",
]


def norm_severity(value):
    if pd.isna(value):
        return value
    return SEVERITY_LABELS.get(str(value).strip().lower(), value)


def norm_resolution(value):
    if pd.isna(value):
        return value
    return RESOLUTION_LABELS.get(str(value).strip().lower(), value)


def split_data(data):
    return train_test_split(
        data,
        test_size=0.25,
        random_state=42,
        stratify=data["complaint_flag"],
    )


def evaluate_complaint_layer(data):
    train, test = split_data(data)
    layer = ComplaintIntelligenceLayer(numeric_features=NUMERIC_FEATURES).fit(
        train,
        propensity_target="complaint_flag",
        severity_target="severity",
        resolution_target="resolution_type",
        time_target="resolution_time_hours",
    )

    y_true_flag = test["complaint_flag"].astype(int).tolist()
    y_pred_flag = []
    severity_true = []
    severity_pred = []
    resolution_true = []
    resolution_pred = []
    response_times = []

    for _, row in test.iterrows():
        features = {key: row[key] for key in NUMERIC_FEATURES}
        complaint_text = "" if pd.isna(row["complaint_text"]) else str(row["complaint_text"])
        start = time.perf_counter()
        pred = layer.predict(0.5, features, complaint_text)
        response_times.append(time.perf_counter() - start)
        y_pred_flag.append(int(pred.complaint_propensity >= 0.5))
        if pd.notna(row["severity"]):
            severity_true.append(norm_severity(row["severity"]))
            severity_pred.append(pred.severity)
        if pd.notna(row["resolution_type"]):
            resolution_true.append(norm_resolution(row["resolution_type"]))
            resolution_pred.append(pred.resolution_type)

    return {
        "test_rows": len(test),
        "complaint_test_rows": int(test["complaint_flag"].sum()),
        "complaint_detection_accuracy": accuracy_score(y_true_flag, y_pred_flag),
        "complaint_classification_precision": precision_score(y_true_flag, y_pred_flag, zero_division=0),
        "complaint_classification_recall": recall_score(y_true_flag, y_pred_flag, zero_division=0),
        "complaint_classification_f1": f1_score(y_true_flag, y_pred_flag, zero_division=0),
        "severity_prediction_accuracy": accuracy_score(severity_true, severity_pred),
        "resolution_recommendation_accuracy": (
            accuracy_score(resolution_true, resolution_pred) if resolution_true else None
        ),
        "avg_complaint_layer_prediction_time_ms": float(np.mean(response_times) * 1000),
    }


def dcg(relevances):
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances))


def evaluate_retrieval(data, top_k=3):
    complaint_rows = data[
        data["complaint_text"].notna()
        & data["resolution_text"].notna()
        & data["resolution_type"].notna()
    ].copy()
    complaint_rows["resolution_norm"] = complaint_rows["resolution_type"].map(norm_resolution)
    complaint_rows["severity_norm"] = complaint_rows["severity"].map(norm_severity)
    complaint_rows = complaint_rows.reset_index(drop=True)

    encoder = SentenceTransformerEncoder()
    texts = complaint_rows["complaint_text"].astype(str).tolist()
    vectors = encoder.encode(texts)
    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -np.inf)

    precision_values = []
    recall_values = []
    reciprocal_ranks = []
    ndcg_values = []
    query_times = []

    labels = complaint_rows["resolution_norm"].tolist()
    for i, label in enumerate(labels):
        start = time.perf_counter()
        ranked = np.argsort(-similarities[i])[:top_k]
        query_times.append(time.perf_counter() - start)
        rel = [1 if labels[j] == label else 0 for j in ranked]
        relevant_total = sum(1 for j, other in enumerate(labels) if j != i and other == label)
        precision_values.append(sum(rel) / top_k)
        recall_values.append(sum(rel) / relevant_total if relevant_total else 0.0)
        reciprocal_ranks.append(1 / (rel.index(1) + 1) if 1 in rel else 0.0)
        ideal_hits = min(relevant_total, top_k)
        ideal = [1] * ideal_hits + [0] * (top_k - ideal_hits)
        ndcg_values.append(dcg(rel) / dcg(ideal) if ideal_hits else 0.0)

    return {
        "retrieval_rows": len(complaint_rows),
        "relevance_definition": "same normalized resolution_type as query complaint",
        "precision_at_3": float(np.mean(precision_values)),
        "recall_at_3": float(np.mean(recall_values)),
        "mrr_at_3": float(np.mean(reciprocal_ranks)),
        "ndcg_at_3": float(np.mean(ndcg_values)),
        "avg_retrieval_ranking_time_ms": float(np.mean(query_times) * 1000),
    }


def lcs_len(a, b):
    dp = [0] * (len(b) + 1)
    for token_a in a:
        prev = 0
        for j, token_b in enumerate(b, 1):
            old = dp[j]
            if token_a == token_b:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = old
    return dp[-1]


def rouge_l_f1(candidate, reference):
    cand = candidate.lower().split()
    ref = reference.lower().split()
    if not cand or not ref:
        return 0.0
    lcs = lcs_len(cand, ref)
    precision = lcs / len(cand)
    recall = lcs / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def bleu1(candidate, reference):
    cand = candidate.lower().split()
    ref = reference.lower().split()
    if not cand or not ref:
        return 0.0
    ref_counts = defaultdict(int)
    for token in ref:
        ref_counts[token] += 1
    hits = 0
    for token in cand:
        if ref_counts[token] > 0:
            hits += 1
            ref_counts[token] -= 1
    brevity = min(1.0, math.exp(1 - len(ref) / len(cand))) if cand else 0.0
    return brevity * hits / len(cand)


def evaluate_generation_proxy(data, max_rows=30):
    rows = data[data["complaint_text"].notna() & data["resolution_text"].notna()].head(max_rows)
    generator = TemplateResponseGenerator()
    rouge_scores = []
    bleu_scores = []
    times = []
    for _, row in rows.iterrows():
        prediction = ComplaintPrediction(
            complaint_propensity=float(row.get("complaint_propensity", 0.5)),
            severity=norm_severity(row["severity"]),
            resolution_type=norm_resolution(row["resolution_type"]),
            estimated_resolution_time=f"{int(row['resolution_time_hours'])} hours"
            if pd.notna(row.get("resolution_time_hours"))
            else "48 hours",
        )
        case = RetrievedCase(
            complaint_text=str(row["complaint_text"]),
            resolution_text=str(row["resolution_text"]),
            resolution_type=str(row["resolution_type"]),
            severity=str(row["severity"]),
            intervention_outcome=str(row["intervention_outcome"]),
            similarity_score=1.0,
        )
        start = time.perf_counter()
        generated = generator.generate(str(row["complaint_text"]), prediction, [case])
        times.append(time.perf_counter() - start)
        reference = str(row["resolution_text"])
        rouge_scores.append(rouge_l_f1(generated, reference))
        bleu_scores.append(bleu1(generated, reference))
    return {
        "generation_rows": len(rows),
        "bleu_1_proxy": float(np.mean(bleu_scores)) if bleu_scores else None,
        "rouge_l_proxy": float(np.mean(rouge_scores)) if rouge_scores else None,
        "avg_template_generation_time_ms": float(np.mean(times) * 1000) if times else None,
        "note": "BLEU/ROUGE are proxy scores against historical resolution_text using the offline template generator, not final LLM quality.",
    }


def main():
    data = pd.read_csv("complaintdataset.csv")
    supervised = evaluate_complaint_layer(data)
    retrieval = evaluate_retrieval(data, top_k=3)
    generation = evaluate_generation_proxy(data)
    report = {
        "dataset": {
            "rows": len(data),
            "complaint_rows": int(data["complaint_flag"].sum()),
            "non_complaint_rows": int((data["complaint_flag"] == 0).sum()),
        },
        "supervised_complaint_intelligence": supervised,
        "rag_retrieval": retrieval,
        "generation_proxy": generation,
        "not_evaluated_requires_judge_or_gold_labels": {
            "bertscore": "Requires bert-score package/model or semantic evaluator.",
            "hallucination_rate": "Requires human/LLM policy-grounding judge and hallucination rubric.",
            "faithfulness": "Requires evidence-grounding judge against retrieved cases.",
            "response_relevance": "Requires human/LLM relevance rubric.",
        },
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/part2_evaluation_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
