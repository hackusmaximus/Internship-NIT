import argparse
import json

import pandas as pd

from complaint_intelligence import ComplaintIntelligenceLayer, FaissComplaintRetriever, SentenceTransformerEncoder


def _columns(value):
    return [part.strip() for part in value.split(",") if part.strip()]


def train_layer(args):
    data = pd.read_csv(args.data)
    layer = ComplaintIntelligenceLayer(
        numeric_features=_columns(args.numeric_features),
        categorical_features=_columns(args.categorical_features),
    ).fit(
        data,
        propensity_target=args.propensity_target,
        severity_target=args.severity_target,
        resolution_target=args.resolution_target,
        time_target=args.time_target,
    )
    layer.save(args.output)
    print(json.dumps({"complaint_layer": args.output, "rows": len(data)}))


def build_index(args):
    data = pd.read_csv(args.data)
    encoder = SentenceTransformerEncoder(args.embedding_model)
    retriever = FaissComplaintRetriever(encoder).build(data)
    retriever.save(args.output)
    print(json.dumps({"rag_index": args.output, "indexed_rows": len(retriever.metadata)}))


def main():
    parser = argparse.ArgumentParser(description="Mcformer complaint intelligence extension utilities")
    commands = parser.add_subparsers(required=True)
    train = commands.add_parser("train-layer")
    train.add_argument("--data", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--numeric-features", default="purchase_probability")
    train.add_argument("--categorical-features", default="")
    train.add_argument("--propensity-target", default="complaint_occurred")
    train.add_argument("--severity-target", default="severity")
    train.add_argument("--resolution-target", default="resolution_type")
    train.add_argument("--time-target", default="resolution_time_hours")
    train.set_defaults(func=train_layer)
    index = commands.add_parser("build-index")
    index.add_argument("--data", required=True)
    index.add_argument("--output", required=True)
    index.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    index.set_defaults(func=build_index)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
