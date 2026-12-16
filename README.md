# Mcformer: Purchase Intent Prediction and Complaint RAG Prototype

This repository contains a three-channel Transformer implementation for purchase-intent prediction from Taobao clickstream sequences. Item, category, and action are the Transformer channels; hour and elapsed-time features are embedded into each channel. Complaint intelligence and retrieval form a separate prototype that consumes the frozen model's probability.

## Setup

Python 3.10+ is recommended. Install core and optional extension dependencies:

```powershell
python -m pip install torch pandas numpy scikit-learn matplotlib
python -m pip install -r requirements-extension.txt
```

The clickstream input is the headerless five-column Taobao `UserBehavior.csv`: `user_id,item_id,cate_id,action,timestamp`. Use a dataset you have permission to use and keep it local; datasets and trained weights are not committed to Git. Training defaults to `UserBehavior.csv` in this directory and writes checkpoints and metrics under `outputs/`.

## Train and evaluate

```powershell
python mcformer_kaggle_optimized.py --data .\UserBehavior.csv --output .\outputs
```

For a bounded smoke run on one length bin:

```powershell
python mcformer_kaggle_optimized.py --data .\UserBehavior.csv --output .\outputs-smoke --row-limit 200000 --epochs 1 --bins 5_20
```

Each checkpoint contains model weights, architecture config, and item/category vocabularies for consistent inference. Evaluation splits users between train, validation, and test to avoid placing sessions from one user into multiple sets. Report results with the split and sampling settings used. Each bin checkpoint is saved under `outputs/models/` as training progresses.

## Inference

`predict_and_evaluate.py` evaluates saved checkpoints on a clickstream CSV with the same schema. It requires checkpoints with vocabulary maps; older weights without maps cannot guarantee exact item/category encoding. Use the matching checkpoint directory created by your own training run:

```powershell
python .\predict_and_evaluate.py --data ".\UserBehavior.csv" --models ".\outputs\models" --output ".\prediction_results"
```

The prediction CSV uses the label produced by the repository's session segmentation (purchase-ending sessions are positive, trailing non-purchase sessions are negative). For an independent test, provide a separate labeled clickstream dataset with the same ID vocabulary and schema.

## Complaint and retrieval extension

See [README_EXTENSION.md](README_EXTENSION.md) for the complaint layer, FAISS index, and CLI demo. This extension requires separately prepared complaint and resolution data. Its metrics are prototype results; template response scores do not measure LLM answer quality.

## Repository contents

- `mcformer_kaggle_optimized.py`: configurable training and evaluation.
- `model.py`, `dataset.py`, `run.py`: original baseline implementation.
- `predict_and_evaluate.py`: checkpoint-based clickstream evaluation.
- `complaint_intelligence/`, `extension_cli.py`, `run_full_pipeline_demo.py`: optional post-Mcformer complaint/RAG prototype.
- `tests/`: extension unit tests.
