# Mcformer: Purchase Intent Prediction and Complaint RAG Prototype

Mcformer predicts purchase intent from clickstream sequences. Its three Transformer channels model item, category, and action; hour and elapsed-time features are added to each channel. Complaint intelligence and retrieval are a separate prototype that consumes the frozen Mcformer prediction.

## Important: checkpoints are created locally

This repository does not include pretrained Mcformer checkpoints or the Taobao clickstream dataset. You create checkpoints on your computer from a clickstream CSV you are permitted to use. Training saves one best checkpoint per sequence-length bin, along with the item/category vocabularies and model configuration needed to load that checkpoint later. The six bins are `5_20`, `20_40`, `40_60`, `60_80`, `80_100`, and `100_120`.

Do not use checkpoints from a different dataset or training run with unrelated ID mappings. Keep each checkpoint together with the vocabularies saved by that run.

## Requirements

Python 3.10 or later is recommended. Install the core packages:

```powershell
python -m pip install torch pandas numpy scikit-learn matplotlib psutil
```

For the optional complaint/RAG extension, install its additional packages:

```powershell
python -m pip install -r requirements-extension.txt
```

## Dataset format

The training CSV is headerless and has five columns in this order:

```text
user_id,item_id,cate_id,action,timestamp
```

Actions should be `pv`, `cart`, `fav`, or `buy`; timestamps should be Unix seconds. The training pipeline expects records grouped in ascending `user_id` order so it can join users that cross CSV chunk boundaries. Place the file in the project folder as `UserBehavior.csv`, or pass its path with `--data`. The dataset is not uploaded to GitHub.

## Train checkpoints on your dataset

From PowerShell in the project directory, run:

```powershell
python .\mcformer_kaggle_optimized.py --data ".\UserBehavior.csv" --output ".\outputs"
```

To use a different data file or output location, replace those paths. Training processes all six bins and may take several hours. It writes the best and latest checkpoints under `outputs/models/` and aggregate metrics to `outputs/mcformer_results.json`. If training is interrupted, rerun the same command to resume a bin when a compatible latest checkpoint exists.

For a quick one-bin smoke run (this creates a small, low-quality checkpoint and is not a final model):

```powershell
python .\mcformer_kaggle_optimized.py --data ".\UserBehavior.csv" --output ".\outputs-smoke" --row-limit 200000 --epochs 1 --bins 5_20
```

The pipeline splits users among training, validation, and test sets so sessions from a user do not cross split boundaries. Use the reported test metrics from training to summarize this run; do not treat evaluation on the training CSV as independent test performance.

## Test a trained checkpoint on separate data

Use a separate labeled clickstream CSV with the same five-column format and the checkpoints created by the training run:

```powershell
python .\predict_and_evaluate.py --data ".\path\to\heldout_UserBehavior.csv" --models ".\outputs\models" --output ".\prediction_results"
```

Replace `heldout_UserBehavior.csv` with the real path to your held-out file. The script segments the clickstream into purchase-ending positive samples and trailing non-purchase negative samples, then reports predictions and metrics by bin. IDs absent from a checkpoint's saved vocabulary map to the unknown ID; use data from the same source/domain where possible. A smoke run is for checking that training and checkpoint loading work, not for claiming model quality.

## Tests

Run the extension and checkpoint-loading tests with:

```powershell
python -m unittest tests.test_complaint_extension -v
```

## Complaint and retrieval prototype

See [README_EXTENSION.md](README_EXTENSION.md) for complaint-layer training, FAISS index creation, and the demo pipeline. This extension requires separately prepared complaint and resolution data. Template response scores do not measure LLM answer quality.

## Main files

- `mcformer_kaggle_optimized.py`: configurable training and evaluation.
- `predict_and_evaluate.py`: inference/evaluation from saved checkpoints.
- `evaluate_part2_metrics.py`: optional offline evaluation of the complaint/RAG prototype.
- `model.py`, `dataset.py`: baseline model modules used by the optional demo.
- `complaint_intelligence/`, `extension_cli.py`, `run_full_pipeline_demo.py`: optional complaint/RAG prototype.
- `tests/`: extension and checkpoint tests.
