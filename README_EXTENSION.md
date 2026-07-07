# Mcformer Complaint Intelligence and RAG Extension

This extension runs strictly after the existing Mcformer forward pass. It does
not modify `model.py`, `dataset.py`, training, fusion, loss, or evaluation code.

## Data contracts

The complaint-layer training CSV needs:

- `complaint_text`, `complaint_occurred` (0/1), `severity`, `resolution_type`
- `purchase_probability` and the numeric/categorical behavioral features chosen at training
- optional `resolution_time_hours`; resolution-type defaults are used when absent

The retrieval CSV needs exactly these logical fields (additional fields are ignored):

- `complaint_text`, `resolution_text`, `resolution_type`, `severity`
- `intervention_outcome`

Do not train the complaint layer on the Mcformer checkpoint or update Mcformer
weights. Generate `purchase_probability` with the frozen checkpoint and join it
to complaint training examples as an ordinary input feature.

## Install and build

```powershell
pip install -r requirements-extension.txt
python extension_cli.py train-layer --data complaints_train.csv --output artifacts/complaint_layer.joblib --numeric-features "purchase_probability,repeat_contacts,order_value" --categorical-features "channel,customer_tier"
python extension_cli.py build-index --data complaint_history.csv --output artifacts/rag
```

Target column names can be changed with `--propensity-target`,
`--severity-target`, `--resolution-target`, and `--time-target`. Models for
resolution type and time are automatically fitted only on rows where those
labels are present.

## End-to-end use

```python
import json
import torch
from model import Mcformer
from complaint_intelligence import (
    ComplaintIntelligenceLayer, FaissComplaintRetriever,
    McformerComplaintPipeline, McformerInference,
    OpenAIResponseGenerator, SentenceTransformerEncoder,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Mcformer(n_items=N_ITEMS, n_cates=N_CATES,
                 embed_dim=32, d_model=128, nhead=4, num_layers=2).to(device)
model.load_state_dict(torch.load("best_5_20.pt", map_location=device))

mcformer = McformerInference(model, device=device)
complaints = ComplaintIntelligenceLayer.load("artifacts/complaint_layer.joblib")
encoder = SentenceTransformerEncoder("sentence-transformers/all-MiniLM-L6-v2")
retriever = FaissComplaintRetriever.load("artifacts/rag", encoder)
pipeline = McformerComplaintPipeline(
    mcformer, complaints, retriever, OpenAIResponseGenerator(), top_k=3
)

# mcformer_batch is one sample produced by the existing ClickstreamDataset,
# with a batch dimension added to each of its ten model input tensors.
result = pipeline.predict(
    mcformer_batch,
    complaint_features={"repeat_contacts": 2, "order_value": 1499,
                        "channel": "chat", "customer_tier": "standard"},
    complaint_text="My order arrived damaged and I have contacted support twice.",
)
print(json.dumps(result.to_dict(), indent=2))
```

Set `OPENAI_API_KEY` before using `OpenAIResponseGenerator`, or create a `.env`
file from `.env.example`. For OpenAI-compatible providers, set `LLM_API_KEY`,
`LLM_BASE_URL`, and `LLM_MODEL`, or pass them to the demo:

```powershell
python run_full_pipeline_demo.py --use-llm --llm-api-key "your-key" --llm-model "gpt-4.1-mini"
python run_full_pipeline_demo.py --use-llm --llm-api-key "your-key" --llm-base-url "https://api.openai.com/v1" --llm-model "gpt-4.1-mini"
```

The generator prompt is evidence-bounded and explicitly forbids invented policy.
For offline tests, use `TemplateResponseGenerator`.

## Verification

```powershell
python -m unittest discover -s tests -v
```
