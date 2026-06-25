import unittest

import pandas as pd
import torch

from complaint_intelligence.generation import TemplateResponseGenerator
from complaint_intelligence.layer import ComplaintIntelligenceLayer
from complaint_intelligence.mcformer_adapter import MCFORMER_INPUT_KEYS, McformerInference
from complaint_intelligence.pipeline import McformerComplaintPipeline
from complaint_intelligence.schemas import RetrievedCase


def training_data():
    return pd.DataFrame([
        {"purchase_probability": .9, "repeat_contacts": 0, "channel": "web", "complaint_text": "cannot find receipt", "complaint_occurred": 0, "severity": "Low", "resolution_type": "Self Service", "resolution_time_hours": 2},
        {"purchase_probability": .8, "repeat_contacts": 1, "channel": "chat", "complaint_text": "delivery is late", "complaint_occurred": 1, "severity": "Medium", "resolution_type": "Assisted Chat", "resolution_time_hours": 8},
        {"purchase_probability": .7, "repeat_contacts": 3, "channel": "email", "complaint_text": "charged twice and no reply", "complaint_occurred": 1, "severity": "High", "resolution_type": "Escalation", "resolution_time_hours": 72},
        {"purchase_probability": .4, "repeat_contacts": 0, "channel": "web", "complaint_text": "how to update address", "complaint_occurred": 0, "severity": "Low", "resolution_type": "Self Service", "resolution_time_hours": 1},
        {"purchase_probability": .6, "repeat_contacts": 2, "channel": "chat", "complaint_text": "damaged item refund", "complaint_occurred": 1, "severity": "High", "resolution_type": "Refund", "resolution_time_hours": 48},
        {"purchase_probability": .5, "repeat_contacts": 1, "channel": "chat", "complaint_text": "promo was not applied", "complaint_occurred": 1, "severity": "Medium", "resolution_type": "Discount Incentive", "resolution_time_hours": 24},
    ])


class StubMcformer:
    def predict(self, batch):
        return .81, 1


class StubRetriever:
    def search(self, text, top_k):
        return [RetrievedCase(text, "Agent checked delivery status", "Assisted Chat", "Medium", "Resolved", .91)]


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(0.0))
        self.received = None

    def forward(self, *inputs):
        self.received = inputs
        return torch.tensor([2.0], device=self.anchor.device)


class ComplaintExtensionTest(unittest.TestCase):
    def test_mcformer_adapter_preserves_forward_contract(self):
        model = RecordingModel()
        adapter = McformerInference(model)
        batch = {key: torch.full((1, 2), index) for index, key in enumerate(MCFORMER_INPUT_KEYS)}
        probability, prediction = adapter.predict(batch)
        self.assertEqual([int(value[0, 0]) for value in model.received], list(range(10)))
        self.assertAlmostEqual(probability, float(torch.sigmoid(torch.tensor(2.0))), places=6)
        self.assertEqual(prediction, 1)

    def test_layer_and_pipeline_return_explainable_contract(self):
        layer = ComplaintIntelligenceLayer(
            numeric_features=["purchase_probability", "repeat_contacts"],
            categorical_features=["channel"],
        ).fit(training_data())
        pipeline = McformerComplaintPipeline(
            StubMcformer(), layer, StubRetriever(), TemplateResponseGenerator(), top_k=1
        )
        result = pipeline.predict({}, {"repeat_contacts": 1, "channel": "chat"}, "delivery is very late")
        payload = result.to_dict()
        self.assertEqual(payload["purchase_probability"], .81)
        self.assertEqual(payload["purchase_prediction"], 1)
        self.assertLessEqual(0, payload["complaint_propensity"])
        self.assertLessEqual(payload["complaint_propensity"], 1)
        self.assertIn(payload["severity"], {"Low", "Medium", "High"})
        self.assertEqual(len(payload["retrieved_cases"]), 1)
        self.assertTrue(payload["generated_response"])


if __name__ == "__main__":
    unittest.main()
