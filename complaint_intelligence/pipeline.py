from typing import Dict

from .schemas import PipelineResult


class McformerComplaintPipeline:
    def __init__(self, mcformer, complaint_layer, retriever, response_generator, top_k: int = 3):
        self.mcformer = mcformer
        self.complaint_layer = complaint_layer
        self.retriever = retriever
        self.response_generator = response_generator
        self.top_k = top_k

    def predict(self, mcformer_batch: Dict, complaint_features: Dict, complaint_text: str) -> PipelineResult:
        purchase_probability, purchase_prediction = self.mcformer.predict(mcformer_batch)
        complaint = self.complaint_layer.predict(
            purchase_probability=purchase_probability,
            features=complaint_features,
            complaint_text=complaint_text,
        )
        cases = self.retriever.search(complaint_text, top_k=self.top_k)
        generated = self.response_generator.generate(complaint_text, complaint, cases)
        return PipelineResult(
            purchase_probability=purchase_probability,
            purchase_prediction=purchase_prediction,
            complaint_propensity=complaint.complaint_propensity,
            severity=complaint.severity,
            resolution_type=complaint.resolution_type,
            estimated_resolution_time=complaint.estimated_resolution_time,
            retrieved_cases=cases,
            generated_response=generated,
        )
