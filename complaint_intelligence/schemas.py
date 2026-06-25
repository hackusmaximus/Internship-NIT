from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class ComplaintPrediction:
    complaint_propensity: float
    severity: str
    resolution_type: str
    estimated_resolution_time: str


@dataclass(frozen=True)
class RetrievedCase:
    complaint_text: str
    resolution_text: str
    resolution_type: str
    severity: str
    intervention_outcome: str
    similarity_score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PipelineResult:
    purchase_probability: float
    purchase_prediction: int
    complaint_propensity: float
    severity: str
    resolution_type: str
    estimated_resolution_time: str
    retrieved_cases: List[RetrievedCase]
    generated_response: str

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["retrieved_cases"] = [case.to_dict() for case in self.retrieved_cases]
        return result
