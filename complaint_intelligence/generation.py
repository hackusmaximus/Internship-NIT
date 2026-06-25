import json
from typing import List, Protocol

from .schemas import ComplaintPrediction, RetrievedCase


SYSTEM_PROMPT = """You are a professional customer support assistant.
Use only the supplied complaint and retrieved historical evidence. Do not invent
policies, eligibility rules, refunds, guarantees, or facts. If evidence is
insufficient, say that an agent must verify the applicable policy. Be concise.
Return a customer-facing response, next action, escalation recommendation, and
estimated timeline."""


class ResponseGenerator(Protocol):
    def generate(self, complaint_text: str, prediction: ComplaintPrediction, cases: List[RetrievedCase]) -> str: ...


def build_prompt(complaint_text: str, prediction: ComplaintPrediction, cases: List[RetrievedCase]) -> str:
    evidence = [case.to_dict() for case in cases]
    return (
        f"Customer Complaint: {complaint_text}\n"
        f"Predicted Severity: {prediction.severity}\n"
        f"Recommended Resolution: {prediction.resolution_type}\n"
        f"Estimated Resolution Time: {prediction.estimated_resolution_time}\n"
        f"Retrieved Cases and Historical Resolutions: {json.dumps(evidence, ensure_ascii=True)}"
    )


class OpenAIResponseGenerator:
    def __init__(self, model: str = "gpt-4.1-mini", client=None):
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError("Install openai to use OpenAIResponseGenerator") from exc
            client = OpenAI()
        self.client = client
        self.model = model

    def generate(self, complaint_text: str, prediction: ComplaintPrediction, cases: List[RetrievedCase]) -> str:
        response = self.client.responses.create(
            model=self.model,
            instructions=SYSTEM_PROMPT,
            input=build_prompt(complaint_text, prediction, cases),
            temperature=0.2,
        )
        return response.output_text.strip()


class TemplateResponseGenerator:
    """Offline, evidence-bounded fallback for development and tests."""

    def generate(self, complaint_text: str, prediction: ComplaintPrediction, cases: List[RetrievedCase]) -> str:
        evidence = " Historical cases support this approach." if cases else " An agent must verify the applicable policy."
        escalation = "Escalate to a specialist." if prediction.severity.lower() == "high" else "Escalate if the proposed action does not resolve the issue."
        return (
            f"We are sorry for the difficulty and have recorded your concern. "
            f"Recommended next action: {prediction.resolution_type}.{evidence} "
            f"{escalation} Estimated timeline: {prediction.estimated_resolution_time}."
        )
