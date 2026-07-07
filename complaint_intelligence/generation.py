import json
import os
from pathlib import Path
from typing import List, Optional, Protocol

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
    """LLM response generator using OpenAI or OpenAI-compatible chat APIs."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client=None,
        prefer_responses_api: bool = False,
    ):
        load_dotenv()
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError("Install openai to use OpenAIResponseGenerator") from exc
            api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
            base_url = base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL") or os.getenv("GROQ_BASE_URL")
            if not api_key:
                raise ValueError(
                    "Missing LLM API key. Set OPENAI_API_KEY, LLM_API_KEY, or GROQ_API_KEY in your environment "
                    "or pass api_key=... to OpenAIResponseGenerator."
                )
            model = model or os.getenv("OPENAI_MODEL") or os.getenv("LLM_MODEL") or os.getenv("GROQ_MODEL")
            if api_key.startswith("gsk_"):
                base_url = base_url or "https://api.groq.com/openai/v1"
                if not model or model == "gpt-4.1-mini":
                    model = "llama-3.1-8b-instant"
            kwargs = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            client = OpenAI(**kwargs)
        self.client = client
        self.model = model or os.getenv("OPENAI_MODEL") or os.getenv("LLM_MODEL") or os.getenv("GROQ_MODEL") or "gpt-4.1-mini"
        self.prefer_responses_api = prefer_responses_api

    def generate(self, complaint_text: str, prediction: ComplaintPrediction, cases: List[RetrievedCase]) -> str:
        prompt = build_prompt(complaint_text, prediction, cases)
        methods = [self._generate_with_chat_completions, self._generate_with_responses_api]
        if self.prefer_responses_api:
            methods.reverse()

        errors = []
        for method in methods:
            try:
                return method(prompt)
            except Exception as exc:
                errors.append(f"{method.__name__}: {exc}")
                continue

        raise RuntimeError(
            "LLM API call failed. Check the API key, base URL, model name, and provider endpoint. "
            + " | ".join(errors)
        )

    def _generate_with_chat_completions(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        content = response.choices[0].message.content
        if isinstance(content, list):
            content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        if not content:
            raise ValueError("chat completion returned no message content")
        return content.strip()

    def _generate_with_responses_api(self, prompt: str) -> str:
        response = self.client.responses.create(
            model=self.model,
            instructions=SYSTEM_PROMPT,
            input=prompt,
            temperature=0.2,
        )
        if not response.output_text:
            raise ValueError("responses API returned no output_text")
        return response.output_text.strip()


def load_dotenv(path: os.PathLike | str = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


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
