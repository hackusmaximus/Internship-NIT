import json
from pathlib import Path
from typing import Iterable, List, Protocol

import numpy as np
import pandas as pd

from .schemas import RetrievedCase


RETRIEVAL_COLUMNS = (
    "complaint_text",
    "resolution_text",
    "resolution_type",
    "severity",
    "intervention_outcome",
)


class TextEncoder(Protocol):
    def encode(self, texts: Iterable[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Install sentence-transformers to build or query the RAG index") from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False),
            dtype="float32",
        )


class FaissComplaintRetriever:
    def __init__(self, encoder: TextEncoder, index=None, metadata=None):
        self.encoder = encoder
        self.index = index
        self.metadata = list(metadata or [])

    @staticmethod
    def _faiss():
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("Install faiss-cpu to build or query the RAG index") from exc
        return faiss

    def build(self, data: pd.DataFrame) -> "FaissComplaintRetriever":
        missing = sorted(set(RETRIEVAL_COLUMNS) - set(data.columns))
        if missing:
            raise ValueError(f"Retrieval data is missing columns: {missing}")
        clean = data.loc[:, RETRIEVAL_COLUMNS].fillna("").astype(str)
        clean = clean[
            clean["complaint_text"].str.strip().ne("")
            & clean["resolution_text"].str.strip().ne("")
        ].reset_index(drop=True)
        if clean.empty:
            raise ValueError("Retrieval data contains no rows with both complaint and resolution text")
        vectors = self.encoder.encode(clean["complaint_text"].tolist())
        if vectors.ndim != 2 or len(vectors) != len(clean):
            raise ValueError("Encoder returned an invalid embedding matrix")
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        self._faiss().normalize_L2(vectors)
        self.index = self._faiss().IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.metadata = clean.to_dict(orient="records")
        return self

    def search(self, complaint_text: str, top_k: int = 3) -> List[RetrievedCase]:
        if self.index is None:
            raise RuntimeError("FAISS index has not been built or loaded")
        if not complaint_text.strip() or top_k <= 0:
            return []
        query = np.ascontiguousarray(self.encoder.encode([complaint_text]), dtype="float32")
        self._faiss().normalize_L2(query)
        scores, indices = self.index.search(query, min(top_k, len(self.metadata)))
        results = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            row = self.metadata[int(index)]
            results.append(RetrievedCase(**row, similarity_score=float(score)))
        return results

    def save(self, directory) -> None:
        if self.index is None:
            raise RuntimeError("Cannot save an empty FAISS index")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._faiss().write_index(self.index, str(directory / "complaints.faiss"))
        (directory / "metadata.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory, encoder: TextEncoder) -> "FaissComplaintRetriever":
        directory = Path(directory)
        index = cls._faiss().read_index(str(directory / "complaints.faiss"))
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if index.ntotal != len(metadata):
            raise ValueError("FAISS index and metadata contain different record counts")
        return cls(encoder=encoder, index=index, metadata=metadata)
