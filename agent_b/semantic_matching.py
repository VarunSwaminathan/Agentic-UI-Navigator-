from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

try:
    from sentence_transformers import SentenceTransformer, util
except Exception as exc:  # pragma: no cover - dependency optional during scaffolding
    raise RuntimeError(
        "sentence-transformers is required for SemanticMatcher. Install it via pip."
    ) from exc


@dataclass
class MatchResult:
    text: str
    score: float


class SemanticMatcher: # Embeds DOM snippets and matches them to natural-language intents
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)

    def best_match(self, candidates: Sequence[str], query: str, top_k: int = 3) -> List[MatchResult]:
        clean_candidates = [text for text in candidates if isinstance(text, str) and text.strip()]
        if not clean_candidates:
            return []
        embeddings = self.model.encode(list(clean_candidates), convert_to_tensor=True)
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        scores = util.cos_sim(query_embedding, embeddings)[0]
        ranked: List[Tuple[str, float]] = sorted(
            zip(clean_candidates, scores.tolist()), key=lambda item: item[1], reverse=True
        )[:top_k]
        return [MatchResult(text=text, score=score) for text, score in ranked]
