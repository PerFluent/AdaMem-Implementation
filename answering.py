from __future__ import annotations

import json
import os
from typing import Iterable, List

from .llm_modules import StructuredLLMRouter
from .schemas import AnswerResult, EvidenceItem, RetrievalPlan


class SimpleAnswerGenerator:
    """Grounded answer synthesis backed by structured LLM output."""

    def __init__(self, llm_router: StructuredLLMRouter):
        self.llm_router = llm_router

    def generate(self, query: str, evidence: Iterable[EvidenceItem], plan: RetrievalPlan) -> AnswerResult:
        ranked = list(evidence)
        indexed = [self._serialize_evidence(index, item) for index, item in enumerate(ranked)]
        _trace(
            "[AnswerGenerator] request "
            f"query={_truncate(query, 160)} evidence_count={len(indexed)} "
            f"sources={[item['source'] for item in indexed[:5]]}"
        )
        payload = self.llm_router.generate(
            "answer",
            schema=_answer_schema(),
            prompt=self._build_prompt(query=query, plan=plan, evidence=indexed),
        )
        _trace(f"[AnswerGenerator] payload={json.dumps(payload, ensure_ascii=False)}")
        selected_indices = [int(index) for index in payload.get("selected_evidence_indices", [])]
        if len(selected_indices) != len(set(selected_indices)):
            raise ValueError("Answer module returned duplicate selected_evidence_indices.")
        used_evidence = self._map_selected_evidence(selected_indices, ranked)
        citations = [str(item) for item in payload.get("citations", []) if item]
        answer_text = str(payload.get("answer_text") or "").strip()
        if not answer_text:
            raise ValueError("Answer module returned an empty answer_text.")
        if citations and not used_evidence:
            raise ValueError("Answer module returned citations without valid selected evidence.")
        for citation in citations:
            if citation not in answer_text:
                raise ValueError(f"Answer text is missing citation token {citation}.")
        return AnswerResult(
            answer_text=answer_text,
            confidence=float(payload.get("confidence", 0.0) or 0.0),
            used_evidence=used_evidence,
            notes=[str(item) for item in payload.get("notes", []) if item],
            citations=citations,
        )

    def _build_prompt(self, *, query: str, plan: RetrievalPlan, evidence: List[dict]) -> str:
        return (
            "Answer the query using only the provided AdaMem evidence.\n"
            "Return JSON only.\n"
            f"query={query}\n"
            f"plan={json.dumps(_plan_dict(plan), ensure_ascii=False)}\n"
            f"evidence={json.dumps(evidence, ensure_ascii=False)}\n"
            "Rules:\n"
            "- If evidence is insufficient, say so explicitly.\n"
            "- selected_evidence_indices must reference only provided evidence rows.\n"
            "- citations must refer to those same evidence rows using a readable source tag such as [persona#0].\n"
            "- Do not invent facts outside the evidence.\n"
            "- Prefer the most direct, participant-matched evidence.\n"
            "- Preserve important time and relationship details when they matter for the query.\n"
            "- If evidence conflicts, mention the uncertainty briefly instead of collapsing it into a false certainty.\n"
            "- The final answer_text must include every citation token listed in citations.\n"
        )

    def _serialize_evidence(self, index: int, item: EvidenceItem) -> dict:
        return {
            "index": index,
            "source": item.source,
            "content": item.content,
            "score": item.score,
            "final_score": item.final_score,
            "participant_id": item.participant_id,
            "metadata": item.metadata,
            "reasons": item.reasons,
        }

    def _map_selected_evidence(self, indices: List[int], ranked: List[EvidenceItem]) -> List[EvidenceItem]:
        selected: List[EvidenceItem] = []
        for index in indices:
            if index < 0 or index >= len(ranked):
                raise ValueError(f"Answer module referenced invalid evidence index {index}.")
            selected.append(ranked[index])
        return selected


def _plan_dict(plan: RetrievalPlan) -> dict:
    return {
        "target_participant": plan.target_participant,
        "target_candidates": list(plan.target_candidates),
        "query_type": plan.query_type,
        "query_intent": plan.query_intent,
        "reasoning_focus": list(plan.reasoning_focus),
        "required_evidence_types": list(plan.required_evidence_types),
        "graph_seed_entities": list(plan.graph_seed_entities),
        "follow_up_hints": list(plan.follow_up_hints),
        "use_working": plan.use_working,
        "use_episodic": plan.use_episodic,
        "use_abstraction": plan.use_abstraction,
        "use_persona": plan.use_persona,
        "use_semantic": plan.use_semantic,
        "use_graph": plan.use_graph,
    }


def _answer_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "answer_text": {"type": "string"},
            "confidence": {"type": "number"},
            "selected_evidence_indices": {"type": "array", "items": {"type": "integer"}},
            "citations": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["answer_text", "confidence", "selected_evidence_indices", "citations", "notes"],
        "additionalProperties": True,
    }


def _trace_enabled() -> bool:
    return os.getenv("ADAMEM_TRACE_STEPS", "").strip().lower() in {"1", "true", "yes", "on"}


def _trace(message: str) -> None:
    if _trace_enabled():
        print(message, flush=True)


def _truncate(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 3] + "..."
