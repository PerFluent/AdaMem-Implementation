from __future__ import annotations

import json
from typing import Iterable, Optional

from .llm_modules import StructuredLLMRouter
from .schemas import ParticipantResolution, RetrievalPlan


class LLMRetrievalPlanner:
    def __init__(self, llm_router: StructuredLLMRouter):
        self.llm_router = llm_router

    def build(
        self,
        query: str,
        *,
        resolution: ParticipantResolution,
        known_participants: Iterable[str],
        recent_turns: Iterable[dict] = (),
    ) -> RetrievalPlan:
        payload = self.llm_router.generate(
            "planner",
            schema=_planner_schema(),
            prompt=self._build_prompt(
                query=query,
                resolution=resolution,
                known_participants=known_participants,
                recent_turns=list(recent_turns),
            ),
        )
        return RetrievalPlan(
            target_participant=_none_if_empty(payload.get("target_participant")),
            target_candidates=[item for item in payload.get("target_candidates", []) if item],
            is_ambiguous=bool(payload.get("is_ambiguous", resolution.is_ambiguous)),
            query_type=str(payload.get("query_type") or "factual"),
            use_working=bool(payload.get("use_working", False)),
            use_episodic=bool(payload.get("use_episodic", True)),
            use_abstraction=bool(payload.get("use_abstraction", False)),
            use_persona=bool(payload.get("use_persona", False)),
            use_semantic=bool(payload.get("use_semantic", True)),
            use_graph=bool(payload.get("use_graph", False)),
            prefer_recent=bool(payload.get("prefer_recent", False)),
            prefer_persona=bool(payload.get("prefer_persona", False)),
            need_temporal_reasoning=bool(payload.get("need_temporal_reasoning", False)),
            need_graph_expansion=bool(payload.get("need_graph_expansion", False)),
            graph_hops=max(0, int(payload.get("graph_hops", 0) or 0)),
            graph_topk=max(1, int(payload.get("graph_topk", 3) or 3)),
            topk_working=max(1, int(payload.get("topk_working", 5) or 5)),
            topk_episodic=max(1, int(payload.get("topk_episodic", 5) or 5)),
            topk_abstraction=max(1, int(payload.get("topk_abstraction", 5) or 5)),
            topk_persona=max(1, int(payload.get("topk_persona", 5) or 5)),
            topk_semantic=max(1, int(payload.get("topk_semantic", 5) or 5)),
            fusion_weights={str(key): float(value) for key, value in (payload.get("fusion_weights") or {}).items()},
            query_intent=str(payload.get("query_intent") or payload.get("query_type") or "unknown"),
            reasoning_focus=[str(item) for item in payload.get("reasoning_focus", []) if item],
            required_evidence_types=[str(item) for item in payload.get("required_evidence_types", []) if item],
            graph_seed_entities=[str(item) for item in payload.get("graph_seed_entities", []) if item],
            follow_up_hints=[str(item) for item in payload.get("follow_up_hints", []) if item],
        )

    def _build_prompt(
        self,
        *,
        query: str,
        resolution: ParticipantResolution,
        known_participants: Iterable[str],
        recent_turns: Iterable[dict],
    ) -> str:
        return (
            "Build a RetrievalPlan for AdaMem.\n"
            "Choose the best memory sources, reasoning strategy, evidence requirements, and target participants.\n"
            "Return JSON only.\n"
            f"query={query}\n"
            f"known_participants={json.dumps(list(known_participants), ensure_ascii=False)}\n"
            f"participant_resolution={json.dumps(_resolution_dict(resolution), ensure_ascii=False)}\n"
            f"recent_turns={json.dumps(list(recent_turns)[:8], ensure_ascii=False)}\n"
            "Planning rules:\n"
            "- preference, personality, value, habit, and favorite questions usually need persona plus episodic support.\n"
            "- event, memory, plan, change, and experience questions usually need episodic memory.\n"
            "- summary or pattern questions usually need episodic plus abstraction memory.\n"
            "- temporal, causal, before/after, chain-of-events, or relationship questions should consider graph expansion.\n"
            "- recent context questions should keep use_working=true.\n"
            "- use_semantic is helpful when the exact phrasing may differ from stored memory text.\n"
            "- If the target is ambiguous, preserve ordered candidates and set is_ambiguous=true.\n"
            "- graph_seed_entities should include participants, mentioned entities, places, organizations, events, or time anchors when useful.\n"
            "- reasoning_focus should contain short labels such as persona, episodic, temporal, causal, summary, graph, recent_context.\n"
            "- required_evidence_types should name the kinds of evidence needed, such as preference, event, time_anchor, causal_link, summary_pattern.\n"
            "- follow_up_hints should be short suggestions for a second retrieval pass if the first pass is weak.\n"
        )


def _resolution_dict(resolution: ParticipantResolution) -> dict:
    return {
        "resolved_participant": resolution.resolved_participant,
        "candidates": list(resolution.candidates),
        "is_ambiguous": resolution.is_ambiguous,
        "confidence": resolution.confidence,
        "reason": resolution.reason,
        "resolution_mode": resolution.resolution_mode,
        "pronoun_type": resolution.pronoun_type,
        "target_conflicts": list(resolution.target_conflicts),
    }


def _none_if_empty(value: Optional[object]) -> Optional[str]:
    text = str(value).strip() if value is not None else ""
    return text or None


def _planner_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "target_participant": {"type": ["string", "null"]},
            "target_candidates": {"type": "array", "items": {"type": "string"}},
            "is_ambiguous": {"type": "boolean"},
            "query_type": {"type": "string"},
            "query_intent": {"type": "string"},
            "use_working": {"type": "boolean"},
            "use_episodic": {"type": "boolean"},
            "use_abstraction": {"type": "boolean"},
            "use_persona": {"type": "boolean"},
            "use_semantic": {"type": "boolean"},
            "use_graph": {"type": "boolean"},
            "prefer_recent": {"type": "boolean"},
            "prefer_persona": {"type": "boolean"},
            "need_temporal_reasoning": {"type": "boolean"},
            "need_graph_expansion": {"type": "boolean"},
            "graph_hops": {"type": "integer"},
            "graph_topk": {"type": "integer"},
            "topk_working": {"type": "integer"},
            "topk_episodic": {"type": "integer"},
            "topk_abstraction": {"type": "integer"},
            "topk_persona": {"type": "integer"},
            "topk_semantic": {"type": "integer"},
            "fusion_weights": {"type": "object"},
            "reasoning_focus": {"type": "array", "items": {"type": "string"}},
            "required_evidence_types": {"type": "array", "items": {"type": "string"}},
            "graph_seed_entities": {"type": "array", "items": {"type": "string"}},
            "follow_up_hints": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "query_type",
            "use_working",
            "use_episodic",
            "use_abstraction",
            "use_persona",
            "use_semantic",
            "use_graph",
            "fusion_weights",
            "reasoning_focus",
            "required_evidence_types",
            "graph_seed_entities",
            "follow_up_hints",
        ],
        "additionalProperties": True,
    }
