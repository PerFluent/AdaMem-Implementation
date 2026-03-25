from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from .answering import SimpleAnswerGenerator
from .fusion import SimpleEvidenceFusion
from .llm_modules import StructuredLLMRouter
from .retriever import AdaMemRetriever, AdaMemStore
from .schemas import AnswerResult, ConsolidationResult, EvidenceItem, RetrievalPlan


@dataclass(slots=True)
class ResearchReport:
    raw_evidence: List[EvidenceItem] = field(default_factory=list)
    ranked_evidence: List[EvidenceItem] = field(default_factory=list)
    follow_up_queries: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    rounds_completed: int = 0
    stop_reason: str = "not_started"


@dataclass(slots=True)
class ReflectionDecision:
    should_continue: bool
    reason: str
    missing_signals: List[str] = field(default_factory=list)
    follow_up_queries: List[str] = field(default_factory=list)
    plan_adjustments: dict = field(default_factory=dict)


class MemoryAgent:
    """Owns long-term memory persistence and evolution updates."""

    def __init__(self, store: AdaMemStore):
        self.store = store

    def persist(
        self,
        consolidation: ConsolidationResult,
        *,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> List[str]:
        notes: List[str] = []
        for episode in consolidation.episodes:
            self.store.merge_episode(episode, user_id=user_id, agent_id=agent_id, run_id=run_id)
        if consolidation.episodes:
            notes.append(f"Memory Agent merged {len(consolidation.episodes)} episodic memories.")
            touched_topics = [topic for episode in consolidation.episodes for topic in episode.topics]
            abstractions = self.store.evolve_topic_abstractions(
                user_id=user_id,
                participant_id=consolidation.episodes[0].participant_id,
                touched_topics=touched_topics,
                agent_id=agent_id,
                run_id=run_id,
            )
            if abstractions:
                notes.append(f"Memory Agent evolved {len(abstractions)} abstraction memories.")

        for persona in consolidation.persona_updates:
            self.store.merge_persona(persona, user_id=user_id, agent_id=agent_id, run_id=run_id)
        if consolidation.persona_updates:
            notes.append(f"Memory Agent evolved {len(consolidation.persona_updates)} persona aspects.")

        for graph_update in consolidation.graph_updates:
            self.store.add_graph_update(graph_update)
        if consolidation.graph_updates:
            notes.append(f"Memory Agent synced {len(consolidation.graph_updates)} graph updates.")

        return notes


class ResearchAgent:
    """Runs iterative retrieval and LLM reflection over memory evidence."""

    def __init__(
        self,
        retriever: AdaMemRetriever,
        fusion: SimpleEvidenceFusion,
        llm_router: StructuredLLMRouter,
        *,
        max_rounds: int = 3,
        max_follow_ups_per_round: int = 2,
    ):
        self.retriever = retriever
        self.fusion = fusion
        self.llm_router = llm_router
        self.max_rounds = max_rounds
        self.max_follow_ups_per_round = max_follow_ups_per_round

    def investigate(
        self,
        query: str,
        *,
        plan: RetrievalPlan,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> ResearchReport:
        notes: List[str] = []
        collected: List[EvidenceItem] = []
        follow_up_queries: List[str] = []
        pending_queries: List[str] = [query]
        seen_queries = set()
        previous_top_signature: List[str] = []
        rounds_completed = 0
        stop_reason = "max_rounds_reached"
        mutable_plan = plan

        for round_index in range(1, self.max_rounds + 1):
            _trace(f"[Research] round={round_index} pending_queries={pending_queries[: self.max_follow_ups_per_round]}")
            active_queries = []
            for pending in pending_queries:
                marker = pending.strip().lower()
                if not marker or marker in seen_queries:
                    continue
                seen_queries.add(marker)
                active_queries.append(pending)

            if not active_queries:
                stop_reason = "no_new_queries"
                notes.append(f"Research Agent stopped before round {round_index}: no new queries remained.")
                break

            round_raw: List[EvidenceItem] = []
            for active_query in active_queries[: self.max_follow_ups_per_round]:
                _trace(f"[Research] retrieve query={_truncate(active_query, 160)}")
                round_raw.extend(
                    self.retriever.retrieve(
                        active_query,
                        plan=mutable_plan,
                        user_id=user_id,
                        agent_id=agent_id,
                        run_id=run_id,
                    )
                )

            before_count = len(collected)
            collected = self._dedupe(collected + round_raw)
            ranked = self.fusion.rank(collected, mutable_plan)
            _trace(
                "[Research] ranked "
                f"new_raw={len(round_raw)} deduped_total={len(collected)} top_sources={[item.source for item in ranked[:5]]}"
            )
            rounds_completed = round_index
            notes.append(
                f"Research Agent round {round_index} searched {len(active_queries[: self.max_follow_ups_per_round])} queries and now has {len(ranked)} ranked evidence items."
            )

            reflection = self._reflect(
                query,
                mutable_plan,
                ranked,
                before_count=before_count,
                previous_top_signature=previous_top_signature,
            )
            _trace(
                "[Research] reflection "
                f"continue={reflection.should_continue} reason={reflection.reason} "
                f"missing={reflection.missing_signals[:4]} followups={reflection.follow_up_queries[:3]} "
                f"adjustments={reflection.plan_adjustments}"
            )
            previous_top_signature = [self._evidence_signature(item) for item in ranked[:3]]
            follow_up_queries.extend(reflection.follow_up_queries)
            if reflection.plan_adjustments:
                mutable_plan = self.fusion.apply_plan_adjustments(mutable_plan, reflection.plan_adjustments)
                notes.append(f"Research Agent applied plan adjustments: {reflection.plan_adjustments}.")

            if reflection.missing_signals:
                notes.append(
                    f"Research Agent reflection after round {round_index}: missing {', '.join(reflection.missing_signals)}."
                )
            if reflection.follow_up_queries:
                notes.append(
                    f"Research Agent generated follow-up queries after round {round_index}: {', '.join(reflection.follow_up_queries)}."
                )

            if not reflection.should_continue:
                stop_reason = reflection.reason
                notes.append(f"Research Agent stopped after round {round_index}: {reflection.reason}.")
                break

            pending_queries = reflection.follow_up_queries[: self.max_follow_ups_per_round]

        return ResearchReport(
            raw_evidence=collected,
            ranked_evidence=self.fusion.rank(collected, mutable_plan),
            follow_up_queries=follow_up_queries,
            notes=notes,
            rounds_completed=rounds_completed,
            stop_reason=stop_reason,
        )

    def _dedupe(self, evidence: Iterable[EvidenceItem]) -> List[EvidenceItem]:
        result: List[EvidenceItem] = []
        seen = set()
        for item in evidence:
            key = (item.source, item.participant_id, item.content)
            if key in seen:
                continue
            seen.add(key)
            result.append(item)
        return result

    def _reflect(
        self,
        query: str,
        plan: RetrievalPlan,
        ranked_evidence: List[EvidenceItem],
        *,
        before_count: int,
        previous_top_signature: List[str],
    ) -> ReflectionDecision:
        payload = self.llm_router.generate(
            "research",
            schema=_reflection_schema(),
            prompt=self._build_reflection_prompt(
                query=query,
                plan=plan,
                ranked_evidence=ranked_evidence,
                before_count=before_count,
                previous_top_signature=previous_top_signature,
            ),
        )
        return ReflectionDecision(
            should_continue=bool(payload.get("should_continue", False)),
            reason=str(payload.get("stop_reason") or payload.get("reason") or "reflection_complete"),
            missing_signals=[str(item) for item in payload.get("missing_signals", []) if item],
            follow_up_queries=[str(item) for item in payload.get("follow_up_queries", []) if item],
            plan_adjustments=dict(payload.get("plan_adjustments") or {}),
        )

    def _build_reflection_prompt(
        self,
        *,
        query: str,
        plan: RetrievalPlan,
        ranked_evidence: List[EvidenceItem],
        before_count: int,
        previous_top_signature: List[str],
    ) -> str:
        top_evidence = [
            {
                "source": item.source,
                "content": item.content,
                "final_score": item.final_score,
                "participant_id": item.participant_id,
                "metadata": item.metadata,
            }
            for item in ranked_evidence[:5]
        ]
        return (
            "Reflect on whether AdaMem retrieval should continue.\n"
            "Return JSON only.\n"
            f"query={query}\n"
            f"plan={json.dumps(_plan_dict(plan), ensure_ascii=False)}\n"
            f"ranked_evidence={json.dumps(top_evidence, ensure_ascii=False)}\n"
            f"before_count={before_count}\n"
            f"previous_top_signature={json.dumps(previous_top_signature, ensure_ascii=False)}\n"
            "Decide if more evidence is needed, what is missing, and whether plan adjustments are necessary.\n"
            "Guidelines:\n"
            "- Stop if the top evidence already answers the query clearly.\n"
            "- Continue only when important evidence types are missing.\n"
            "- missing_signals should name missing evidence like time_anchor, causal_link, stable_preference, direct_event, participant_match.\n"
            "- follow_up_queries should be short, focused rewrites that target the missing signals.\n"
            "- plan_adjustments should be small and concrete, such as increasing graph_hops, enabling persona, or reweighting fusion.\n"
            "- Do not continue just because evidence volume is low; continue only if answerability is low.\n"
        )

    def _evidence_signature(self, item: EvidenceItem) -> str:
        return f"{item.source}:{item.participant_id}:{item.content[:80]}"


class WorkingAgent:
    """Synthesizes and validates the final grounded answer."""

    def __init__(self, answer_generator: SimpleAnswerGenerator):
        self.answer_generator = answer_generator

    def respond(
        self,
        query: str,
        *,
        plan: RetrievalPlan,
        research_report: ResearchReport,
    ) -> AnswerResult:
        _trace(
            "[Working] generate "
            f"query={_truncate(query, 160)} ranked_evidence={len(research_report.ranked_evidence)}"
        )
        result = self.answer_generator.generate(query, research_report.ranked_evidence, plan)
        self._validate_citations(result, research_report.ranked_evidence)
        notes = list(research_report.notes)
        if research_report.follow_up_queries:
            notes.append(f"Working Agent considered follow-ups: {', '.join(research_report.follow_up_queries[:2])}.")
        notes.append(f"Working Agent synthesized the final answer from {len(result.used_evidence)} evidence items.")
        notes.append("Working Agent validated answer citations against retrieved evidence.")
        return AnswerResult(
            answer_text=result.answer_text,
            confidence=result.confidence,
            used_evidence=result.used_evidence,
            notes=notes + list(result.notes),
            citations=list(result.citations),
        )

    def _validate_citations(self, result: AnswerResult, ranked_evidence: List[EvidenceItem]) -> None:
        if not result.citations:
            raise ValueError("Grounded answer generation requires at least one citation.")
        if not result.used_evidence:
            raise ValueError("Grounded answer generation requires selected evidence.")
        if len(result.citations) < len(result.used_evidence):
            raise ValueError("Grounded answer generation requires at least one citation per selected evidence item.")
        for citation in result.citations:
            if not any(f"#{index}" in citation for index, _ in enumerate(ranked_evidence[: len(ranked_evidence)])):
                raise ValueError(f"Answer citation '{citation}' does not map to retrieved evidence indices.")
            if citation not in result.answer_text:
                raise ValueError(f"Answer citation '{citation}' is missing from the final answer text.")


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
        "use_graph": plan.use_graph,
        "graph_hops": plan.graph_hops,
        "fusion_weights": dict(plan.fusion_weights),
    }


def _reflection_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "should_continue": {"type": "boolean"},
            "stop_reason": {"type": "string"},
            "missing_signals": {"type": "array", "items": {"type": "string"}},
            "follow_up_queries": {"type": "array", "items": {"type": "string"}},
            "plan_adjustments": {"type": "object"},
        },
        "required": ["should_continue", "stop_reason", "missing_signals", "follow_up_queries", "plan_adjustments"],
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
