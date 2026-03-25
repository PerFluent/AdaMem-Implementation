from __future__ import annotations

from dataclasses import replace
from typing import Dict, Iterable, List

from .schemas import EvidenceItem, RetrievalPlan


class SimpleEvidenceFusion:
    def rank(self, evidence: Iterable[EvidenceItem], plan: RetrievalPlan) -> List[EvidenceItem]:
        weights = plan.fusion_weights
        ranked: List[EvidenceItem] = []
        for item in evidence:
            reasons: List[str] = []
            base_score = float(item.final_score or item.score)
            source_bonus = self._source_bonus(item, weights, reasons)
            participant_bonus = self._participant_bonus(item, plan, weights, reasons)
            graph_bonus = self._graph_bonus(item, plan, reasons)
            temporal_bonus = self._temporal_bonus(item, plan, reasons)
            persona_bonus = self._persona_bonus(item, reasons)
            contradiction_penalty = 0.2 if item.metadata.get("status") == "superseded" else 0.0
            if contradiction_penalty:
                reasons.append("superseded_penalty")

            final_score = base_score + source_bonus + participant_bonus + graph_bonus + temporal_bonus + persona_bonus - contradiction_penalty
            ranked.append(
                EvidenceItem(
                    source=item.source,
                    content=item.content,
                    score=item.score,
                    final_score=final_score,
                    participant_id=item.participant_id,
                    metadata=dict(item.metadata),
                    reasons=reasons,
                )
            )
        return sorted(ranked, key=lambda item: item.final_score, reverse=True)

    def apply_plan_adjustments(self, plan: RetrievalPlan, adjustments: Dict[str, object]) -> RetrievalPlan:
        fusion_weights = dict(plan.fusion_weights)
        fusion_weights.update({str(key): float(value) for key, value in (adjustments.get("fusion_weights") or {}).items()})
        return replace(
            plan,
            use_persona=bool(adjustments.get("use_persona", plan.use_persona)),
            use_graph=bool(adjustments.get("use_graph", plan.use_graph)),
            graph_hops=max(plan.graph_hops, int(adjustments.get("graph_hops", plan.graph_hops) or plan.graph_hops)),
            graph_topk=max(plan.graph_topk, int(adjustments.get("graph_topk", plan.graph_topk) or plan.graph_topk)),
            topk_persona=max(plan.topk_persona, int(adjustments.get("topk_persona", plan.topk_persona) or plan.topk_persona)),
            topk_semantic=max(plan.topk_semantic, int(adjustments.get("topk_semantic", plan.topk_semantic) or plan.topk_semantic)),
            fusion_weights=fusion_weights,
            follow_up_hints=list(dict.fromkeys(plan.follow_up_hints + [str(item) for item in adjustments.get("follow_up_hints", []) if item])),
        )

    def _source_bonus(self, item: EvidenceItem, weights: Dict[str, float], reasons: List[str]) -> float:
        mapping = {
            "graph": ("graph", "graph_evidence"),
            "abstraction": ("abstraction", "abstraction_memory"),
            "persona": ("persona", "persona_evidence"),
            "working": ("recency", "recent_context"),
            "episodic": ("semantic", "episodic_support"),
            "semantic": ("semantic", "semantic_match"),
        }
        weight_key, reason = mapping.get(item.source, ("semantic", "semantic_match"))
        reasons.append(reason)
        return weights.get(weight_key, 0.0) * (0.15 if item.source in {"episodic", "semantic"} else 1.0)

    def _participant_bonus(self, item: EvidenceItem, plan: RetrievalPlan, weights: Dict[str, float], reasons: List[str]) -> float:
        target_pool = list(plan.target_candidates)
        if plan.target_participant and plan.target_participant not in target_pool:
            target_pool.append(plan.target_participant)
        if target_pool and item.participant_id in target_pool:
            reasons.append("participant_match")
            return weights.get("participant", 0.0)
        return 0.0

    def _graph_bonus(self, item: EvidenceItem, plan: RetrievalPlan, reasons: List[str]) -> float:
        if item.source != "graph":
            return 0.0
        propagation_score = float(item.metadata.get("propagation_score", 0.0) or 0.0)
        if item.metadata.get("relation_chain_summary"):
            reasons.append("relation_chain")
            propagation_score += 0.08
        if plan.graph_seed_entities and item.metadata.get("seed_entity") in set(plan.graph_seed_entities):
            reasons.append("seed_entity_match")
            propagation_score += 0.05
        return propagation_score

    def _temporal_bonus(self, item: EvidenceItem, plan: RetrievalPlan, reasons: List[str]) -> float:
        if plan.need_temporal_reasoning and (
            item.metadata.get("event_time_start")
            or item.metadata.get("resolved_to")
            or item.metadata.get("hop_distance")
        ):
            reasons.append("temporal_fit")
            return 0.08
        return 0.0

    def _persona_bonus(self, item: EvidenceItem, reasons: List[str]) -> float:
        if item.source == "persona":
            stability = float(item.metadata.get("stability", 0.0) or 0.0)
            if stability:
                reasons.append("persona_stability")
            return stability * 0.05
        return 0.0
