from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


@dataclass(slots=True)
class NormalizedTurn:
    turn_id: str
    session_id: str
    user_id: str
    participant_id: str
    role: str
    utterance: str
    canonical_utterance: str
    summary: str
    topics: List[str] = field(default_factory=list)
    facts: List[Dict[str, Any]] = field(default_factory=list)
    attributes: List[Dict[str, Any]] = field(default_factory=list)
    preferences: List[Dict[str, Any]] = field(default_factory=list)
    persona_signals: List[Dict[str, Any]] = field(default_factory=list)
    stability_signals: List[Dict[str, Any]] = field(default_factory=list)
    topic_snapshots: List[Dict[str, Any]] = field(default_factory=list)
    time_expressions: List[str] = field(default_factory=list)
    absolute_time: Optional[str] = None
    temporal_anchor: Dict[str, Any] = field(default_factory=dict)
    attitude: Optional[str] = None
    reason: Optional[str] = None
    speaker_name: Optional[str] = None
    target_entities: List[Dict[str, Any]] = field(default_factory=list)
    intent_signals: List[str] = field(default_factory=list)
    conversation_phase: Optional[str] = None
    provenance: Dict[str, Any] = field(default_factory=dict)
    source_ts: str = field(default_factory=utc_now_iso)
    mentions: List[str] = field(default_factory=list)
    raw_message: Dict[str, Any] = field(default_factory=dict)

    def to_working_item(self) -> "WorkingMemoryItem":
        return WorkingMemoryItem(
            turn_id=self.turn_id,
            participant_id=self.participant_id,
            role=self.role,
            utterance=self.utterance,
            normalized_turn=self,
            source_ts=self.source_ts,
        )


@dataclass(slots=True)
class WorkingMemoryItem:
    turn_id: str
    participant_id: str
    role: str
    utterance: str
    normalized_turn: NormalizedTurn
    source_ts: str


@dataclass(slots=True)
class Episode:
    episode_id: str
    user_id: str
    participant_id: str
    title: str
    summary: str
    event_type: str
    topics: List[str]
    facts: List[Dict[str, Any]]
    attributes: List[Dict[str, Any]]
    preferences: List[Dict[str, Any]]
    participants: List[str]
    attitude: Optional[str]
    reason: Optional[str]
    event_time_start: Optional[str]
    event_time_end: Optional[str]
    temporal_anchor: Dict[str, Any]
    source_message_count: int
    source_turn_ids: List[str]
    supporting_messages: List[str] = field(default_factory=list)
    abstraction_kind: str = "event"
    canonical_key: str = ""
    observation_count: int = 1
    last_seen_at: str = field(default_factory=utc_now_iso)
    provenance: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.8
    created_at: str = field(default_factory=utc_now_iso)

    def to_memory_text(self) -> str:
        facts_text = "; ".join(
            fact.get("value", fact.get("text", "")).strip()
            for fact in self.facts
            if fact.get("value", fact.get("text", "")).strip()
        )
        preference_text = "; ".join(
            pref.get("canonical_value", pref.get("value", "")).strip()
            for pref in self.preferences
            if pref.get("canonical_value", pref.get("value", "")).strip()
        )
        parts = [self.title.strip(), self.summary.strip(), preference_text, facts_text]
        return ". ".join(part for part in parts if part)

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "memory_layer": "episodic",
            "participant_id": self.participant_id,
            "title": self.title,
            "event_type": self.event_type,
            "topics": self.topics,
            "attributes": self.attributes,
            "preferences": self.preferences,
            "participants": self.participants,
            "attitude": self.attitude,
            "reason": self.reason,
            "event_time_start": self.event_time_start,
            "event_time_end": self.event_time_end,
            "temporal_anchor": self.temporal_anchor,
            "source_message_count": self.source_message_count,
            "source_turn_ids": self.source_turn_ids,
            "supporting_messages": self.supporting_messages,
            "abstraction_kind": self.abstraction_kind,
            "canonical_key": self.canonical_key,
            "observation_count": self.observation_count,
            "last_seen_at": self.last_seen_at,
            "provenance": self.provenance,
            "confidence": self.confidence,
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class PersonaAspect:
    persona_id: str
    user_id: str
    participant_id: str
    aspect: str
    value: str
    canonical_value: str
    source_episode_ids: List[str]
    evidence_ids: List[str]
    evidence_summary: str
    stability: float = 0.8
    confidence: float = 0.8
    status: str = "active"
    observation_count: int = 1
    first_seen_at: str = field(default_factory=utc_now_iso)
    contradictory_evidence_ids: List[str] = field(default_factory=list)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_memory_text(self) -> str:
        return f"{self.participant_id} {self.aspect}: {self.canonical_value}"

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "memory_layer": "persona",
            "participant_id": self.participant_id,
            "aspect": self.aspect,
            "value": self.value,
            "canonical_value": self.canonical_value,
            "source_episode_ids": self.source_episode_ids,
            "stability": self.stability,
            "confidence": self.confidence,
            "evidence_ids": self.evidence_ids,
            "evidence_summary": self.evidence_summary,
            "status": self.status,
            "observation_count": self.observation_count,
            "first_seen_at": self.first_seen_at,
            "contradictory_evidence_ids": self.contradictory_evidence_ids,
            "updated_at": self.updated_at,
        }


@dataclass(slots=True)
class AbstractionMemory:
    abstraction_id: str
    user_id: str
    participant_id: str
    cluster_key: str
    title: str
    summary: str
    topics: List[str]
    source_episode_ids: List[str]
    representative_texts: List[str] = field(default_factory=list)
    supporting_fact_count: int = 0
    confidence: float = 0.8
    updated_at: str = field(default_factory=utc_now_iso)
    created_at: str = field(default_factory=utc_now_iso)

    def to_memory_text(self) -> str:
        representative = " ".join(self.representative_texts[:2]).strip()
        parts = [self.title.strip(), self.summary.strip(), representative]
        return ". ".join(part for part in parts if part)

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "memory_layer": "abstraction",
            "participant_id": self.participant_id,
            "cluster_key": self.cluster_key,
            "title": self.title,
            "topics": self.topics,
            "source_episode_ids": self.source_episode_ids,
            "representative_texts": self.representative_texts,
            "supporting_fact_count": self.supporting_fact_count,
            "confidence": self.confidence,
            "updated_at": self.updated_at,
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class GraphMemoryUpdate:
    participant_id: str
    episode_id: str
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    edges: List[Dict[str, Any]] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ParticipantResolution:
    resolved_participant: Optional[str]
    candidates: List[str] = field(default_factory=list)
    is_ambiguous: bool = False
    confidence: float = 0.0
    reason: Optional[str] = None
    resolution_mode: str = "unknown"
    pronoun_type: Optional[str] = None
    target_conflicts: List[str] = field(default_factory=list)


@dataclass(slots=True)
class RetrievalPlan:
    target_participant: Optional[str]
    query_type: str
    use_working: bool
    use_episodic: bool
    use_persona: bool
    use_semantic: bool
    use_graph: bool
    use_abstraction: bool
    target_candidates: List[str] = field(default_factory=list)
    is_ambiguous: bool = False
    prefer_recent: bool = False
    prefer_persona: bool = False
    need_temporal_reasoning: bool = False
    need_graph_expansion: bool = False
    graph_hops: int = 0
    graph_topk: int = 3
    topk_working: int = 5
    topk_episodic: int = 5
    topk_abstraction: int = 5
    topk_persona: int = 5
    topk_semantic: int = 5
    fusion_weights: Dict[str, float] = field(default_factory=dict)
    query_intent: str = "unknown"
    reasoning_focus: List[str] = field(default_factory=list)
    required_evidence_types: List[str] = field(default_factory=list)
    graph_seed_entities: List[str] = field(default_factory=list)
    follow_up_hints: List[str] = field(default_factory=list)


@dataclass(slots=True)
class EvidenceItem:
    source: Literal["working", "episodic", "abstraction", "persona", "semantic", "graph"]
    content: str
    score: float
    final_score: float = 0.0
    participant_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)


@dataclass(slots=True)
class ConsolidationResult:
    episodes: List[Episode] = field(default_factory=list)
    persona_updates: List[PersonaAspect] = field(default_factory=list)
    graph_updates: List[GraphMemoryUpdate] = field(default_factory=list)


@dataclass(slots=True)
class MemoryIngestResult:
    normalized_turn: NormalizedTurn
    consolidation: Optional[ConsolidationResult] = None


@dataclass(slots=True)
class AnswerResult:
    answer_text: str
    confidence: float
    used_evidence: List[EvidenceItem] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
