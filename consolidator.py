from __future__ import annotations

import json
from typing import Any, Dict, List

from .llm_modules import StructuredLLMRouter
from .schemas import ConsolidationResult, Episode, GraphMemoryUpdate, PersonaAspect, WorkingMemoryItem, new_id


class SimpleConsolidator:
    """LLM-driven memory evolution consolidator."""

    def __init__(self, llm_router: StructuredLLMRouter):
        self.llm_router = llm_router

    def consolidate(self, segment: List[WorkingMemoryItem], *, user_id: str, participant_id: str) -> ConsolidationResult:
        if not segment:
            return ConsolidationResult()

        compact_segment = [self._compact_turn(item) for item in segment]
        episodes_payload = self.llm_router.generate(
            "consolidator",
            schema=_episode_schema(),
            prompt=self._build_episode_prompt(segment=compact_segment, user_id=user_id, participant_id=participant_id),
        )
        episodes = [
            self._build_episode(item, user_id=user_id, participant_id=participant_id, segment=segment)
            for item in episodes_payload.get("episodes", [])
            if str(item.get("action") or "IGNORE").upper() != "IGNORE"
        ]

        persona_payload = self.llm_router.generate(
            "consolidator",
            schema=_persona_schema(),
            prompt=self._build_persona_prompt(
                segment=compact_segment,
                user_id=user_id,
                participant_id=participant_id,
                episodes=episodes,
            ),
        )
        persona_updates = [
            self._build_persona(item, user_id=user_id, participant_id=participant_id, episode_ids=[ep.episode_id for ep in episodes])
            for item in persona_payload.get("persona_updates", [])
            if str(item.get("action") or "IGNORE").upper() != "IGNORE"
        ]

        graph_updates = []
        graph_payload = self.llm_router.generate(
            "consolidator",
            schema=_graph_schema(),
            prompt=self._build_graph_prompt(
                segment=compact_segment,
                user_id=user_id,
                participant_id=participant_id,
                episodes=episodes,
                personas=persona_updates,
            ),
        ).get("graph_update")
        if isinstance(graph_payload, dict):
            graph_updates.append(self._build_graph_update(graph_payload, participant_id=participant_id, segment=segment, episodes=episodes, personas=persona_updates))
        return ConsolidationResult(
            episodes=self._dedupe_episodes(episodes),
            persona_updates=persona_updates,
            graph_updates=graph_updates,
        )

    def _build_episode_prompt(self, *, segment: List[Dict[str, Any]], user_id: str, participant_id: str) -> str:
        return (
            "Consolidate working memory into AdaMem episodic updates.\n"
            "Return JSON only.\n"
            f"user_id={user_id}\n"
            f"participant_id={participant_id}\n"
            f"segment={json.dumps(segment, ensure_ascii=False)}\n"
            "Generate only episodic updates.\n"
            "Required top-level shape: {\"episodes\": [...]}.\n"
            "Keep each episode minimal and compact.\n"
            "Each episode should contain only these fields when available:\n"
            "- action\n"
            "- title\n"
            "- summary\n"
            "- event_type\n"
            "- topics\n"
            "- facts\n"
            "- preferences\n"
            "- participants\n"
            "Rules:\n"
            "- Prefer 0 to 2 episodes total for this segment.\n"
            "- Ignore chit-chat with no retrievable memory value.\n"
            "- Use action IGNORE instead of creating weak memories.\n"
            "- Do not include extra explanations outside JSON.\n"
        )

    def _build_persona_prompt(
        self,
        *,
        segment: List[Dict[str, Any]],
        user_id: str,
        participant_id: str,
        episodes: List[Episode],
    ) -> str:
        signal_summary = self._persona_signal_summary(segment)
        episode_summary = [
            {
                "episode_id": item.episode_id,
                "title": item.title,
                "summary": item.summary,
                "topics": item.topics,
                "facts": item.facts[:3],
                "preferences": item.preferences[:3],
                "attributes": item.attributes[:3],
            }
            for item in episodes
        ]
        return (
            "Consolidate working memory into AdaMem persona updates.\n"
            "Return JSON only.\n"
            f"user_id={user_id}\n"
            f"participant_id={participant_id}\n"
            f"segment={json.dumps(segment, ensure_ascii=False)}\n"
            f"episodes={json.dumps(episode_summary, ensure_ascii=False)}\n"
            f"persona_signal_summary={json.dumps(signal_summary, ensure_ascii=False)}\n"
            "Generate only persona_updates.\n"
            "Persona rules:\n"
            "- Emit persona updates only for stable or repeated preferences or traits, not one-off events.\n"
            "- Use candidate status when the signal is suggestive but not yet stable.\n"
            "- Use active status only when the preference or trait is clearly stable.\n"
            "- Each item must include action ADD, UPDATE, or IGNORE.\n"
        )

    def _build_graph_prompt(
        self,
        *,
        segment: List[Dict[str, Any]],
        user_id: str,
        participant_id: str,
        episodes: List[Episode],
        personas: List[PersonaAspect],
    ) -> str:
        episode_nodes = [
            {"episode_id": item.episode_id, "title": item.title, "topics": item.topics}
            for item in episodes
        ]
        persona_nodes = [
            {"persona_id": item.persona_id, "aspect": item.aspect, "canonical_value": item.canonical_value, "status": item.status}
            for item in personas
        ]
        return (
            "Consolidate working memory into AdaMem graph update intents.\n"
            "Return JSON only.\n"
            f"user_id={user_id}\n"
            f"participant_id={participant_id}\n"
            f"segment={json.dumps(segment, ensure_ascii=False)}\n"
            f"episodes={json.dumps(episode_nodes, ensure_ascii=False)}\n"
            f"personas={json.dumps(persona_nodes, ensure_ascii=False)}\n"
            "Generate only graph_update.\n"
            "Graph rules:\n"
            "- Connect participant to newly created episodes and persona aspects when useful.\n"
            "- Keep the graph intent compact and grounded in the segment.\n"
            "- If no useful graph intent exists, return graph_update as null.\n"
        )

    def _compact_turn(self, item: WorkingMemoryItem) -> Dict[str, Any]:
        normalized = item.normalized_turn
        payload: Dict[str, Any] = {
            "turn_id": item.turn_id,
            "role": item.role,
            "utterance": _truncate(item.utterance, 180),
            "summary": _truncate(normalized.summary, 140),
        }
        if normalized.topics:
            payload["topics"] = normalized.topics[:4]
        if normalized.facts:
            payload["facts"] = normalized.facts[:3]
        if normalized.attributes:
            payload["attributes"] = normalized.attributes[:3]
        if normalized.preferences:
            payload["preferences"] = normalized.preferences[:3]
        if normalized.persona_signals:
            payload["persona_signals"] = normalized.persona_signals[:4]
        if normalized.stability_signals:
            payload["stability_signals"] = normalized.stability_signals[:4]
        if normalized.mentions:
            payload["mentions"] = normalized.mentions[:4]
        if normalized.absolute_time:
            payload["absolute_time"] = normalized.absolute_time
        if normalized.temporal_anchor and (
            normalized.temporal_anchor.get("type")
            or normalized.temporal_anchor.get("resolved_to")
            or normalized.temporal_anchor.get("raw")
        ):
            payload["temporal_anchor"] = normalized.temporal_anchor
        if normalized.attitude:
            payload["attitude"] = normalized.attitude
        if normalized.reason:
            payload["reason"] = normalized.reason
        return payload

    def _build_episode(
        self,
        item: Dict[str, Any],
        *,
        user_id: str,
        participant_id: str,
        segment: List[WorkingMemoryItem],
    ) -> Episode:
        turn_ids = [turn.turn_id for turn in segment]
        supporting_messages = [turn.utterance for turn in segment[:6]]
        topics = [str(topic) for topic in item.get("topics", []) if topic]
        facts = _coerce_fact_entries(item.get("facts") or [])
        attributes = _coerce_attribute_entries(item.get("attributes") or [])
        preferences = _coerce_preference_entries(item.get("preferences") or [])
        abstraction_kind = str(item.get("abstraction_kind") or "event")
        canonical_key = str(item.get("canonical_key") or self._canonical_key(participant_id, abstraction_kind, item))
        return Episode(
            episode_id=str(item.get("episode_id") or new_id("ep")),
            user_id=user_id,
            participant_id=participant_id,
            title=str(item.get("title") or f"{participant_id}_{abstraction_kind}"),
            summary=str(item.get("summary") or " ".join(supporting_messages[:2])),
            event_type=str(item.get("event_type") or abstraction_kind),
            topics=topics,
            facts=facts,
            attributes=attributes,
            preferences=preferences,
            participants=[participant_id] + [str(p) for p in item.get("participants", []) if p and p != participant_id],
            attitude=_none_if_empty(item.get("attitude")),
            reason=_none_if_empty(item.get("reason")),
            event_time_start=_none_if_empty(item.get("event_time_start")),
            event_time_end=_none_if_empty(item.get("event_time_end")),
            temporal_anchor=dict(item.get("temporal_anchor") or {"type": None, "raw": [], "resolved_to": None, "confidence": 0.0}),
            source_message_count=len(turn_ids),
            source_turn_ids=turn_ids,
            supporting_messages=supporting_messages,
            abstraction_kind=abstraction_kind,
            canonical_key=canonical_key,
            observation_count=max(1, int(item.get("observation_count", len(turn_ids)) or len(turn_ids))),
            provenance={
                "source": "llm_consolidator",
                "action": str(item.get("action") or "ADD"),
                "target_key": item.get("target_key"),
                "update_scope": str(item.get("update_scope") or abstraction_kind),
            },
            confidence=float(item.get("confidence", 0.8) or 0.8),
        )

    def _build_persona(
        self,
        item: Dict[str, Any],
        *,
        user_id: str,
        participant_id: str,
        episode_ids: List[str],
    ) -> PersonaAspect:
        evidence_ids = [str(turn_id) for turn_id in item.get("evidence_ids", []) if turn_id]
        observation_count = max(1, int(item.get("observation_count", len(evidence_ids) or 1) or 1))
        stability = float(item.get("stability", 0.75) or 0.75)
        status = str(item.get("status") or "candidate")
        if status == "active" and (observation_count < 2 or stability < 0.7):
            status = "candidate"
        if status != "active" and observation_count >= 2 and stability >= 0.8:
            status = "active"
        return PersonaAspect(
            persona_id=str(item.get("persona_id") or new_id("persona")),
            user_id=user_id,
            participant_id=participant_id,
            aspect=str(item.get("aspect") or "preference"),
            value=str(item.get("value") or ""),
            canonical_value=str(item.get("canonical_value") or item.get("value") or ""),
            source_episode_ids=list(episode_ids),
            evidence_ids=evidence_ids,
            evidence_summary=str(item.get("evidence_summary") or ""),
            stability=stability,
            confidence=float(item.get("confidence", 0.75) or 0.75),
            status=status,
            observation_count=observation_count,
            contradictory_evidence_ids=[str(item_id) for item_id in item.get("contradictory_evidence_ids", []) if item_id],
        )

    def _persona_signal_summary(self, segment: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        grouped: Dict[tuple[str, str], Dict[str, Any]] = {}
        for turn in segment:
            preferences = [item for item in turn.get("preferences", []) if isinstance(item, dict)]
            persona_signals = [item for item in turn.get("persona_signals", []) if isinstance(item, dict)]
            stability_signals = [item for item in turn.get("stability_signals", []) if isinstance(item, dict)]
            for preference in preferences:
                aspect = str(preference.get("aspect") or "preference")
                canonical_value = str(preference.get("canonical_value") or preference.get("value") or "").strip()
                if not canonical_value:
                    continue
                key = (aspect, canonical_value.lower())
                bucket = grouped.setdefault(
                    key,
                    {
                        "aspect": aspect,
                        "canonical_value": canonical_value,
                        "preference_mentions": 0,
                        "persona_signal_count": 0,
                        "stability_signal_count": 0,
                        "avg_signal_confidence": 0.0,
                        "suggested_status": "candidate",
                    },
                )
                bucket["preference_mentions"] += 1
                signal_confidences = []
                for signal in persona_signals:
                    signal_aspect = str(signal.get("aspect") or aspect)
                    signal_value = str(signal.get("value") or canonical_value).strip().lower()
                    if signal_aspect == aspect and (not signal_value or signal_value == canonical_value.lower()):
                        bucket["persona_signal_count"] += 1
                        signal_confidences.append(float(signal.get("confidence") or 0.0))
                for signal in stability_signals:
                    signal_aspect = str(signal.get("aspect") or aspect)
                    if signal_aspect == aspect:
                        bucket["stability_signal_count"] += 1
                        signal_confidences.append(float(signal.get("confidence") or 0.0))
                if signal_confidences:
                    previous = float(bucket["avg_signal_confidence"])
                    bucket["avg_signal_confidence"] = round(
                        (previous + sum(signal_confidences) / len(signal_confidences)) / 2.0 if previous else sum(signal_confidences) / len(signal_confidences),
                        3,
                    )

        for bucket in grouped.values():
            if (
                int(bucket["preference_mentions"]) >= 2
                or (int(bucket["persona_signal_count"]) >= 1 and int(bucket["stability_signal_count"]) >= 1)
            ):
                bucket["suggested_status"] = "active"
        return list(grouped.values())

    def _build_graph_update(
        self,
        item: Dict[str, Any],
        *,
        participant_id: str,
        segment: List[WorkingMemoryItem],
        episodes: List[Episode],
        personas: List[PersonaAspect],
    ) -> GraphMemoryUpdate:
        nodes = list(item.get("nodes") or [])
        edges = list(item.get("edges") or [])
        if not nodes:
            nodes = [{"id": participant_id, "type": "Participant", "name": participant_id}]
            nodes.extend({"id": episode.episode_id, "type": "Event", "name": episode.title} for episode in episodes)
            nodes.extend({"id": persona.persona_id, "type": "PersonaAspect", "aspect": persona.aspect} for persona in personas)
        if not edges:
            for episode in episodes:
                edges.append({"source": participant_id, "target": episode.episode_id, "type": "RELATED_TO_PARTICIPANT"})
            for persona in personas:
                edges.append({"source": participant_id, "target": persona.persona_id, "type": "HAS_PERSONA_ASPECT"})
        return GraphMemoryUpdate(
            participant_id=participant_id,
            episode_id=episodes[0].episode_id if episodes else new_id("ep"),
            nodes=nodes,
            edges=edges,
            provenance={
                "source": "llm_consolidator",
                "turn_ids": [turn.turn_id for turn in segment],
                "expansion_reason": item.get("expansion_reason", "memory_evolution"),
            },
        )

    def _canonical_key(self, participant_id: str, abstraction_kind: str, item: Dict[str, Any]) -> str:
        anchor = str(item.get("event_type") or item.get("aspect") or item.get("title") or abstraction_kind).strip().lower()
        topics = "_".join(str(topic).strip().lower() for topic in item.get("topics", [])[:2] if topic)
        return ":".join(part for part in [participant_id, abstraction_kind, anchor, topics] if part)

    def _dedupe_episodes(self, episodes: List[Episode]) -> List[Episode]:
        seen = set()
        result: List[Episode] = []
        for episode in episodes:
            marker = (episode.abstraction_kind, episode.canonical_key)
            if marker in seen:
                continue
            seen.add(marker)
            result.append(episode)
        return result


def _none_if_empty(value: Any) -> Any:
    text = str(value).strip() if value is not None else ""
    return text or None


def _truncate(text: str, limit: int) -> str:
    value = str(text)
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _coerce_fact_entries(values: List[Any]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for value in values:
        if isinstance(value, dict):
            text = str(value.get("value") or value.get("text") or "").strip()
            if text:
                result.append({"value": text, **{k: v for k, v in value.items() if k not in {"value", "text"}}})
            continue
        text = str(value).strip()
        if text:
            result.append({"value": text})
    return result


def _coerce_attribute_entries(values: List[Any]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for value in values:
        if isinstance(value, dict):
            text = str(value.get("value") or value.get("text") or "").strip()
            if text:
                result.append({"value": text, **{k: v for k, v in value.items() if k not in {"value", "text"}}})
            continue
        text = str(value).strip()
        if text:
            result.append({"value": text})
    return result


def _coerce_preference_entries(values: List[Any]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for value in values:
        if isinstance(value, dict):
            text = str(value.get("canonical_value") or value.get("value") or value.get("text") or "").strip()
            aspect = str(value.get("aspect") or "preference").strip() or "preference"
            if text:
                result.append(
                    {
                        "aspect": aspect,
                        "value": str(value.get("value") or text),
                        "canonical_value": text,
                        **{k: v for k, v in value.items() if k not in {"aspect", "value", "canonical_value", "text"}},
                    }
                )
            continue
        text = str(value).strip()
        if text:
            result.append({"aspect": "preference", "value": text, "canonical_value": text})
    return result


def _episode_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "episodes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string"},
                        "title": {"type": "string"},
                        "summary": {"type": "string"},
                        "event_type": {"type": "string"},
                        "topics": {"type": "array", "items": {"type": "string"}},
                        "facts": {"type": "array"},
                        "preferences": {"type": "array"},
                        "participants": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["action"],
                    "additionalProperties": True,
                },
            },
        },
        "required": ["episodes"],
        "additionalProperties": True,
    }


def _persona_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "persona_updates": {"type": "array", "items": {"type": "object"}},
        },
        "required": ["persona_updates"],
        "additionalProperties": True,
    }


def _graph_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "graph_update": {"type": ["object", "null"]},
        },
        "required": ["graph_update"],
        "additionalProperties": True,
    }
