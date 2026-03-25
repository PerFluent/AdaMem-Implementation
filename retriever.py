from __future__ import annotations

from datetime import datetime
from math import sqrt
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .graphiti_backend import GraphitiMemoryBackend
from .semantic_backend import Mem0EmbeddingAdapter, SemanticToolkit
from .schemas import AbstractionMemory, Episode, EvidenceItem, PersonaAspect, RetrievalPlan, utc_now_iso
from .working_memory import InMemoryWorkingMemory


class AdaMemStore:
    def __init__(
        self,
        mem0_memory: Any,
        graph_backend: Optional[GraphitiMemoryBackend] = None,
        semantic_toolkit: Optional[SemanticToolkit] = None,
    ):
        self.mem0 = mem0_memory
        self.graph_backend = graph_backend
        self.semantic_toolkit = semantic_toolkit
        self.embedding_adapter = Mem0EmbeddingAdapter(mem0_memory, semantic_toolkit)

    def add_episode(self, episode: Episode, *, user_id: str, agent_id: Optional[str] = None, run_id: Optional[str] = None) -> Dict[str, Any]:
        return self.mem0.add(
            episode.to_memory_text(),
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            metadata=episode.to_metadata(),
            infer=False,
        )

    def get_episode_candidates(
        self,
        *,
        user_id: str,
        participant_id: str,
        canonical_key: str,
        abstraction_kind: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        result = self.mem0.get_all(
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            filters={
                "memory_layer": "episodic",
                "participant_id": participant_id,
                "canonical_key": canonical_key,
                "abstraction_kind": abstraction_kind,
            },
            limit=limit,
        )
        candidates = result.get("results", [])
        return sorted(candidates, key=self._memory_updated_sort_key, reverse=True)

    def merge_episode(
        self,
        episode: Episode,
        *,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        candidates = self.get_episode_candidates(
            user_id=user_id,
            participant_id=episode.participant_id,
            canonical_key=episode.canonical_key,
            abstraction_kind=episode.abstraction_kind,
            agent_id=agent_id,
            run_id=run_id,
        )
        if not candidates:
            return self.add_episode(episode, user_id=user_id, agent_id=agent_id, run_id=run_id)

        latest = candidates[0]
        latest_metadata = latest.get("metadata", {}) or {}
        latest_memory_id = latest.get("id")
        merged = self._merge_consistent_episode(latest, latest_metadata, episode)
        return self._update_episode(latest_memory_id, merged, user_id=user_id, agent_id=agent_id, run_id=run_id)

    def add_persona(self, persona: PersonaAspect, *, user_id: str, agent_id: Optional[str] = None, run_id: Optional[str] = None) -> Dict[str, Any]:
        return self.mem0.add(
            persona.to_memory_text(),
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            metadata=persona.to_metadata(),
            infer=False,
        )

    def add_abstraction(
        self,
        abstraction: AbstractionMemory,
        *,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.mem0.add(
            abstraction.to_memory_text(),
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            metadata=abstraction.to_metadata(),
            infer=False,
        )

    def add_graph_update(self, graph_update) -> Optional[Dict[str, Any]]:
        if not self.graph_backend:
            return None
        return self.graph_backend.add_graph_update(graph_update)

    def get_persona_candidates(
        self,
        *,
        user_id: str,
        participant_id: str,
        aspect: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        result = self.mem0.get_all(
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            filters={
                "memory_layer": "persona",
                "participant_id": participant_id,
                "aspect": aspect,
            },
            limit=limit,
        )
        candidates = result.get("results", [])
        return sorted(candidates, key=self._memory_updated_sort_key, reverse=True)

    def get_abstraction_candidates(
        self,
        *,
        user_id: str,
        participant_id: str,
        cluster_key: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        result = self.mem0.get_all(
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            filters={
                "memory_layer": "abstraction",
                "participant_id": participant_id,
                "cluster_key": cluster_key,
            },
            limit=limit,
        )
        candidates = result.get("results", [])
        return sorted(candidates, key=self._memory_updated_sort_key, reverse=True)

    def merge_persona(
        self,
        persona: PersonaAspect,
        *,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        candidates = self.get_persona_candidates(
            user_id=user_id,
            participant_id=persona.participant_id,
            aspect=persona.aspect,
            agent_id=agent_id,
            run_id=run_id,
        )

        active_candidates = [candidate for candidate in candidates if (candidate.get("metadata") or {}).get("status") != "superseded"]
        if not active_candidates:
            return self.add_persona(persona, user_id=user_id, agent_id=agent_id, run_id=run_id)

        latest = active_candidates[0]
        latest_metadata = latest.get("metadata", {}) or {}
        latest_memory_id = latest.get("id")
        latest_canonical = str(latest_metadata.get("canonical_value") or latest_metadata.get("value") or "").strip().lower()
        incoming_canonical = persona.canonical_value.strip().lower()

        if latest_canonical == incoming_canonical:
            merged = self._merge_consistent_persona(latest, latest_metadata, persona)
            return self._update_persona(latest_memory_id, merged, user_id=user_id, agent_id=agent_id, run_id=run_id)

        merged_old = self._supersede_persona(latest_metadata)
        self._update_persona(latest_memory_id, merged_old, user_id=user_id, agent_id=agent_id, run_id=run_id)
        merged_new = self._merge_conflicting_persona(latest, latest_metadata, persona)
        return self.add_persona(merged_new, user_id=user_id, agent_id=agent_id, run_id=run_id)

    def merge_abstraction(
        self,
        abstraction: AbstractionMemory,
        *,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        candidates = self.get_abstraction_candidates(
            user_id=user_id,
            participant_id=abstraction.participant_id,
            cluster_key=abstraction.cluster_key,
            agent_id=agent_id,
            run_id=run_id,
        )
        if not candidates:
            return self.add_abstraction(abstraction, user_id=user_id, agent_id=agent_id, run_id=run_id)

        latest = candidates[0]
        latest_metadata = latest.get("metadata", {}) or {}
        latest_memory_id = latest.get("id")
        merged = self._merge_consistent_abstraction(latest, latest_metadata, abstraction)
        return self._update_abstraction(latest_memory_id, merged, user_id=user_id, agent_id=agent_id, run_id=run_id)

    def evolve_topic_abstractions(
        self,
        *,
        user_id: str,
        participant_id: str,
        touched_topics: Sequence[str],
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[AbstractionMemory]:
        topic_candidates = [topic for topic in dict.fromkeys(touched_topics) if topic]
        if not topic_candidates:
            return []

        result = self.mem0.get_all(
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            filters={
                "memory_layer": "episodic",
                "participant_id": participant_id,
            },
            limit=limit,
        )
        episodic_memories = [
            memory
            for memory in result.get("results", [])
            if (memory.get("metadata") or {}).get("abstraction_kind") not in {"topic_cluster", "abstraction"}
        ]

        abstractions: List[AbstractionMemory] = []
        for topic in topic_candidates:
            topic_memories = [
                memory for memory in episodic_memories if topic in ((memory.get("metadata") or {}).get("topics") or [])
            ]
            clusters = self._cluster_episodic_memories(topic_memories)
            for index, cluster in enumerate(clusters, start=1):
                if len(cluster) < 2:
                    continue
                abstraction = self._build_abstraction_memory(
                    user_id=user_id,
                    participant_id=participant_id,
                    topic=topic,
                    cluster_index=index,
                    memories=cluster,
                )
                self.merge_abstraction(
                    abstraction,
                    user_id=user_id,
                    agent_id=agent_id,
                    run_id=run_id,
                )
                abstractions.append(abstraction)
        return abstractions

    def _update_persona(
        self,
        memory_id: str,
        persona: PersonaAspect,
        *,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not hasattr(self.mem0, "update"):
            return self.add_persona(persona, user_id=user_id, agent_id=agent_id, run_id=run_id)
        self.mem0.update(memory_id, persona.to_memory_text())
        if hasattr(self.mem0, "get"):
            # Best effort metadata repair for OSS Memory, which accepts metadata via private path only on update.
            existing = self.mem0.get(memory_id)
            if isinstance(existing, dict):
                existing["memory"] = persona.to_memory_text()
                existing["metadata"] = persona.to_metadata()
            if existing and hasattr(self.mem0, "_update_memory") and hasattr(self.mem0, "embedding_model"):
                embeddings = {persona.to_memory_text(): self.mem0.embedding_model.embed(persona.to_memory_text(), "update")}
                self.mem0._update_memory(memory_id, persona.to_memory_text(), embeddings, metadata=persona.to_metadata())
        return {"results": [{"id": memory_id, "memory": persona.to_memory_text(), "metadata": persona.to_metadata()}]}

    def _update_episode(
        self,
        memory_id: str,
        episode: Episode,
        *,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not hasattr(self.mem0, "update"):
            return self.add_episode(episode, user_id=user_id, agent_id=agent_id, run_id=run_id)
        self.mem0.update(memory_id, episode.to_memory_text())
        if hasattr(self.mem0, "get"):
            existing = self.mem0.get(memory_id)
            if isinstance(existing, dict):
                existing["memory"] = episode.to_memory_text()
                existing["metadata"] = episode.to_metadata()
            if existing and hasattr(self.mem0, "_update_memory") and hasattr(self.mem0, "embedding_model"):
                embeddings = {episode.to_memory_text(): self.mem0.embedding_model.embed(episode.to_memory_text(), "update")}
                self.mem0._update_memory(memory_id, episode.to_memory_text(), embeddings, metadata=episode.to_metadata())
        return {"results": [{"id": memory_id, "memory": episode.to_memory_text(), "metadata": episode.to_metadata()}]}

    def _update_abstraction(
        self,
        memory_id: str,
        abstraction: AbstractionMemory,
        *,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not hasattr(self.mem0, "update"):
            return self.add_abstraction(abstraction, user_id=user_id, agent_id=agent_id, run_id=run_id)
        self.mem0.update(memory_id, abstraction.to_memory_text())
        if hasattr(self.mem0, "get"):
            existing = self.mem0.get(memory_id)
            if isinstance(existing, dict):
                existing["memory"] = abstraction.to_memory_text()
                existing["metadata"] = abstraction.to_metadata()
            if existing and hasattr(self.mem0, "_update_memory") and hasattr(self.mem0, "embedding_model"):
                embeddings = {
                    abstraction.to_memory_text(): self.mem0.embedding_model.embed(abstraction.to_memory_text(), "update")
                }
                self.mem0._update_memory(memory_id, abstraction.to_memory_text(), embeddings, metadata=abstraction.to_metadata())
        return {"results": [{"id": memory_id, "memory": abstraction.to_memory_text(), "metadata": abstraction.to_metadata()}]}

    def _merge_consistent_episode(
        self,
        latest: Dict[str, Any],
        latest_metadata: Dict[str, Any],
        incoming: Episode,
    ) -> Episode:
        merged_topics = self._merge_unique(latest_metadata.get("topics", []), incoming.topics)
        merged_facts = self._merge_records(latest_metadata.get("facts", []), incoming.facts, keys=("value",))
        merged_attributes = self._merge_records(
            latest_metadata.get("attributes", []),
            incoming.attributes,
            keys=("aspect", "value"),
        )
        merged_preferences = self._merge_records(
            latest_metadata.get("preferences", []),
            incoming.preferences,
            keys=("aspect", "canonical_value"),
        )
        merged_turn_ids = self._merge_unique(latest_metadata.get("source_turn_ids", []), incoming.source_turn_ids)
        merged_messages = self._merge_unique(latest_metadata.get("supporting_messages", []), incoming.supporting_messages)
        merged_participants = self._merge_unique(latest_metadata.get("participants", []), incoming.participants)
        observation_count = int(latest_metadata.get("observation_count", 1)) + incoming.observation_count
        confidence = min(0.98, max(float(latest_metadata.get("confidence", 0.7)), incoming.confidence) + 0.02)
        provenance = dict(latest_metadata.get("provenance", {}) or {})
        provenance.update(incoming.provenance)
        provenance["evolution_action"] = "update"
        return Episode(
            episode_id=str(latest_metadata.get("episode_id") or latest.get("id") or incoming.episode_id),
            user_id=incoming.user_id,
            participant_id=incoming.participant_id,
            title=incoming.title,
            summary=incoming.summary,
            event_type=incoming.event_type,
            topics=merged_topics,
            facts=merged_facts,
            attributes=merged_attributes,
            preferences=merged_preferences,
            participants=merged_participants,
            attitude=incoming.attitude or latest_metadata.get("attitude"),
            reason=incoming.reason or latest_metadata.get("reason"),
            event_time_start=incoming.event_time_start or latest_metadata.get("event_time_start"),
            event_time_end=incoming.event_time_end or latest_metadata.get("event_time_end"),
            temporal_anchor=incoming.temporal_anchor or dict(latest_metadata.get("temporal_anchor", {}) or {}),
            source_message_count=len(merged_turn_ids),
            source_turn_ids=merged_turn_ids,
            supporting_messages=merged_messages[:8],
            abstraction_kind=incoming.abstraction_kind,
            canonical_key=incoming.canonical_key,
            observation_count=observation_count,
            last_seen_at=incoming.last_seen_at,
            provenance=provenance,
            confidence=confidence,
            created_at=str(latest_metadata.get("created_at") or incoming.created_at),
        )

    def _merge_consistent_persona(
        self,
        latest: Dict[str, Any],
        latest_metadata: Dict[str, Any],
        incoming: PersonaAspect,
    ) -> PersonaAspect:
        evidence_ids = self._merge_unique(latest_metadata.get("evidence_ids", []), incoming.evidence_ids)
        source_episode_ids = self._merge_unique(latest_metadata.get("source_episode_ids", []), incoming.source_episode_ids)
        contradictory_ids = list(latest_metadata.get("contradictory_evidence_ids", []))
        updated_at = incoming.updated_at
        stability = min(0.99, max(float(latest_metadata.get("stability", 0.7)), incoming.stability) + 0.05)
        confidence = min(0.99, max(float(latest_metadata.get("confidence", 0.7)), incoming.confidence) + 0.03)
        observation_count = int(latest_metadata.get("observation_count", 1)) + incoming.observation_count
        return PersonaAspect(
            persona_id=str(latest_metadata.get("persona_id") or latest.get("id") or incoming.persona_id),
            user_id=incoming.user_id,
            participant_id=incoming.participant_id,
            aspect=incoming.aspect,
            value=incoming.value,
            canonical_value=incoming.canonical_value,
            source_episode_ids=source_episode_ids,
            evidence_ids=evidence_ids,
            evidence_summary=incoming.evidence_summary,
            stability=stability,
            confidence=confidence,
            status="active" if observation_count >= 2 or incoming.status == "active" else incoming.status,
            observation_count=observation_count,
            first_seen_at=str(latest_metadata.get("first_seen_at") or incoming.first_seen_at),
            contradictory_evidence_ids=contradictory_ids,
            updated_at=updated_at,
        )

    def _merge_consistent_abstraction(
        self,
        latest: Dict[str, Any],
        latest_metadata: Dict[str, Any],
        incoming: AbstractionMemory,
    ) -> AbstractionMemory:
        source_episode_ids = self._merge_unique(latest_metadata.get("source_episode_ids", []), incoming.source_episode_ids)
        representative_texts = self._merge_unique(latest_metadata.get("representative_texts", []), incoming.representative_texts)
        confidence = min(0.98, max(float(latest_metadata.get("confidence", 0.7)), incoming.confidence) + 0.02)
        supporting_fact_count = max(int(latest_metadata.get("supporting_fact_count", 0)), incoming.supporting_fact_count)
        return AbstractionMemory(
            abstraction_id=str(latest_metadata.get("abstraction_id") or latest.get("id") or incoming.abstraction_id),
            user_id=incoming.user_id,
            participant_id=incoming.participant_id,
            cluster_key=incoming.cluster_key,
            title=incoming.title,
            summary=incoming.summary,
            topics=self._merge_unique(latest_metadata.get("topics", []), incoming.topics),
            source_episode_ids=source_episode_ids,
            representative_texts=representative_texts[:4],
            supporting_fact_count=supporting_fact_count,
            confidence=confidence,
            updated_at=incoming.updated_at,
            created_at=str(latest_metadata.get("created_at") or incoming.created_at),
        )

    def _merge_conflicting_persona(
        self,
        latest: Dict[str, Any],
        latest_metadata: Dict[str, Any],
        incoming: PersonaAspect,
    ) -> PersonaAspect:
        contradictory_ids = self._merge_unique(
            latest_metadata.get("evidence_ids", []),
            incoming.contradictory_evidence_ids,
        )
        return PersonaAspect(
            persona_id=incoming.persona_id,
            user_id=incoming.user_id,
            participant_id=incoming.participant_id,
            aspect=incoming.aspect,
            value=incoming.value,
            canonical_value=incoming.canonical_value,
            source_episode_ids=incoming.source_episode_ids,
            evidence_ids=incoming.evidence_ids,
            evidence_summary=incoming.evidence_summary,
            stability=max(0.45, incoming.stability - 0.15),
            confidence=incoming.confidence,
            status="active" if incoming.observation_count >= 2 else incoming.status,
            observation_count=incoming.observation_count,
            first_seen_at=incoming.first_seen_at,
            contradictory_evidence_ids=contradictory_ids,
            updated_at=incoming.updated_at,
        )

    def _supersede_persona(self, latest_metadata: Dict[str, Any]) -> PersonaAspect:
        return PersonaAspect(
            persona_id=str(latest_metadata.get("persona_id") or ""),
            user_id=str(latest_metadata.get("user_id") or ""),
            participant_id=str(latest_metadata.get("participant_id") or ""),
            aspect=str(latest_metadata.get("aspect") or ""),
            value=str(latest_metadata.get("value") or latest_metadata.get("canonical_value") or ""),
            canonical_value=str(latest_metadata.get("canonical_value") or latest_metadata.get("value") or ""),
            source_episode_ids=list(latest_metadata.get("source_episode_ids", [])),
            evidence_ids=list(latest_metadata.get("evidence_ids", [])),
            evidence_summary=str(latest_metadata.get("evidence_summary") or ""),
            stability=max(0.2, float(latest_metadata.get("stability", 0.7)) - 0.25),
            confidence=max(0.2, float(latest_metadata.get("confidence", 0.7)) - 0.1),
            status="superseded",
            observation_count=int(latest_metadata.get("observation_count", 1)),
            first_seen_at=str(latest_metadata.get("first_seen_at") or datetime.utcnow().isoformat()),
            contradictory_evidence_ids=list(latest_metadata.get("contradictory_evidence_ids", [])),
            updated_at=datetime.utcnow().isoformat(),
        )

    def _memory_updated_sort_key(self, memory: Dict[str, Any]) -> tuple[str, str]:
        metadata = memory.get("metadata", {}) or {}
        updated = str(metadata.get("updated_at") or memory.get("updated_at") or "")
        created = str(metadata.get("created_at") or memory.get("created_at") or "")
        return updated, created

    def _merge_unique(self, left: Iterable[Any], right: Iterable[Any]) -> List[Any]:
        result: List[Any] = []
        seen = set()
        for item in list(left) + list(right):
            marker = str(item)
            if marker in seen:
                continue
            seen.add(marker)
            result.append(item)
        return result

    def _merge_records(
        self,
        left: Iterable[Dict[str, Any]],
        right: Iterable[Dict[str, Any]],
        *,
        keys: tuple[str, ...],
    ) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        seen = set()
        for record in list(left) + list(right):
            marker = tuple(record.get(key) for key in keys)
            if marker in seen:
                continue
            seen.add(marker)
            result.append(record)
        return result

    def _cluster_episodic_memories(self, memories: List[Dict[str, Any]], similarity_threshold: float = 0.62) -> List[List[Dict[str, Any]]]:
        clustering_backend = self.semantic_toolkit.config.clustering.backend if self.semantic_toolkit else None
        if self.semantic_toolkit and clustering_backend == "bertopic_local" and len(memories) >= 2:
            documents = [str(memory.get("memory", "")).strip() for memory in memories]
            embeddings = self.embedding_adapter.embed_texts(documents)
            topic_ids = self.semantic_toolkit.cluster_documents(documents, embeddings=embeddings or None)
            if topic_ids:
                clustered: Dict[int, List[Dict[str, Any]]] = {}
                for memory, topic_id in zip(memories, topic_ids):
                    clustered.setdefault(topic_id, []).append(memory)
                return [cluster for topic_id, cluster in clustered.items() if topic_id != -1 and cluster]

        clusters: List[List[Dict[str, Any]]] = []
        embeddings: Dict[str, List[float]] = {}
        for memory in memories:
            assigned = False
            for cluster in clusters:
                score = self._episode_similarity(memory, cluster[0], embeddings)
                if score >= similarity_threshold:
                    cluster.append(memory)
                    assigned = True
                    break
            if not assigned:
                clusters.append([memory])
        return clusters

    def _episode_similarity(
        self,
        left: Dict[str, Any],
        right: Dict[str, Any],
        embeddings: Dict[str, List[float]],
    ) -> float:
        left_key = str(left.get("id") or id(left))
        right_key = str(right.get("id") or id(right))
        left_text = str(left.get("memory", "")).strip()
        right_text = str(right.get("memory", "")).strip()
        if not left_text or not right_text:
            return 0.0

        vector_left = self._embed_text(left_key, left_text, embeddings)
        vector_right = self._embed_text(right_key, right_text, embeddings)
        if vector_left and vector_right:
            return self._cosine_similarity(vector_left, vector_right)

        left_topics = set((left.get("metadata") or {}).get("topics") or [])
        right_topics = set((right.get("metadata") or {}).get("topics") or [])
        overlap = len(left_topics & right_topics)
        return overlap / max(len(left_topics | right_topics), 1)

    def _embed_text(self, cache_key: str, text: str, embeddings: Dict[str, List[float]]) -> List[float]:
        if cache_key in embeddings:
            return embeddings[cache_key]
        vectors = self.embedding_adapter.embed_texts([text])
        vector = vectors[0] if vectors else []
        embeddings[cache_key] = list(vector or [])
        return embeddings[cache_key]

    def _cosine_similarity(self, left: Sequence[float], right: Sequence[float]) -> float:
        if not left or not right or len(left) != len(right):
            return 0.0
        numerator = sum(a * b for a, b in zip(left, right))
        left_norm = sqrt(sum(a * a for a in left))
        right_norm = sqrt(sum(b * b for b in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return numerator / (left_norm * right_norm)

    def _build_abstraction_memory(
        self,
        *,
        user_id: str,
        participant_id: str,
        topic: str,
        cluster_index: int,
        memories: List[Dict[str, Any]],
    ) -> AbstractionMemory:
        source_episode_ids = []
        representative_texts = []
        supporting_fact_count = 0
        confidence_values = []
        for memory in memories:
            metadata = memory.get("metadata", {}) or {}
            source_episode_ids.append(str(metadata.get("episode_id") or memory.get("id") or ""))
            representative_texts.append(str(memory.get("memory", "")).strip())
            supporting_fact_count += len(metadata.get("facts", []) or [])
            confidence_values.append(float(metadata.get("confidence", 0.7)))
        cluster_key = f"{participant_id}:topic_cluster:{topic}:{cluster_index}"
        summary = self._summarize_cluster(representative_texts)
        return AbstractionMemory(
            abstraction_id=f"abs_{cluster_key.replace(':', '_')}",
            user_id=user_id,
            participant_id=participant_id,
            cluster_key=cluster_key,
            title=f"{participant_id} topic cluster {topic}",
            summary=summary,
            topics=[topic],
            source_episode_ids=[item for item in source_episode_ids if item],
            representative_texts=representative_texts[:4],
            supporting_fact_count=supporting_fact_count,
            confidence=min(0.97, sum(confidence_values) / max(len(confidence_values), 1) + 0.03),
            updated_at=utc_now_iso(),
        )

    def _summarize_cluster(self, representative_texts: List[str]) -> str:
        return " ".join(text for text in representative_texts[:3] if text).strip()

    def search_layer(
        self,
        query: str,
        *,
        user_id: str,
        participant_id: Optional[str],
        memory_layer: str,
        limit: int,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        filters: Dict[str, Any] = {"memory_layer": memory_layer}
        if participant_id:
            filters["participant_id"] = participant_id
        result = self.mem0.search(
            query,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            limit=limit,
            filters=filters,
        )
        return result.get("results", [])

    def search_semantic(
        self,
        query: str,
        *,
        user_id: str,
        participant_id: Optional[str],
        limit: int,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        filters: Dict[str, Any] = {}
        if participant_id:
            filters["participant_id"] = participant_id
        result = self.mem0.search(
            query,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            limit=limit,
            filters=filters or None,
        )
        return result.get("results", [])

    def search_graph(
        self,
        query: str,
        *,
        user_id: str,
        participant_id: Optional[str],
        seed_entities: Optional[Sequence[str]],
        limit: int,
        hops: int = 1,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if self.graph_backend and self.graph_backend.available:
            relations = self.graph_backend.search(query, limit=limit, hops=hops)
            return self._filter_graph_relations(relations, participant_id=participant_id, seed_entities=seed_entities)
        filters: Dict[str, Any] = {}
        if participant_id:
            filters["participant_id"] = participant_id
        result = self.mem0.search(
            query,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            limit=limit,
            filters=filters or None,
        )
        return self._filter_graph_relations(result.get("relations", []) or [], participant_id=participant_id, seed_entities=seed_entities)

    def _filter_graph_relations(
        self,
        relations: List[Dict[str, Any]],
        *,
        participant_id: Optional[str],
        seed_entities: Optional[Sequence[str]],
    ) -> List[Dict[str, Any]]:
        seeds = {str(item).strip().lower() for item in (seed_entities or []) if str(item).strip()}
        if participant_id:
            seeds.add(str(participant_id).strip().lower())
        if not seeds:
            return relations
        prioritized: List[Dict[str, Any]] = []
        deferred: List[Dict[str, Any]] = []
        for relation in relations:
            haystack = " ".join(
                str(relation.get(key) or "")
                for key in ("fact", "source", "target", "relationship", "source_node_uuid", "target_node_uuid")
            ).lower()
            if any(seed in haystack for seed in seeds):
                prioritized.append(relation)
            else:
                deferred.append(relation)
        return prioritized + deferred


class AdaMemRetriever:
    def __init__(self, store: AdaMemStore, working_memory: InMemoryWorkingMemory):
        self.store = store
        self.working_memory = working_memory

    def retrieve(
        self,
        query: str,
        *,
        plan: RetrievalPlan,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> List[EvidenceItem]:
        participant_id = plan.target_participant
        participant_candidates = self._participant_candidates(plan)
        evidence: List[EvidenceItem] = []

        if plan.use_working:
            for candidate in participant_candidates:
                evidence.extend(
                    EvidenceItem(
                        source="working",
                        content=item.normalized_turn.summary,
                        score=max(0.1, 1.0 - idx * 0.05),
                        participant_id=item.participant_id,
                        metadata={"turn_id": item.turn_id, "source_ts": item.source_ts},
                    )
                    for idx, item in enumerate(reversed(self.working_memory.get_recent(candidate, plan.topk_working)))
                )

        if plan.use_episodic:
            evidence.extend(
                self._retrieve_layer_candidates(
                    query,
                    user_id=user_id,
                    participant_candidates=participant_candidates,
                    memory_layer="episodic",
                    limit=plan.topk_episodic,
                    source="episodic",
                    agent_id=agent_id,
                    run_id=run_id,
                )
            )

        if plan.use_abstraction:
            evidence.extend(
                self._retrieve_layer_candidates(
                    query,
                    user_id=user_id,
                    participant_candidates=participant_candidates,
                    memory_layer="abstraction",
                    limit=plan.topk_abstraction,
                    source="abstraction",
                    agent_id=agent_id,
                    run_id=run_id,
                )
            )

        if plan.use_persona:
            evidence.extend(
                self._retrieve_layer_candidates(
                    query,
                    user_id=user_id,
                    participant_candidates=participant_candidates,
                    memory_layer="persona",
                    limit=plan.topk_persona,
                    source="persona",
                    agent_id=agent_id,
                    run_id=run_id,
                )
            )

        if plan.use_semantic:
            for candidate in participant_candidates or [None]:
                results = self.store.search_semantic(
                    query,
                    user_id=user_id,
                    participant_id=candidate,
                    limit=plan.topk_semantic,
                    agent_id=agent_id,
                    run_id=run_id,
                )
                evidence.extend(self._from_memories(results, "semantic"))

        if plan.use_graph:
            for candidate in participant_candidates or [participant_id]:
                relations = self.store.search_graph(
                    query,
                    user_id=user_id,
                    participant_id=candidate,
                    seed_entities=plan.graph_seed_entities,
                    limit=max(plan.graph_topk, plan.graph_topk * max(plan.graph_hops, 1)),
                    hops=max(plan.graph_hops, 1),
                    agent_id=agent_id,
                    run_id=run_id,
                )
                evidence.extend(
                    self._compress_graph_evidence(
                        self._graph_multi_hop_evidence(
                        relations[: max(plan.graph_topk, plan.graph_topk * max(plan.graph_hops, 1))],
                        participant_id=candidate,
                        graph_hops=max(plan.graph_hops, 1),
                        seed_entities=plan.graph_seed_entities,
                        )
                    )
                )

        return self._dedupe_evidence(evidence)

    def _participant_candidates(self, plan: RetrievalPlan) -> List[Optional[str]]:
        candidates = list(dict.fromkeys(plan.target_candidates or []))
        if plan.target_participant and plan.target_participant not in candidates:
            candidates.insert(0, plan.target_participant)
        if not candidates:
            return [plan.target_participant] if plan.target_participant else [None]
        return candidates

    def _retrieve_layer_candidates(
        self,
        query: str,
        *,
        user_id: str,
        participant_candidates: List[Optional[str]],
        memory_layer: str,
        limit: int,
        source: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []
        for candidate in participant_candidates or [None]:
            results = self.store.search_layer(
                query,
                user_id=user_id,
                participant_id=candidate,
                memory_layer=memory_layer,
                limit=limit,
                agent_id=agent_id,
                run_id=run_id,
            )
            items.extend(self._from_memories(results, source))
        return items

    def _dedupe_evidence(self, evidence: Iterable[EvidenceItem]) -> List[EvidenceItem]:
        seen = set()
        result: List[EvidenceItem] = []
        for item in evidence:
            key = (item.source, item.participant_id, item.content)
            if key in seen:
                continue
            seen.add(key)
            result.append(item)
        return result

    def _from_memories(self, memories: Iterable[Dict[str, Any]], source: str) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []
        for memory in memories:
            metadata = memory.get("metadata", {}) or {}
            if source == "persona" and metadata.get("status") in {"superseded", "candidate"}:
                continue
            content = str(memory.get("memory", "")).strip()
            if not content:
                continue
            items.append(
                EvidenceItem(
                    source=source,  # type: ignore[arg-type]
                    content=content,
                    score=float(memory.get("score") or 0.5),
                    participant_id=metadata.get("participant_id"),
                    metadata={"evidence_id": str(memory.get("id") or ""), **metadata},
                )
            )
        return items

    def _graph_relation_to_text(self, relation: Dict[str, Any]) -> str:
        graphiti_fact = str(relation.get("fact") or "").strip()
        if graphiti_fact:
            return graphiti_fact

        parts = [
            str(relation.get(key, "")).strip()
            for key in ("source", "relationship", "target", "destination")
            if str(relation.get(key, "")).strip()
        ]
        return " ".join(parts).strip()

    def _graph_multi_hop_evidence(
        self,
        relations: Iterable[Dict[str, Any]],
        *,
        participant_id: Optional[str],
        graph_hops: int,
        seed_entities: Sequence[str],
    ) -> List[EvidenceItem]:
        relation_list = list(relations)
        graph_distances = self._networkx_graph_distances(relation_list)
        items: List[EvidenceItem] = []
        for relation in relation_list:
            content = self._graph_relation_to_text(relation)
            if not content:
                continue
            metadata = dict(relation)
            hop_distance = int(metadata.get("hop_distance") or 1)
            if graph_distances:
                computed_hop = graph_distances.get(str(metadata.get("uuid") or ""))
                if computed_hop is not None:
                    hop_distance = min(hop_distance, computed_hop)
            edge_type = str(
                metadata.get("relationship")
                or metadata.get("type")
                or metadata.get("relation_type")
                or "generic"
            ).strip()
            propagation_score = self._graph_propagation_score(
                edge_type=edge_type,
                hop_distance=hop_distance,
                max_hops=graph_hops,
            )
            metadata["graph_hops"] = graph_hops
            metadata["hop_distance"] = hop_distance
            metadata["edge_type"] = edge_type
            metadata["propagation_score"] = propagation_score
            metadata["edge_path"] = [relation.get("source"), edge_type, relation.get("target")]
            metadata["seed_entity"] = self._seed_entity_match(relation, seed_entities, participant_id)
            metadata["relation_chain_summary"] = self._relation_chain_summary(relation, metadata["seed_entity"])
            metadata["expansion_reason"] = "participant_centric_graph_expansion"
            metadata["evidence_id"] = str(metadata.get("uuid") or metadata.get("relation_id") or "")
            items.append(
                EvidenceItem(
                    source="graph",
                    content=metadata["relation_chain_summary"] or content,
                    score=propagation_score,
                    participant_id=participant_id,
                    metadata=metadata,
                )
            )
        return items

    def _compress_graph_evidence(self, evidence: List[EvidenceItem]) -> List[EvidenceItem]:
        grouped: Dict[tuple[str, str], List[EvidenceItem]] = {}
        for item in evidence:
            key = (str(item.metadata.get("seed_entity") or ""), str(item.participant_id or ""))
            grouped.setdefault(key, []).append(item)
        compressed: List[EvidenceItem] = []
        for (_, _), items in grouped.items():
            if len(items) == 1:
                compressed.append(items[0])
                continue
            best = max(items, key=lambda entry: entry.score)
            combined_summary = " -> ".join(
                dict.fromkeys(str(entry.metadata.get("relation_chain_summary") or entry.content) for entry in items if entry.content)
            )
            metadata = dict(best.metadata)
            metadata["edge_path"] = [entry.metadata.get("edge_path") for entry in items if entry.metadata.get("edge_path")]
            metadata["relation_chain_summary"] = combined_summary
            metadata["expansion_reason"] = "compressed_relation_aware_path"
            compressed.append(
                EvidenceItem(
                    source="graph",
                    content=combined_summary,
                    score=max(entry.score for entry in items),
                    participant_id=best.participant_id,
                    metadata=metadata,
                )
            )
        return compressed

    def _graph_propagation_score(self, *, edge_type: str, hop_distance: int, max_hops: int) -> float:
        normalized_edge = edge_type.upper()
        edge_prior = {
            "SUPPORTS": 0.90,
            "ABOUT": 0.75,
            "NEXT_IN_TIME": 0.70,
            "RELATED_TO_PARTICIPANT": 0.65,
            "HAS_PERSONA_ASPECT": 0.60,
            "SUMMARIZED_AS_PERSONA": 0.55,
            "GENERIC": 0.50,
        }.get(normalized_edge, 0.50)
        hop_decay = 0.85 ** max(hop_distance - 1, 0)
        depth_penalty = 0.03 * max(max_hops - hop_distance, 0)
        return max(0.15, edge_prior * hop_decay - depth_penalty)

    def _seed_entity_match(
        self,
        relation: Dict[str, Any],
        seed_entities: Sequence[str],
        participant_id: Optional[str],
    ) -> Optional[str]:
        haystack = " ".join(str(relation.get(key) or "") for key in ("fact", "source", "target")).lower()
        for entity in list(seed_entities) + ([participant_id] if participant_id else []):
            marker = str(entity or "").strip().lower()
            if marker and marker in haystack:
                return str(entity)
        return participant_id

    def _relation_chain_summary(self, relation: Dict[str, Any], seed_entity: Optional[str]) -> str:
        fact = str(relation.get("fact") or "").strip()
        if fact and seed_entity:
            return f"{seed_entity}: {fact}"
        return fact or self._graph_relation_to_text(relation)

    def _networkx_graph_distances(self, relations: List[Dict[str, Any]]) -> Dict[str, int]:
        try:
            import networkx as nx
        except ImportError:
            return {}

        graph = nx.DiGraph()
        seed_nodes = set()
        relation_ids_by_edge: Dict[tuple[str, str], str] = {}
        for relation in relations:
            source_node = str(relation.get("source_node_uuid") or "").strip()
            target_node = str(relation.get("target_node_uuid") or "").strip()
            relation_id = str(relation.get("uuid") or "").strip()
            if not source_node or not target_node:
                continue
            graph.add_edge(source_node, target_node)
            relation_ids_by_edge[(source_node, target_node)] = relation_id
            if int(relation.get("hop_distance") or 1) == 1:
                seed_nodes.add(source_node)

        if not graph or not seed_nodes:
            return {}

        distances: Dict[str, int] = {}
        for seed in seed_nodes:
            lengths = nx.single_source_shortest_path_length(graph, seed, cutoff=4)
            for (source_node, target_node), relation_id in relation_ids_by_edge.items():
                if relation_id in distances:
                    continue
                if source_node == seed and relation_id:
                    distances[relation_id] = 1
                elif target_node in lengths and relation_id:
                    distances[relation_id] = max(1, lengths[target_node])
        return distances
