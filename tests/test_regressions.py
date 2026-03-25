import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from adadem.answering import SimpleAnswerGenerator
from adadem.agents import ResearchAgent, WorkingAgent
from adadem.consolidator import SimpleConsolidator
from adadem.fusion import SimpleEvidenceFusion
from adadem.llm_modules import LLMModuleConfig, LLMModulesConfig, StructuredLLMRouter
from adadem.normalizer import DateparserTemporalParser
from adadem.orchestrator import AdaMemConfig, AdaMemOrchestrator
from adadem.participant_resolver import ParticipantResolver
from adadem.retriever import AdaMemRetriever, AdaMemStore
from adadem.route_planner import LLMRetrievalPlanner
from adadem.schemas import EvidenceItem, NormalizedTurn, RetrievalPlan
from adadem.semantic_backend import ClusteringBackendConfig, EmbeddingBackendConfig, SemanticToolkitConfig


class FakeMemory:
    def __init__(self):
        self.items = []
        self.embedding_model = self

    def embed(self, text, mode):
        bucket = float(len(text) % 7 + 1)
        return [bucket, bucket / 2.0, bucket / 3.0]

    def add(self, memory, **kwargs):
        item = {
            "id": str(len(self.items) + 1),
            "memory": memory,
            "metadata": kwargs.get("metadata", {}),
            "score": 0.8,
        }
        self.items.append(item)
        return {"results": [item]}

    def search(self, query, **kwargs):
        filters = kwargs.get("filters") or {}
        results = [item for item in self.items if all(item["metadata"].get(key) == value for key, value in filters.items())]
        return {"results": results, "relations": results}

    def get_all(self, **kwargs):
        filters = kwargs.get("filters") or {}
        results = [item for item in self.items if all(item["metadata"].get(key) == value for key, value in filters.items())]
        return {"results": results}

    def update(self, memory_id, text):
        for item in self.items:
            if item["id"] == memory_id:
                item["memory"] = text

    def get(self, memory_id):
        for item in self.items:
            if item["id"] == memory_id:
                return item
        return None


class FakeNormalizer:
    def __init__(self):
        self.turn_count = 0

    def normalize(self, message, **kwargs):
        self.turn_count += 1
        text = message["content"]
        preferences = []
        facts = []
        topics = []
        mentions = []
        absolute_time = None
        temporal_anchor = {"type": None, "raw": [], "resolved_to": None, "confidence": 0.0}
        if "concise" in text:
            preferences.append({"aspect": "response_style", "value": "concise", "canonical_value": "concise"})
            topics.append("style")
        if "Kyoto" in text or "京都" in text:
            facts.append({"value": "visited Kyoto"})
            topics.append("travel")
            mentions.append("Kyoto")
        if "Bob" in text:
            mentions.append("Bob")
        if "Alice" in text:
            mentions.append("Alice")
        if "昨天" in text:
            absolute_time = "2026-03-24"
            temporal_anchor = {"type": "昨天", "raw": ["昨天"], "resolved_to": absolute_time, "confidence": 0.9}

        return NormalizedTurn(
            turn_id=f"t{self.turn_count}",
            session_id=kwargs["session_id"],
            user_id=kwargs["user_id"],
            participant_id=kwargs["participant_id"],
            role=message.get("role", "user"),
            utterance=text,
            canonical_utterance=text,
            summary=text,
            topics=topics,
            facts=facts,
            preferences=preferences,
            mentions=mentions,
            absolute_time=absolute_time,
            temporal_anchor=temporal_anchor,
        )


class FakeGraphBackend:
    available = True

    def search(self, query, *, limit=10, hops=1):
        relations = [
            {
                "uuid": "r1",
                "fact": "Kyoto happened before Osaka.",
                "relationship": "NEXT_IN_TIME",
                "source": "Kyoto",
                "target": "Osaka",
                "source_node_uuid": "n1",
                "target_node_uuid": "n2",
                "hop_distance": 1,
            },
            {
                "uuid": "r2",
                "fact": "Osaka explains the follow-up plan.",
                "relationship": "SUPPORTS",
                "source": "Osaka",
                "target": "Plan",
                "source_node_uuid": "n2",
                "target_node_uuid": "n3",
                "hop_distance": min(hops, 2),
            },
        ]
        return relations[:limit]


def build_llm_overrides():
    def resolver(prompt: str):
        if "他后来去哪了" in prompt:
            if '"participant_id": "Bob"' in prompt:
                return {
                    "resolved_participant": "Bob",
                    "candidates": ["Bob", "Alice"],
                    "is_ambiguous": False,
                    "confidence": 0.82,
                    "reason": "recent_turn_context",
                    "resolution_mode": "named",
                    "pronoun_type": "third_person",
                    "target_conflicts": ["Alice"],
                }
            return {
                "resolved_participant": None,
                "candidates": ["Bob", "Alice"],
                "is_ambiguous": True,
                "confidence": 0.45,
                "reason": "ambiguous_third_person",
                "resolution_mode": "ambiguous",
                "pronoun_type": "third_person",
                "target_conflicts": ["Bob", "Alice"],
            }
        if "你" in prompt:
            return {
                "resolved_participant": "assistant",
                "candidates": ["assistant"],
                "is_ambiguous": False,
                "confidence": 0.95,
                "reason": "assistant_reference",
                "resolution_mode": "assistant",
                "pronoun_type": "second_person",
                "target_conflicts": [],
            }
        return {
            "resolved_participant": "self_user",
            "candidates": ["self_user"],
            "is_ambiguous": False,
            "confidence": 0.95,
            "reason": "self_reference",
            "resolution_mode": "self",
            "pronoun_type": "first_person",
            "target_conflicts": [],
        }

    def planner(prompt: str):
        if "昨天" in prompt or "before" in prompt:
            return {
                "target_participant": "self_user",
                "target_candidates": ["self_user"],
                "is_ambiguous": False,
                "query_type": "temporal",
                "query_intent": "temporal_event_lookup",
                "use_working": True,
                "use_episodic": True,
                "use_abstraction": False,
                "use_persona": False,
                "use_semantic": True,
                "use_graph": True,
                "prefer_recent": False,
                "prefer_persona": False,
                "need_temporal_reasoning": True,
                "need_graph_expansion": True,
                "graph_hops": 2,
                "graph_topk": 3,
                "topk_working": 5,
                "topk_episodic": 5,
                "topk_abstraction": 3,
                "topk_persona": 3,
                "topk_semantic": 5,
                "fusion_weights": {"semantic": 0.55, "graph": 0.25, "abstraction": 0.12, "recency": 0.10, "persona": 0.10, "participant": 0.10},
                "reasoning_focus": ["timeline", "graph"],
                "required_evidence_types": ["episodic", "graph"],
                "graph_seed_entities": ["Kyoto"],
                "follow_up_hints": ["timeline", "Kyoto trip"],
            }
        return {
            "target_participant": "self_user",
            "target_candidates": ["self_user"],
            "is_ambiguous": False,
            "query_type": "preference",
            "query_intent": "preference_lookup",
            "use_working": True,
            "use_episodic": True,
            "use_abstraction": True,
            "use_persona": True,
            "use_semantic": True,
            "use_graph": False,
            "prefer_recent": False,
            "prefer_persona": True,
            "need_temporal_reasoning": False,
            "need_graph_expansion": False,
            "graph_hops": 0,
            "graph_topk": 3,
            "topk_working": 5,
            "topk_episodic": 5,
            "topk_abstraction": 5,
            "topk_persona": 5,
            "topk_semantic": 5,
            "fusion_weights": {"semantic": 0.55, "graph": 0.15, "abstraction": 0.12, "recency": 0.10, "persona": 0.20, "participant": 0.10},
            "reasoning_focus": ["persona", "preferences"],
            "required_evidence_types": ["persona", "episodic"],
            "graph_seed_entities": [],
            "follow_up_hints": ["response_style"],
        }

    def consolidator(prompt: str):
        if "Generate only episodic updates." in prompt:
            return {
                "episodes": [
                    {
                        "action": "ADD",
                        "abstraction_kind": "event_overview",
                        "title": "self_user_preference_event",
                        "summary": "self_user prefers concise replies and visited Kyoto.",
                        "event_type": "preference_expression",
                        "topics": ["style", "travel"],
                        "facts": [{"value": "visited Kyoto"}],
                        "preferences": [{"aspect": "response_style", "value": "concise", "canonical_value": "concise"}],
                        "participants": ["self_user"],
                        "canonical_key": "self_user:event_overview:preference_expression:style_travel",
                        "confidence": 0.9,
                        "update_scope": "event",
                    },
                    {
                        "action": "ADD",
                        "abstraction_kind": "preference",
                        "title": "self_user_preference_response_style",
                        "summary": "self_user prefers concise replies.",
                        "event_type": "preference_memory",
                        "topics": ["style"],
                        "preferences": [{"aspect": "response_style", "value": "concise", "canonical_value": "concise"}],
                        "participants": ["self_user"],
                        "canonical_key": "self_user:preference:response_style:style",
                        "confidence": 0.92,
                        "update_scope": "preference",
                    },
                ]
            }
        if "Generate only persona_updates." in prompt:
            return {
                "persona_updates": [
                    {
                        "action": "ADD",
                        "aspect": "response_style",
                        "value": "concise",
                        "canonical_value": "concise",
                        "evidence_ids": ["t1", "t4"],
                        "evidence_summary": "self_user consistently prefers concise replies.",
                        "stability": 0.9,
                        "confidence": 0.88,
                        "status": "active",
                        "observation_count": 2,
                    }
                ]
            }
        return {
            "graph_update": {
                "nodes": [{"id": "self_user", "type": "Participant", "name": "self_user"}],
                "edges": [],
                "expansion_reason": "memory_evolution",
            }
        }

    def research(prompt: str):
        if "ranked_evidence=[]" in prompt:
            return {
                "should_continue": True,
                "stop_reason": "need_more_evidence",
                "missing_signals": ["persona"],
                "follow_up_queries": ["self_user response style"],
                "plan_adjustments": {"use_persona": True, "topk_persona": 5},
            }
        return {
            "should_continue": False,
            "stop_reason": "sufficient_coverage",
            "missing_signals": [],
            "follow_up_queries": [],
            "plan_adjustments": {},
        }

    def answer(prompt: str):
        evidence = []
        if "evidence=" in prompt:
            evidence_blob = prompt.split("evidence=", 1)[1]
            evidence = json.loads(evidence_blob.split("\nRules:", 1)[0])
        if evidence:
            citation = f"[{evidence[0]['source']}#{evidence[0]['index']}]"
            return {
                "answer_text": f"self_user response_style: concise {citation}",
                "confidence": 0.86,
                "selected_evidence_indices": [evidence[0]["index"]],
                "citations": [citation],
                "notes": ["Grounded in retrieved evidence."],
            }
        return {
            "answer_text": "证据不足。[semantic#0]",
            "confidence": 0.2,
            "selected_evidence_indices": [],
            "citations": ["[semantic#0]"],
            "notes": ["Insufficient evidence."],
        }

    return {
        "resolver": resolver,
        "planner": planner,
        "consolidator": consolidator,
        "research": research,
        "answer": answer,
    }


def test_config() -> AdaMemConfig:
    return AdaMemConfig(
        working_capacity_per_participant=5,
        consolidation_size=5,
        llm_modules=LLMModulesConfig(),
        semantic_toolkit=SemanticToolkitConfig(
            embedding=EmbeddingBackendConfig(backend="mem0"),
            clustering=ClusteringBackendConfig(backend="similarity"),
        ),
    )


class TemporalParserTests(unittest.TestCase):
    def test_childhood_stays_unresolved(self):
        parser = DateparserTemporalParser()
        result = parser.parse("小时候我喜欢画画", datetime(2026, 3, 24, tzinfo=timezone.utc))
        self.assertEqual(result[0], ["childhood"])
        self.assertIsNone(result[1])
        self.assertEqual(result[2]["type"], "childhood")

    def test_recent_chinese_marker_is_recognized(self):
        parser = DateparserTemporalParser()
        result = parser.parse("我最近在学日语", datetime(2026, 3, 24, tzinfo=timezone.utc))
        self.assertEqual(result[2]["type"], "vague_time")


class ParticipantResolverTests(unittest.TestCase):
    def test_ambiguous_query_returns_candidates(self):
        resolver = ParticipantResolver(llm_router=type("Router", (), {"generate": staticmethod(lambda *args, **kwargs: build_llm_overrides()["resolver"](kwargs["prompt"]))})())
        resolution = resolver.resolve("他后来去哪了？", {"self_user", "assistant", "Alice", "Bob"})
        self.assertTrue(resolution.is_ambiguous)
        self.assertEqual(resolution.candidates[:2], ["Bob", "Alice"])
        self.assertEqual(resolution.resolution_mode, "ambiguous")

    def test_recent_turn_context_can_disambiguate_target(self):
        resolver = ParticipantResolver(llm_router=type("Router", (), {"generate": staticmethod(lambda *args, **kwargs: build_llm_overrides()["resolver"](kwargs["prompt"]))})())
        resolution = resolver.resolve(
            "他后来去哪了？",
            {"self_user", "assistant", "Alice", "Bob"},
            recent_turns=[{"participant_id": "Bob", "summary": "Bob talked about Kyoto."}],
        )
        self.assertEqual(resolution.resolved_participant, "Bob")
        self.assertFalse(resolution.is_ambiguous)


class PlannerTests(unittest.TestCase):
    def test_temporal_plan_includes_graph_expansion(self):
        planner = LLMRetrievalPlanner(llm_router=type("Router", (), {"generate": staticmethod(lambda *args, **kwargs: build_llm_overrides()["planner"](kwargs["prompt"]))})())
        resolver = ParticipantResolver(llm_router=type("Router", (), {"generate": staticmethod(lambda *args, **kwargs: build_llm_overrides()["resolver"](kwargs["prompt"]))})())
        plan = planner.build(
            "昨天去京都之后发生了什么？",
            resolution=resolver.resolve("我昨天去了京都", {"self_user", "assistant"}),
            known_participants={"self_user", "assistant"},
            recent_turns=[{"participant_id": "self_user", "summary": "Went to Kyoto yesterday."}],
        )
        self.assertTrue(plan.use_graph)
        self.assertTrue(plan.need_temporal_reasoning)
        self.assertIn("Kyoto", plan.graph_seed_entities)


class FusionTests(unittest.TestCase):
    def test_fusion_preserves_base_score_and_sets_final_score(self):
        plan = RetrievalPlan(
            target_participant="self_user",
            query_type="preference",
            use_working=True,
            use_episodic=True,
            use_abstraction=True,
            use_persona=True,
            use_semantic=True,
            use_graph=False,
            target_candidates=["self_user"],
            fusion_weights={"semantic": 0.55, "graph": 0.15, "recency": 0.10, "persona": 0.10, "participant": 0.10},
        )
        item = EvidenceItem(source="persona", content="self_user response_style: concise", score=0.6, participant_id="self_user", metadata={"stability": 0.9})
        ranked = SimpleEvidenceFusion().rank([item], plan)
        self.assertEqual(ranked[0].score, 0.6)
        self.assertGreater(ranked[0].final_score, ranked[0].score)


class GraphPropagationTests(unittest.TestCase):
    def test_graph_multi_hop_propagation_adds_path_metadata(self):
        store = AdaMemStore(FakeMemory(), graph_backend=FakeGraphBackend())
        retriever = AdaMemRetriever(
            store,
            AdaMemOrchestrator(FakeMemory(), config=test_config(), normalizer=FakeNormalizer(), llm_overrides=build_llm_overrides()).working_memory,
        )
        plan = RetrievalPlan(
            target_participant="self_user",
            query_type="temporal",
            use_working=False,
            use_episodic=False,
            use_abstraction=False,
            use_persona=False,
            use_semantic=False,
            use_graph=True,
            target_candidates=["self_user"],
            graph_hops=2,
            graph_topk=2,
            graph_seed_entities=["Kyoto"],
        )
        evidence = retriever.retrieve("What happened before Osaka?", plan=plan, user_id="u1")
        self.assertTrue(evidence)
        self.assertTrue(any(item.metadata.get("edge_path") for item in evidence))
        self.assertTrue(any(item.metadata.get("relation_chain_summary") for item in evidence))
        self.assertTrue(any(item.metadata.get("expansion_reason") in {"participant_centric_graph_expansion", "compressed_relation_aware_path"} for item in evidence))


class OrchestratorSmokeTests(unittest.TestCase):
    def test_ingest_and_answer_detailed(self):
        memory = FakeMemory()
        orchestrator = AdaMemOrchestrator(memory, config=test_config(), normalizer=FakeNormalizer(), llm_overrides=build_llm_overrides())
        for text in [
            "I like concise replies.",
            "I visited Kyoto last year.",
            "Kyoto temples were great.",
            "I still prefer concise answers.",
            "Travel memories stick with me.",
        ]:
            orchestrator.ingest_turn({"role": "user", "content": text}, user_id="u1", session_id="s1")

        result = orchestrator.answer_detailed("What do I prefer?", user_id="u1")
        self.assertGreater(result.confidence, 0.0)
        self.assertTrue(result.used_evidence)
        self.assertIn("concise", result.answer_text.lower())
        self.assertTrue(result.citations)
        self.assertTrue(any("Research Agent" in note for note in result.notes))
        self.assertTrue(any("Working Agent" in note for note in result.notes))


class StructuredRepairTests(unittest.TestCase):
    def test_router_repairs_missing_episode_action(self):
        router = StructuredLLMRouter(
            modules=LLMModulesConfig(consolidator=LLMModuleConfig()),
            overrides={"consolidator": lambda prompt: {"episodes": [{"title": "ep", "summary": "s"}]}},
        )
        payload = router.generate(
            "consolidator",
            schema={
                "type": "object",
                "properties": {
                    "episodes": {
                        "type": "array",
                        "items": {"type": "object", "required": ["action"], "properties": {"action": {"type": "string"}}},
                    }
                },
                "required": ["episodes"],
            },
            prompt="Generate only episodic updates.",
        )
        self.assertEqual(payload["episodes"][0]["action"], "ADD")

    def test_router_repairs_list_payload_for_episodes(self):
        router = StructuredLLMRouter(
            modules=LLMModulesConfig(consolidator=LLMModuleConfig()),
            overrides={"consolidator": lambda prompt: [{"action": "ADD", "title": "ep", "summary": "s"}]},
        )
        payload = router.generate(
            "consolidator",
            schema={"type": "object", "properties": {"episodes": {"type": "array"}}, "required": ["episodes"]},
            prompt="Generate only episodic updates.",
        )
        self.assertIn("episodes", payload)
        self.assertEqual(len(payload["episodes"]), 1)

    def test_non_timeout_failure_adds_observation_to_retry_prompt(self):
        seen_prompts = []

        def flaky(prompt: str):
            seen_prompts.append(prompt)
            if len(seen_prompts) == 1:
                return {"wrong": "bad-shape"}
            return {"episodes": [{"action": "ADD", "title": "ep", "summary": "s"}]}

        router = StructuredLLMRouter(
            modules=LLMModulesConfig(consolidator=LLMModuleConfig(max_retries=2, retry_backoff_seconds=0.0)),
            overrides={"consolidator": flaky},
        )
        payload = router.generate(
            "consolidator",
            schema={"type": "object", "properties": {"episodes": {"type": "array"}}, "required": ["episodes"]},
            prompt="Generate only episodic updates.",
        )
        self.assertIn("episodes", payload)
        self.assertEqual(len(seen_prompts), 2)
        self.assertIn("Previous attempt failed", seen_prompts[1])
        self.assertIn("observation_error_type=ValueError", seen_prompts[1])

    def test_router_repairs_alias_field_for_episodes(self):
        router = StructuredLLMRouter(
            modules=LLMModulesConfig(consolidator=LLMModuleConfig()),
            overrides={"consolidator": lambda prompt: {"results": [{"action": "ADD", "title": "ep", "summary": "s"}]}},
        )
        payload = router.generate(
            "consolidator",
            schema={"type": "object", "properties": {"episodes": {"type": "array"}}, "required": ["episodes"]},
            prompt="Generate only episodic updates.",
        )
        self.assertIn("episodes", payload)
        self.assertEqual(len(payload["episodes"]), 1)


class MemoryEvolutionTests(unittest.TestCase):
    def test_consolidator_emits_event_and_preference_updates(self):
        normalizer = FakeNormalizer()
        turns = [
            normalizer.normalize({"role": "user", "content": "I like concise replies and concise answers."}, user_id="u1", session_id="s1", participant_id="self_user"),
            normalizer.normalize({"role": "user", "content": "I visited Kyoto and Kyoto temples were great."}, user_id="u1", session_id="s1", participant_id="self_user"),
        ]
        consolidator = SimpleConsolidator(llm_router=type("Router", (), {"generate": staticmethod(lambda *args, **kwargs: build_llm_overrides()["consolidator"](kwargs["prompt"]))})())
        result = consolidator.consolidate([turn.to_working_item() for turn in turns], user_id="u1", participant_id="self_user")
        abstraction_kinds = {episode.abstraction_kind for episode in result.episodes}
        self.assertIn("event_overview", abstraction_kinds)
        self.assertIn("preference", abstraction_kinds)
        self.assertTrue(result.persona_updates)
        self.assertEqual(result.persona_updates[0].status, "active")


class AnsweringTests(unittest.TestCase):
    def test_answer_generator_requires_citations(self):
        generator = SimpleAnswerGenerator(llm_router=type("Router", (), {"generate": staticmethod(lambda *args, **kwargs: build_llm_overrides()["answer"](kwargs["prompt"]))})())
        plan = RetrievalPlan(
            target_participant="self_user",
            query_type="preference",
            use_working=True,
            use_episodic=True,
            use_abstraction=True,
            use_persona=True,
            use_semantic=True,
            use_graph=False,
            target_candidates=["self_user"],
        )
        evidence = [
            EvidenceItem(
                source="persona",
                content="self_user response_style: concise",
                score=0.7,
                final_score=0.8,
                participant_id="self_user",
                metadata={"evidence_id": "p1"},
            ),
        ]
        result = generator.generate("What do I prefer?", evidence, plan)
        self.assertTrue(result.citations)
        self.assertTrue(result.used_evidence)
        self.assertIn(result.citations[0], result.answer_text)

    def test_structured_router_retries_up_to_five_times(self):
        attempts = {"count": 0}

        def flaky(prompt: str):
            attempts["count"] += 1
            if attempts["count"] < 5:
                raise ValueError("invalid json")
            return {
                "resolved_participant": "self_user",
                "candidates": ["self_user"],
                "is_ambiguous": False,
                "confidence": 0.9,
                "resolution_mode": "self",
                "target_conflicts": [],
            }

        router = StructuredLLMRouter(modules=LLMModulesConfig(resolver=LLMModuleConfig(max_retries=5)), overrides={"resolver": flaky})
        payload = router.generate(
            "resolver",
            schema={"type": "object", "required": ["resolved_participant"], "properties": {"resolved_participant": {"type": ["string", "null"]}}},
            prompt="query=我喜欢简洁回答",
        )
        self.assertEqual(payload["resolved_participant"], "self_user")
        self.assertEqual(attempts["count"], 5)

    def test_structured_router_retries_when_schema_is_wrong(self):
        attempts = {"count": 0}

        def flaky_schema(prompt: str):
            attempts["count"] += 1
            if attempts["count"] < 3:
                return {"resolved_participant": 3}
            return {
                "resolved_participant": "self_user",
                "candidates": ["self_user"],
                "is_ambiguous": False,
                "confidence": 0.9,
                "resolution_mode": "self",
                "target_conflicts": [],
            }

        router = StructuredLLMRouter(modules=LLMModulesConfig(resolver=LLMModuleConfig(max_retries=5)), overrides={"resolver": flaky_schema})
        payload = router.generate(
            "resolver",
            schema={"type": "object", "required": ["resolved_participant"], "properties": {"resolved_participant": {"type": ["string", "null"]}}},
            prompt="query=我喜欢简洁回答",
        )
        self.assertEqual(payload["resolved_participant"], "self_user")
        self.assertEqual(attempts["count"], 3)

    def test_research_and_working_agents_collaborate(self):
        memory = FakeMemory()
        orchestrator = AdaMemOrchestrator(memory, config=test_config(), normalizer=FakeNormalizer(), llm_overrides=build_llm_overrides())
        for text in [
            "I like concise replies.",
            "I visited Kyoto last year.",
            "Kyoto temples were great.",
            "I still prefer concise answers.",
            "Travel memories stick with me.",
        ]:
            orchestrator.ingest_turn({"role": "user", "content": text}, user_id="u1", session_id="s1")

        plan = orchestrator.build_plan("What do I prefer?")
        research = ResearchAgent(orchestrator.retriever, orchestrator.fusion, orchestrator.llm_router).investigate("What do I prefer?", plan=plan, user_id="u1")
        result = WorkingAgent(SimpleAnswerGenerator(orchestrator.llm_router)).respond("What do I prefer?", plan=plan, research_report=research)
        self.assertTrue(research.notes)
        self.assertGreaterEqual(research.rounds_completed, 1)
        self.assertTrue(result.used_evidence)
        self.assertTrue(result.citations)


if __name__ == "__main__":
    unittest.main()
