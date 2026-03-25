import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from adadem.consolidator import SimpleConsolidator
from adadem.normalizer import DashScopeOutlinesNormalizer, DateparserTemporalParser
from adadem.schemas import NormalizedTurn
from adadem.working_memory import InMemoryWorkingMemory


class TemporalParserUtf8Tests(unittest.TestCase):
    def test_recent_chinese_markers_are_recognized(self):
        parser = DateparserTemporalParser()
        result = parser.parse("我最近在学日语", datetime(2026, 3, 24, tzinfo=timezone.utc))
        self.assertEqual(result[2]["type"], "vague_time")


class NormalizerQualityTests(unittest.TestCase):
    def test_mentions_filter_removes_fillers(self):
        generator = lambda prompt: json.dumps(
            {
                "summary": "Gina likes contemporary dance and visited Kyoto yesterday.",
                "topics": ["dance"],
                "facts": [],
                "attributes": [],
                "preferences": [],
                "mentions": ["Yeah", "Sorry", "Gina", "Kyoto"],
                "target_entities": [],
                "time_expressions": ["yesterday"],
                "absolute_time": "2026-03-24",
                "temporal_anchor": {
                    "type": "yesterday",
                    "raw": ["yesterday"],
                    "resolved_to": "2026-03-24",
                    "confidence": 0.9,
                },
            }
        )
        normalizer = DashScopeOutlinesNormalizer(generator=generator)
        turn = normalizer.normalize(
            {"role": "user", "content": "Yeah, I like contemporary dance and I visited Kyoto yesterday.", "name": "Gina"},
            user_id="u1",
            session_id="s1",
            participant_id="Gina",
        )
        self.assertIn("Gina", turn.mentions)
        self.assertIn("Kyoto", turn.mentions)
        self.assertNotIn("Yeah", turn.mentions)
        self.assertNotIn("Sorry", turn.mentions)

    def test_heuristics_fill_empty_fact_and_preference_slots(self):
        generator = lambda prompt: json.dumps(
            {
                "summary": "The speaker likes concise replies and visited Kyoto.",
                "topics": ["style", "travel"],
                "facts": [],
                "attributes": [],
                "preferences": [],
                "mentions": [],
                "target_entities": [],
                "time_expressions": [],
                "absolute_time": None,
                "temporal_anchor": {},
            }
        )
        normalizer = DashScopeOutlinesNormalizer(generator=generator)
        turn = normalizer.normalize(
            {"role": "user", "content": "I like concise replies and I visited Kyoto.", "name": "Alice"},
            user_id="u1",
            session_id="s1",
            participant_id="Alice",
        )
        self.assertTrue(turn.preferences)
        self.assertTrue(turn.facts)

    def test_persona_and_stability_signals_are_emitted(self):
        generator = lambda prompt: json.dumps(
            {
                "summary": "Jon says dancing has been his passion since childhood.",
                "topics": ["dance"],
                "facts": [],
                "attributes": [],
                "preferences": [],
                "persona_signals": [],
                "stability_signals": [],
                "mentions": [],
                "target_entities": [],
                "time_expressions": [],
                "absolute_time": None,
                "temporal_anchor": {},
            }
        )
        normalizer = DashScopeOutlinesNormalizer(generator=generator)
        turn = normalizer.normalize(
            {"role": "user", "content": "I've been into dancing since I was a kid and it's been my passion and escape.", "name": "Jon"},
            user_id="u1",
            session_id="s1",
            participant_id="Jon",
        )
        self.assertTrue(turn.persona_signals)
        self.assertTrue(turn.stability_signals)


class WorkingMemoryTriggerTests(unittest.TestCase):
    def test_consolidation_uses_consolidation_size(self):
        memory = InMemoryWorkingMemory(capacity_per_participant=20, consolidation_size=5)
        for index in range(4):
            memory.append(
                NormalizedTurn(
                    turn_id=f"t{index}",
                    session_id="s1",
                    user_id="u1",
                    participant_id="self_user",
                    role="user",
                    utterance="hello",
                    canonical_utterance="hello",
                    summary="hello",
                )
            )
        self.assertFalse(memory.should_consolidate("self_user"))
        memory.append(
            NormalizedTurn(
                turn_id="t5",
                session_id="s1",
                user_id="u1",
                participant_id="self_user",
                role="user",
                utterance="hello",
                canonical_utterance="hello",
                summary="hello",
            )
        )
        self.assertTrue(memory.should_consolidate("self_user"))


class ConsolidatorPromptTests(unittest.TestCase):
    def test_compact_prompt_truncates_and_omits_empty_fields(self):
        turn = NormalizedTurn(
            turn_id="t1",
            session_id="s1",
            user_id="u1",
            participant_id="self_user",
            role="user",
            utterance="A" * 260,
            canonical_utterance="A" * 260,
            summary="B" * 220,
            topics=["dance"],
        )
        consolidator = SimpleConsolidator(llm_router=None)  # type: ignore[arg-type]
        prompt = consolidator._build_episode_prompt(  # noqa: SLF001
            segment=[consolidator._compact_turn(turn.to_working_item())],  # noqa: SLF001
            user_id="u1",
            participant_id="self_user",
        )
        self.assertIn("...", prompt)
        self.assertIn('"topics": ["dance"]', prompt)
        self.assertNotIn('"facts": []', prompt)
        self.assertNotIn('"preferences": []', prompt)

    def test_persona_signal_summary_promotes_candidate_when_supported(self):
        turn = NormalizedTurn(
            turn_id="t1",
            session_id="s1",
            user_id="u1",
            participant_id="self_user",
            role="user",
            utterance="Dance is my top pick and has been my passion since I was a kid.",
            canonical_utterance="Dance is my top pick and has been my passion since I was a kid.",
            summary="Strong long-term dance preference.",
            preferences=[{"aspect": "preference", "value": "dance", "canonical_value": "dance"}],
            persona_signals=[{"signal_type": "favorite_preference", "aspect": "preference", "value": "dance", "confidence": 0.8}],
            stability_signals=[{"signal_type": "duration_childhood", "aspect": "preference", "confidence": 0.9}],
        )
        consolidator = SimpleConsolidator(llm_router=None)  # type: ignore[arg-type]
        summary = consolidator._persona_signal_summary([consolidator._compact_turn(turn.to_working_item())])  # noqa: SLF001
        self.assertEqual(summary[0]["suggested_status"], "active")

    def test_episode_builder_coerces_string_facts_and_preferences(self):
        turn = NormalizedTurn(
            turn_id="t1",
            session_id="s1",
            user_id="u1",
            participant_id="Gina",
            role="user",
            utterance="I use dance for stress relief.",
            canonical_utterance="I use dance for stress relief.",
            summary="Gina uses dance for stress relief.",
        )
        consolidator = SimpleConsolidator(llm_router=None)  # type: ignore[arg-type]
        episode = consolidator._build_episode(  # noqa: SLF001
            {
                "action": "ADD",
                "title": "Dance",
                "summary": "Stress relief through dance.",
                "facts": ["Gina uses dance for stress relief"],
                "preferences": ["contemporary dance"],
            },
            user_id="u1",
            participant_id="Gina",
            segment=[turn.to_working_item()],
        )
        self.assertEqual(episode.facts[0]["value"], "Gina uses dance for stress relief")
        self.assertEqual(episode.preferences[0]["canonical_value"], "contemporary dance")


if __name__ == "__main__":
    unittest.main()
