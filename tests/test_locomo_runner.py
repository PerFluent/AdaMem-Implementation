import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from adadem.benchmarks.locomo_runner import (
    apply_runtime_env_overrides,
    build_mem0_memory,
    first_blocked_category,
    build_runtime_adadem_config,
    graph_backend_status_line,
    validate_runtime_prerequisites,
    contains_blocked_content,
    evidence_recall,
    locomo_f1,
    normalize_answer,
    ordered_session_names,
    should_skip_question,
    should_skip_turn,
)


class LoCoMoRunnerTests(unittest.TestCase):
    def test_build_mem0_memory_uses_runtime_embedding_defaults(self):
        class FakeMemory:
            config = None

            @classmethod
            def from_config(cls, config_dict):
                cls.config = config_dict
                return {"ok": True, "config": config_dict}

        memory = build_mem0_memory(
            FakeMemory,
            {
                "runtime": {
                    "embedding_api_model": "text-embedding-v4",
                    "embedding_api_key": "embed-key",
                    "embedding_api_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                }
            },
        )
        self.assertTrue(memory["ok"])
        self.assertEqual(FakeMemory.config["embedder"]["config"]["model"], "text-embedding-v4")
        self.assertEqual(FakeMemory.config["embedder"]["config"]["embedding_dims"], 1024)
        self.assertEqual(FakeMemory.config["vector_store"]["config"]["embedding_model_dims"], 1024)

    def test_ordered_session_names_is_chronological(self):
        conversation = {
            "session_10": [],
            "session_2": [],
            "session_1": [],
            "session_1_date_time": "x",
        }
        self.assertEqual(ordered_session_names(conversation), ["session_1", "session_2", "session_10"])

    def test_locomo_f1_handles_single_and_multi_answer(self):
        self.assertGreater(locomo_f1("7 May 2023", "7 May 2023", 2), 0.99)
        self.assertGreater(locomo_f1("red, blue", "red, blue", 1), 0.99)

    def test_evidence_recall_uses_turn_ids(self):
        self.assertEqual(evidence_recall(["D1:3", "D2:1"], {"D1:3"}), 0.5)

    def test_normalize_answer_removes_punctuation_and_articles(self):
        self.assertEqual(normalize_answer("The, Kyoto! Trip"), "kyoto trip")

    def test_runtime_env_overrides_set_openai_variables(self):
        apply_runtime_env_overrides(
            {
                "openai_api_key": "key-123",
                "openai_base_url": "https://example.com/v1",
                "openai_model": "test-model",
            }
        )
        import os

        self.assertEqual(os.getenv("OPENAI_API_KEY"), "key-123")
        self.assertEqual(os.getenv("OPENAI_BASE_URL"), "https://example.com/v1")
        self.assertEqual(os.getenv("OPENAI_MODEL"), "test-model")

    def test_runtime_config_can_reuse_openai_key_for_embedding(self):
        config = build_runtime_adadem_config(
            {"Alice", "Bob"},
            {
                "runtime": {
                    "openai_api_key": "key-123",
                    "openai_base_url": "https://example.com/v1",
                    "embedding_api_model": "text-embedding-v4",
                    "safety_prompt": "Keep outputs wholesome.",
                }
            },
        )
        self.assertEqual(config.semantic_toolkit.embedding.api_model, "text-embedding-v4")
        self.assertEqual(config.semantic_toolkit.embedding.api_key, "key-123")
        self.assertEqual(config.semantic_toolkit.embedding.api_base_url, "https://example.com/v1")
        self.assertIn("Keep outputs wholesome.", config.llm_modules.answer.system_prompt)

    def test_runtime_config_can_enable_graphiti(self):
        config = build_runtime_adadem_config(
            {"Alice", "Bob"},
            {
                "runtime": {
                    "graphiti_enabled": True,
                    "embedding_api_key": "embed-key",
                    "graphiti_uri": "bolt://localhost:7687",
                    "graphiti_user": "neo4j",
                    "graphiti_password": "secret",
                    "graphiti_group_id": "locomo",
                }
            },
        )
        self.assertIsNotNone(config.graphiti_config)
        self.assertEqual(config.graphiti_config.uri, "bolt://localhost:7687")
        self.assertEqual(config.graphiti_config.group_id, "locomo")

    def test_runtime_config_does_not_enable_graphiti_when_flag_is_false(self):
        config = build_runtime_adadem_config(
            {"Alice", "Bob"},
            {
                "runtime": {
                    "embedding_api_key": "embed-key",
                    "graphiti_enabled": False,
                    "graphiti_uri": "bolt://localhost:7687",
                    "graphiti_user": "neo4j",
                    "graphiti_password": "secret",
                }
            },
        )
        self.assertIsNone(config.graphiti_config)

    def test_validate_runtime_prerequisites_rejects_missing_graphiti_fields(self):
        with self.assertRaises(SystemExit):
            validate_runtime_prerequisites({"graphiti_enabled": True, "graphiti_uri": "bolt://localhost:7687"})

    def test_graph_backend_status_line_mentions_graphiti_when_enabled(self):
        line = graph_backend_status_line(
            {
                "graphiti_enabled": True,
                "graphiti_uri": "bolt://localhost:7687",
                "graphiti_group_id": "locomo",
            }
        )
        self.assertIn("Using Graphiti backend", line)
        self.assertIn("bolt://localhost:7687", line)

    def test_content_filter_detects_blocked_terms_case_insensitively(self):
        filters = {"enabled": True, "mode": "balanced", "blocked_terms": []}
        self.assertTrue(contains_blocked_content(["This mentions lgbtq rights"], filters))
        self.assertTrue(contains_blocked_content(["A Transgender story"], filters))
        self.assertFalse(contains_blocked_content(["Weekend hiking plan"], filters))

    def test_turn_and_question_filtering_use_blocked_terms(self):
        filters = {"enabled": True, "mode": "balanced", "blocked_terms": []}
        self.assertTrue(should_skip_turn({"text": "I joined an LGBTQ support group."}, filters))
        self.assertTrue(
            should_skip_question(
                {"question": "What transgender story did Caroline hear?", "answer": "A moving one."},
                filters,
            )
        )
        self.assertFalse(
            should_skip_question(
                {"question": "Where did they go for dinner?", "answer": "Kyoto."},
                filters,
            )
        )

    def test_filter_mode_categories_and_custom_terms(self):
        strict_filters = {"enabled": True, "mode": "strict", "blocked_terms": []}
        self.assertEqual(first_blocked_category(["They argued about the election."], strict_filters), "politics")
        self.assertEqual(first_blocked_category(["There was a shooting downtown."], strict_filters), "violence")
        custom_filters = {
            "enabled": True,
            "mode": "light",
            "blocked_terms": ["spoiler"],
            "extra_terms": {"uplift_only": ["bankruptcy"]},
        }
        self.assertEqual(first_blocked_category(["This contains a spoiler."], custom_filters), "custom")
        self.assertEqual(first_blocked_category(["The topic was bankruptcy."], custom_filters), "uplift_only")


if __name__ == "__main__":
    unittest.main()
