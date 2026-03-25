from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

DEFAULT_DASHSCOPE_OPENAI_BASE_URL = "https://coding.dashscope.aliyuncs.com/v1"


def _load_env_files() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    current_dir = Path(__file__).resolve().parent
    candidates = [
        current_dir / ".env",
        current_dir.parent / ".env",
        Path.cwd() / ".env",
    ]
    for env_path in candidates:
        if env_path.exists():
            load_dotenv(env_path, override=False)


_load_env_files()


@dataclass(slots=True)
class DashScopeOpenAICompatConfig:
    api_key_env: str = "OPENAI_API_KEY"
    base_url_env: str = "OPENAI_BASE_URL"
    model_env: str = "OPENAI_MODEL"
    default_base_url: str = DEFAULT_DASHSCOPE_OPENAI_BASE_URL
    default_model: str = "qwen3-coder-plus"
    explicit_api_key: Optional[str] = None
    explicit_base_url: Optional[str] = None
    explicit_model: Optional[str] = None

    @property
    def api_key(self) -> Optional[str]:
        return self.explicit_api_key or os.getenv(self.api_key_env)

    @property
    def base_url(self) -> str:
        return self.explicit_base_url or os.getenv(self.base_url_env) or self.default_base_url

    @property
    def model(self) -> str:
        return self.explicit_model or os.getenv(self.model_env) or self.default_model

    def validate(self) -> None:
        if not self.api_key:
            raise ValueError(
                f"Missing API key. Set environment variable {self.api_key_env} before using DashScope helpers."
            )


def build_openai_compatible_client(config: Optional[DashScopeOpenAICompatConfig] = None) -> OpenAI:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("OpenAI SDK is required. Install `openai` to use DashScope helpers.") from exc

    config = config or DashScopeOpenAICompatConfig()
    config.validate()
    return OpenAI(api_key=config.api_key, base_url=config.base_url)


def build_outlines_openai_json_generator(
    *,
    system_prompt: str,
    config: Optional[DashScopeOpenAICompatConfig] = None,
):
    """Return a callable(prompt) -> json string backed by Outlines + DashScope."""
    try:
        import outlines
    except ImportError as exc:
        raise ImportError("Outlines is required. Install `outlines` to use the default normalizer.") from exc

    cfg = config or DashScopeOpenAICompatConfig()
    client = build_openai_compatible_client(cfg)
    model = outlines.from_openai(client, model_name=cfg.model)
    schema = {
        "type": "object",
        "properties": {
            "turn_id": {"type": ["string", "null"]},
            "role": {"type": ["string", "null"]},
            "utterance": {"type": ["string", "null"]},
            "canonical_utterance": {"type": ["string", "null"]},
            "summary": {"type": ["string", "null"]},
            "topics": {"type": "array", "items": {"type": "string"}},
            "facts": {"type": "array", "items": {"type": "object"}},
            "attributes": {"type": "array", "items": {"type": "object"}},
            "preferences": {"type": "array", "items": {"type": "object"}},
            "topic_snapshots": {"type": "array", "items": {"type": "object"}},
            "time_expressions": {"type": "array", "items": {"type": "string"}},
            "absolute_time": {"type": ["string", "null"]},
            "temporal_anchor": {"type": ["object", "null"]},
            "attitude": {},
            "reason": {},
            "speaker_name": {"type": ["string", "null"]},
            "target_entities": {"type": "array", "items": {"type": "object"}},
            "intent_signals": {"type": "array", "items": {"type": "string"}},
            "conversation_phase": {},
            "mentions": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "canonical_utterance",
            "summary",
            "topics",
            "facts",
            "attributes",
            "preferences",
            "topic_snapshots",
            "time_expressions",
            "temporal_anchor",
            "target_entities",
            "intent_signals",
            "mentions",
        ],
        "additionalProperties": True,
    }
    generator = outlines.Generator(model, output_type=outlines.json_schema(schema))

    def _to_json_string(value: Any) -> str:
        if isinstance(value, str):
            json.loads(value)
            return value
        if hasattr(value, "model_dump_json"):
            return value.model_dump_json()
        if hasattr(value, "model_dump"):
            return json.dumps(value.model_dump(), ensure_ascii=False)
        return json.dumps(value, ensure_ascii=False)

    def _generate(prompt: str) -> str:
        content = generator(f"{system_prompt}\n\n{prompt}")
        try:
            return _to_json_string(content)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"DashScope generator did not return valid JSON: {exc}") from exc

    return _generate
