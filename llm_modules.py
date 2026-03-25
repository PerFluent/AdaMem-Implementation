from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol

from .dashscope import DashScopeOpenAICompatConfig, build_openai_compatible_client


class JsonObjectGenerator(Protocol):
    def __call__(self, prompt: str) -> Dict[str, Any]: ...


class StructuredGenerationError(ValueError):
    def __init__(self, message: str, *, raw_payload: Any = None):
        super().__init__(message)
        self.raw_payload = raw_payload


@dataclass(slots=True)
class LLMModuleConfig:
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    system_prompt: str = ""
    max_retries: int = 5
    timeout_seconds: float = 300.0
    retry_backoff_seconds: float = 0.5


@dataclass(slots=True)
class LLMModulesConfig:
    planner: LLMModuleConfig = field(default_factory=LLMModuleConfig)
    resolver: LLMModuleConfig = field(default_factory=LLMModuleConfig)
    research: LLMModuleConfig = field(default_factory=LLMModuleConfig)
    answer: LLMModuleConfig = field(default_factory=LLMModuleConfig)
    consolidator: LLMModuleConfig = field(default_factory=LLMModuleConfig)


class StructuredLLMRouter:
    def __init__(
        self,
        *,
        defaults: Optional[DashScopeOpenAICompatConfig] = None,
        modules: Optional[LLMModulesConfig] = None,
        overrides: Optional[Mapping[str, JsonObjectGenerator]] = None,
    ):
        self.defaults = defaults or DashScopeOpenAICompatConfig()
        self.modules = modules or LLMModulesConfig()
        self.overrides = dict(overrides or {})
        self._generators: Dict[str, JsonObjectGenerator] = {}

    def generate(self, module_name: str, *, schema: Dict[str, Any], prompt: str) -> Dict[str, Any]:
        generator = self.overrides.get(module_name) or self._generators.get(module_name)
        module_config = getattr(self.modules, module_name, None)
        if module_config is None:
            raise ValueError(f"Unknown LLM module: {module_name}")
        if generator is None:
            generator = build_structured_json_generator(
                schema=schema,
                system_prompt=module_config.system_prompt,
                config=self._module_dashscope_config(module_config),
            )
            self._generators[module_name] = generator
        max_retries = max(1, int(module_config.max_retries or 1))
        last_error: Optional[Exception] = None
        retry_prompt = prompt
        for attempt in range(1, max_retries + 1):
            try:
                if _debug_enabled():
                    _debug_log(
                        f"[LLM:{module_name}] attempt {attempt}/{max_retries} prompt={_truncate(retry_prompt, 400)}"
                    )
                result = self._invoke_with_timeout(generator, retry_prompt, timeout_seconds=float(module_config.timeout_seconds or 60.0))
                result = _repair_payload_for_schema(result, schema)
                if not isinstance(result, dict):
                    raise ValueError(f"LLM module {module_name} must return a JSON object.")
                _validate_payload_against_schema(result, schema, path=f"{module_name}_response")
                if _debug_enabled():
                    _debug_log(
                        f"[LLM:{module_name}] structured_response={json.dumps(result, ensure_ascii=False)}"
                    )
                return result
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if _debug_enabled():
                    _debug_log(f"[LLM:{module_name}] error={type(exc).__name__}: {exc}")
                if attempt == max_retries:
                    break
                if not isinstance(exc, TimeoutError):
                    retry_prompt = _augment_prompt_with_observation(prompt, exc, attempt=attempt)
                time.sleep(max(0.0, float(module_config.retry_backoff_seconds or 0.0)) * (2 ** (attempt - 1)))
        raise ValueError(f"LLM module {module_name} failed after {max_retries} attempts: {last_error}") from last_error

    def _module_dashscope_config(self, config: LLMModuleConfig) -> DashScopeOpenAICompatConfig:
        return DashScopeOpenAICompatConfig(
            default_model=config.model or self.defaults.default_model,
            default_base_url=config.base_url or self.defaults.default_base_url,
            explicit_api_key=config.api_key or self.defaults.explicit_api_key,
            explicit_base_url=config.base_url or self.defaults.explicit_base_url,
            explicit_model=config.model or self.defaults.explicit_model,
        )

    def _invoke_with_timeout(self, generator: JsonObjectGenerator, prompt: str, *, timeout_seconds: float) -> Dict[str, Any]:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(generator, prompt)
            try:
                return future.result(timeout=max(0.1, timeout_seconds))
            except FutureTimeoutError as exc:
                future.cancel()
                raise TimeoutError(f"Structured LLM call timed out after {timeout_seconds} seconds.") from exc


def build_structured_json_generator(
    *,
    schema: Dict[str, Any],
    system_prompt: str,
    config: Optional[DashScopeOpenAICompatConfig] = None,
) -> JsonObjectGenerator:
    try:
        import outlines
    except ImportError as exc:
        raise ImportError("Outlines is required to use structured LLM modules.") from exc

    cfg = config or DashScopeOpenAICompatConfig()
    client = build_openai_compatible_client(cfg)
    model = outlines.from_openai(client, model_name=cfg.model)
    generator = outlines.Generator(model, output_type=outlines.json_schema(schema))

    def _generate(prompt: str) -> Dict[str, Any]:
        content = generator(f"{system_prompt}\n\n{prompt}" if system_prompt else prompt)
        if isinstance(content, str):
            try:
                payload = _parse_json_relaxed(content)
            except Exception as exc:  # noqa: BLE001
                raise StructuredGenerationError(f"Failed to parse structured JSON: {exc}", raw_payload=content) from exc
        elif hasattr(content, "model_dump"):
            payload = content.model_dump()
        else:
            payload = json.loads(json.dumps(content))
        return payload

    return _generate


def _validate_payload_against_schema(payload: Any, schema: Dict[str, Any], *, path: str) -> None:
    schema_type = schema.get("type")
    allowed_types = schema_type if isinstance(schema_type, list) else [schema_type] if schema_type else []
    if allowed_types and not _matches_any_type(payload, allowed_types):
        raise ValueError(f"{path} expected type {allowed_types}, got {type(payload).__name__}.")

    if isinstance(payload, dict):
        required = schema.get("required", [])
        for key in required:
            if key not in payload:
                raise ValueError(f"{path} is missing required field '{key}'.")
        properties = schema.get("properties", {})
        for key, value in payload.items():
            child_schema = properties.get(key)
            if isinstance(child_schema, dict):
                _validate_payload_against_schema(value, child_schema, path=f"{path}.{key}")
        return

    if isinstance(payload, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(payload):
                _validate_payload_against_schema(item, item_schema, path=f"{path}[{index}]")


def _parse_json_relaxed(content: str) -> Any:
    text = str(content).strip()
    if not text:
        raise ValueError("Structured generator returned an empty payload.")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(1))


def _repair_payload_for_schema(payload: Any, schema: Dict[str, Any]) -> Any:
    required = [str(key) for key in schema.get("required", []) if key]
    if not required:
        return payload
    if len(required) != 1:
        return payload
    required_key = required[0]

    if isinstance(payload, list):
        if required_key in {"episodes", "persona_updates"}:
            return {required_key: payload}
        return payload

    if not isinstance(payload, dict):
        return payload

    if required_key in payload:
        return _repair_nested_required_fields(payload, schema)

    aliases = {
        "episodes": ["results", "items", "memories", "events", "episode_updates"],
        "persona_updates": ["results", "items", "personas", "updates"],
        "graph_update": ["result", "graph", "update", "graph_updates"],
    }
    for alias in aliases.get(required_key, []):
        if alias in payload:
            repaired = dict(payload)
            repaired[required_key] = repaired.pop(alias)
            return _repair_nested_required_fields(repaired, schema)

    list_fields = [key for key, value in payload.items() if isinstance(value, list)]
    if required_key in {"episodes", "persona_updates"} and len(list_fields) == 1:
        repaired = dict(payload)
        repaired[required_key] = repaired.pop(list_fields[0])
        return _repair_nested_required_fields(repaired, schema)

    if required_key == "graph_update" and not list_fields:
        return _repair_nested_required_fields({required_key: payload}, schema)

    return _repair_nested_required_fields(payload, schema)


def _repair_nested_required_fields(payload: Any, schema: Dict[str, Any]) -> Any:
    if not isinstance(payload, dict):
        return payload
    repaired = dict(payload)
    properties = schema.get("properties", {})
    episodes_schema = properties.get("episodes")
    persona_schema = properties.get("persona_updates")

    if isinstance(repaired.get("episodes"), list):
        repaired["episodes"] = [
            _repair_episode_item(item, episodes_schema.get("items", {}) if isinstance(episodes_schema, dict) else {})
            for item in repaired["episodes"]
        ]
    if isinstance(repaired.get("persona_updates"), list):
        repaired["persona_updates"] = [
            _repair_persona_item(item, persona_schema.get("items", {}) if isinstance(persona_schema, dict) else {})
            for item in repaired["persona_updates"]
        ]
    return repaired


def _repair_episode_item(item: Any, item_schema: Dict[str, Any]) -> Any:
    if not isinstance(item, dict):
        return item
    repaired = dict(item)
    if "action" not in repaired and "action" in set(item_schema.get("required", [])):
        repaired["action"] = "ADD"
    return repaired


def _repair_persona_item(item: Any, item_schema: Dict[str, Any]) -> Any:
    if not isinstance(item, dict):
        return item
    repaired = dict(item)
    if "action" not in repaired and "action" in set(item_schema.get("required", [])):
        repaired["action"] = "ADD"
    return repaired


def _augment_prompt_with_observation(base_prompt: str, exc: Exception, *, attempt: int) -> str:
    observation = [
        "",
        "Previous attempt failed. Retry with a corrected JSON response.",
        f"observation_attempt={attempt}",
        f"observation_error_type={type(exc).__name__}",
        f"observation_error={_truncate(str(exc), 400)}",
    ]
    raw_payload = getattr(exc, "raw_payload", None)
    if raw_payload is not None:
        observation.append(f"observation_raw_payload={_truncate(_stringify_payload(raw_payload), 600)}")
    observation.append("Return JSON only. Do not include markdown, prose, or explanatory text.")
    return f"{base_prompt}\n" + "\n".join(observation)


def _stringify_payload(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    try:
        return json.dumps(payload, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        return str(payload)


def _matches_any_type(value: Any, allowed_types: List[Any]) -> bool:
    normalized = [item for item in allowed_types if item is not None]
    if not normalized:
        return True
    for item in normalized:
        if item == "object" and isinstance(value, dict):
            return True
        if item == "array" and isinstance(value, list):
            return True
        if item == "string" and isinstance(value, str):
            return True
        if item == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if item == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if item == "boolean" and isinstance(value, bool):
            return True
        if item == "null" and value is None:
            return True
    return False


def _debug_enabled() -> bool:
    return os.getenv("ADAMEM_DEBUG_STRUCTURED", "").strip().lower() in {"1", "true", "yes", "on"}


def _debug_log(message: str) -> None:
    print(message, flush=True)


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."
