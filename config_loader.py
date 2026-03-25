from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, Optional


def load_yaml_file(path: str | Path) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to load YAML config files.") from exc

    resolved = Path(path)
    if not resolved.exists():
        return {}
    data = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML config at {resolved} must be a mapping.")
    return data


def dataclass_from_dict(cls: Any, payload: Optional[Dict[str, Any]]) -> Any:
    payload = payload or {}
    allowed = {item.name for item in fields(cls)}
    filtered = {key: value for key, value in payload.items() if key in allowed}
    return cls(**filtered)
