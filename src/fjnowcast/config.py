"""YAML configuration loading with explicit single-key command-line overrides."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any


def _parse_override(value: str) -> Any:
    try:
        import yaml

        return yaml.safe_load(value)
    except ImportError:
        lowered = value.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        try:
            return float(value) if "." in value else int(value)
        except ValueError:
            return value


def apply_overrides(config: Mapping[str, Any], overrides: Sequence[str] | None = None) -> dict[str, Any]:
    """Apply ``key=value`` overrides to a deep copy, supporting dotted keys."""

    result = deepcopy(dict(config))
    for item in overrides or ():
        if "=" not in item:
            raise ValueError(f"override must use key=value syntax: {item!r}")
        key, raw_value = item.split("=", 1)
        parts = [part for part in key.split(".") if part]
        if not parts:
            raise ValueError("override key cannot be empty")
        current: dict[str, Any] = result
        for part in parts[:-1]:
            if part not in current or not isinstance(current[part], dict):
                raise KeyError(f"unknown nested config key: {key}")
            current = current[part]
        if parts[-1] not in current:
            raise KeyError(f"unknown config key: {key}")
        current[parts[-1]] = _parse_override(raw_value)
    return result


def load_yaml_config(path: str | Path, overrides: Sequence[str] | None = None) -> dict[str, Any]:
    """Load a YAML mapping and apply only explicitly named keys."""

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("YAML configuration requires PyYAML") from exc
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise TypeError("top-level YAML config must be a mapping")
    return apply_overrides(data, overrides)


def save_resolved_config(config: Mapping[str, Any], path: str | Path) -> None:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("YAML configuration requires PyYAML") from exc
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(dict(config), sort_keys=False), encoding="utf-8")
