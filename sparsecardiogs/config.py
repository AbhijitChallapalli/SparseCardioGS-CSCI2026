"""YAML configuration loading with portable environment-variable expansion."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

_ENVIRONMENT_VARIABLE = re.compile(
    r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}"
    r"|(?P<plain>[A-Za-z_][A-Za-z0-9_]*))"
)


def read_dotenv(path: str | Path) -> dict[str, str]:
    """Read a small, dependency-free dotenv file without changing ``os.environ``."""

    values: dict[str, str] = {}
    dotenv_path = Path(path)
    if not dotenv_path.is_file():
        return values
    with dotenv_path.open(encoding="utf-8-sig") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            name, separator, value = line.partition("=")
            name = name.strip()
            if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError(f"Malformed dotenv line {line_number} in {dotenv_path}")
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            values[name] = value
    return values


def _project_root(config_path: Path) -> Path:
    for candidate in (config_path.parent, *config_path.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return config_path.parent


def local_environment(config_path: str | Path) -> dict[str, str]:
    """Combine optional project ``.env.local`` defaults with the process environment."""

    path = Path(config_path).resolve()
    dotenv = read_dotenv(_project_root(path) / ".env.local")
    return {**dotenv, **os.environ}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml_hierarchy(path: Path, active: tuple[Path, ...] = ()) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in active:
        chain = " -> ".join(str(item) for item in (*active, resolved))
        raise ValueError(f"Cyclic configuration inheritance: {chain}")
    with resolved.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Top-level configuration must be a mapping: {resolved}")
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError(f"Configuration extends must be one relative file path: {resolved}")
    parent_path = (resolved.parent / parent).resolve()
    inherited = _load_yaml_hierarchy(parent_path, (*active, resolved))
    return _deep_merge(inherited, raw)


def expand_environment(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Recursively expand ``$NAME`` and ``${NAME}`` in configuration strings.

    Undefined variables are left untouched. This makes configurations inspectable on a
    laptop even when an HPC-only variable has not been defined.
    """

    if env is None:
        variables: Mapping[str, str] = dict(os.environ)
        if "HOME" not in variables:
            variables = {**variables, "HOME": str(Path.home())}
    else:
        variables = env

    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name = match.group("braced") or match.group("plain")
            resolved = variables.get(name)
            if resolved:
                return resolved
            default = match.group("default")
            if default is not None:
                return expand_environment(default, variables)
            return match.group(0)

        return _ENVIRONMENT_VARIABLE.sub(replace, value)
    if isinstance(value, list):
        return [expand_environment(item, variables) for item in value]
    if isinstance(value, tuple):
        return tuple(expand_environment(item, variables) for item in value)
    if isinstance(value, dict):
        return {key: expand_environment(item, variables) for key, item in value.items()}
    return value


def load_config(path: str | Path, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Load an inherited YAML profile and expand process or local dotenv variables."""

    config_path = Path(path).expanduser()
    raw = _load_yaml_hierarchy(config_path)
    variables = local_environment(config_path) if env is None else env
    if env is None and "HOME" not in variables:
        variables = {**variables, "HOME": str(Path.home())}
    resolved = expand_environment(raw, variables)
    loss = resolved.get("loss") if isinstance(resolved, dict) else None
    if isinstance(loss, dict) and "spatial_weight" in loss:
        spatial = loss.setdefault("spatial", {})
        spatial.setdefault("reduction", "weighted_sum")
        spatial.setdefault("epsilon", 1e-8)
    return resolved
