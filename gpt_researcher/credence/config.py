"""Credence integration config key definitions and defaults."""

from __future__ import annotations

# Config keys added to GPT-Researcher's BaseConfig / DEFAULT_CONFIG
CREDENCE_DEFAULTS = {
    "CREDENCE_ENABLED": False,
    "CREDENCE_STATE_PATH": ".credence_state.json",
    "CREDENCE_RETRIEVER_ROUTING": True,
    "CREDENCE_LLM_ROUTING": False,
    "CREDENCE_SEARCH_DEPTH_OPT": False,
    "CREDENCE_LATENCY_WEIGHT": 0.0,
    "CREDENCE_VERBOSE": False,
}


def get_credence_config(cfg) -> dict:
    """Extract credence-specific config from a GPT-Researcher Config object.

    Falls back to env vars, then to defaults.
    """
    import os

    result = {}
    for key, default in CREDENCE_DEFAULTS.items():
        # Try config attribute first (lowercase)
        val = getattr(cfg, key.lower(), None)
        if val is not None:
            result[key.lower()] = val
            continue

        # Try env var
        env_val = os.environ.get(key)
        if env_val is not None:
            if isinstance(default, bool):
                result[key.lower()] = env_val.lower() in ("true", "1", "yes", "on")
            elif isinstance(default, float):
                result[key.lower()] = float(env_val)
            else:
                result[key.lower()] = env_val
            continue

        result[key.lower()] = default

    return result
