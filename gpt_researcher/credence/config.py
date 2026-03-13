"""Credence integration config key definitions and defaults."""

from __future__ import annotations

from credence.inference.voi import ScoringRule

# Config keys added to GPT-Researcher's BaseConfig / DEFAULT_CONFIG
CREDENCE_DEFAULTS = {
    "CREDENCE_ENABLED": True,
    "CREDENCE_STATE_PATH": ".credence_state.json",
    "CREDENCE_RETRIEVER_ROUTING": True,
    "CREDENCE_LLM_ROUTING": True,
    "CREDENCE_SEARCH_DEPTH_OPT": True,
    "CREDENCE_EFFORT": 0.5,
    "CREDENCE_VERBOSE": False,
    "CREDENCE_FEEDBACK_JUDGING": True,
}


def derive_routing_params(effort: float) -> dict:
    """Derive consistent routing parameters from a single effort value.

    Args:
        effort: 0.0 (fast/cheap) to 1.0 (thorough/expensive)

    Returns:
        dict with 'scoring', 'cost_scale', and 'latency_weight' keys
    """
    effort = max(0.0, min(1.0, effort))
    U = 1.0
    scoring = ScoringRule(
        reward_correct=U,
        penalty_wrong=-U / 2,
        reward_abstain=0.0,
    )
    cost_scale = U * 50.0 * (1.0 - effort) ** 2
    latency_weight = U * 0.05 * (1.0 - effort) ** 2
    return {
        "scoring": scoring,
        "cost_scale": cost_scale,
        "latency_weight": latency_weight,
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

    # Backward compat: if old CREDENCE_LATENCY_WEIGHT is set, ignore it
    # (latency_weight is now derived from effort)
    result.pop("credence_latency_weight", None)

    return result
