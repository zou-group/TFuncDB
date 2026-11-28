"""LLM-assisted layer (optional, opt-in, budget-capped).

Nothing here runs in the deterministic/smoke path. All entry points are gated by config flags
and produce logged, versioned, reviewable artifacts kept separate from curated config.
"""
