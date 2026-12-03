"""LUCID - Mathematical Integrity for SISR Datasets.

A dataset filtering pipeline that prioritizes technical signal quality
over human-perception metrics for super-resolution training.
"""

__version__ = "3.1.2"

# Lazy imports: only load torch-dependent modules when actually needed.
# This allows `import lucid` to succeed in environments without torch
# (e.g., CI runners that only run non-torch tests).
_LAZY_EXPORTS = {
    "run_pipeline": ".pipeline",
    "ensure_model_downloaded": ".models",
    "get_default_model_path": ".models",
}


def __getattr__(name: str):
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module, __name__), name)
    globals()[name] = value  # cache for subsequent lookups
    return value


def __dir__():
    return sorted(set(list(globals().keys()) + list(_LAZY_EXPORTS)))
