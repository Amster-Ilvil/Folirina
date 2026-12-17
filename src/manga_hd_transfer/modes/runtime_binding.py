from __future__ import annotations


def bind_mode_runtime_config(config):
    """Return independent runtime state. No retired OCR renderer aliases survive."""
    return config.model_copy(deep=True) if hasattr(config, "model_copy") else config.copy(deep=True)
