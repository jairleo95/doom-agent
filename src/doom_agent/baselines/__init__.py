"""
Unified SOTA baseline adapters implementing the `BaseAgent` protocol.

Imports are resolved lazily so heavy optional frameworks (TensorFlow 1.x for DFP,
Sample Factory, or Arnold) are only loaded when explicitly requested.
"""

from importlib import import_module

_LAZY_EXPORTS = {
    "DreamerV3Adapter": ("doom_agent.baselines.dreamer", "DreamerV3Adapter"),
    "ArnoldAdapter": ("doom_agent.baselines.arnold", "ArnoldAdapter"),
    "DFPAdapter": ("doom_agent.baselines.dfp", "DFPAdapter"),
    "SampleFactoryAdapter": ("doom_agent.baselines.sample_factory", "SampleFactoryAdapter"),
    "RandomAdapter": ("doom_agent.baselines.random_agent", "RandomAdapter"),
    "MambaPPOAdapter": ("doom_agent.baselines.native_agents", "MambaPPOAdapter"),
    "PQNAdapter": ("doom_agent.baselines.native_agents", "PQNAdapter"),
    "R2IAdapter": ("doom_agent.baselines.native_agents", "R2IAdapter"),
    "TWISTERAdapter": ("doom_agent.baselines.native_agents", "TWISTERAdapter"),
    "EfficientZeroV2Adapter": ("doom_agent.baselines.native_agents", "EfficientZeroV2Adapter"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

