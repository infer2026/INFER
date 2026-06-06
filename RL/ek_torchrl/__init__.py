"""
TorchRL-based implementation of ExploreKit agents (package: ek_torchrl).

Named ek_torchrl to avoid clashing with the PyPI ``torchrl`` library when RL/ is on sys.path.
"""

__all__ = [
    "TorchRLOuterEnvAgent",
    "TorchRLInnerEnvAgent",
]


def __getattr__(name: str):
    if name == "TorchRLOuterEnvAgent":
        from RL.ek_torchrl.TorchRLOuterEnvAgent import TorchRLOuterEnvAgent
        return TorchRLOuterEnvAgent
    if name == "TorchRLInnerEnvAgent":
        from RL.ek_torchrl.TorchRLInnerEnvAgent import TorchRLInnerEnvAgent
        return TorchRLInnerEnvAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
