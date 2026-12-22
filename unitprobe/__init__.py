"""unitprobe: a conformance harness for RL post-training frameworks.

Reads the exact per-token credit ∂L/∂logπ of each framework's real loss path on CPU,
at on-policy and off-policy probe points, under metamorphic batch transformations.
"""

from . import loader  # noqa: F401  (sets TORCHDYNAMO_DISABLE before torch import)
