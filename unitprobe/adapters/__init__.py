"""Adapter registry.  Each adapter imports a pinned framework checkout (see frameworks.lock)."""

from __future__ import annotations

import importlib

_ADAPTERS = {
    "slime": ("unitprobe.adapters.slime", "SlimeAdapter"),
    "miles": ("unitprobe.adapters.miles", "MilesAdapter"),
    "verl": ("unitprobe.adapters.verl", "VerlAdapter"),
    "trl": ("unitprobe.adapters.trl", "TRLAdapter"),
    "prime-rl": ("unitprobe.adapters.prime_rl", "PrimeRLAdapter"),
    "skyrl": ("unitprobe.adapters.skyrl", "SkyRLAdapter"),
    "nemo-rl": ("unitprobe.adapters.nemo_rl", "NemoRLAdapter"),
    "openrlhf": ("unitprobe.adapters.openrlhf", "OpenRLHFAdapter"),
    "roll": ("unitprobe.adapters.roll", "ROLLAdapter"),
}


def available() -> list[str]:
    return list(_ADAPTERS)


def get(name: str):
    mod, cls = _ADAPTERS[name]
    return getattr(importlib.import_module(mod), cls)()
