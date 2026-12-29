"""Shared result bundle and mathematical helpers for multi-modal adapters."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .types import (
    PredictiveResidualRecord,
    ReusableAbstraction,
    SourceLinkedObservation,
    StructuralNode,
    StructuralRelationship,
    UncertaintyRecord,
)


@dataclass(slots=True)
class AdapterBundle:
    """Geometry-preserving output emitted by any modality adapter."""

    modality: str
    source_uri: str
    source_revision: str
    nodes: list[StructuralNode] = field(default_factory=list)
    relationships: list[StructuralRelationship] = field(default_factory=list)
    observations: list[SourceLinkedObservation] = field(default_factory=list)
    uncertainties: list[UncertaintyRecord] = field(default_factory=list)
    residuals: list[PredictiveResidualRecord] = field(default_factory=list)
    abstractions: list[ReusableAbstraction] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def shannon_entropy_from_counts(counts: list[int] | dict[Any, int]) -> float:
    """Compute exact base-2 Shannon entropy from non-negative integer counts."""
    values = list(counts.values()) if isinstance(counts, dict) else counts
    total = sum(v for v in values if v > 0)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in values:
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return max(0.0, entropy)


def tile_statistics(patch: list[list[float]]) -> dict[str, float]:
    """Compute exact mean, variance, std, min, max, edge gradient, and entropy."""
    height = len(patch)
    width = len(patch[0]) if height else 0
    if height == 0 or width == 0:
        return {
            "mean": 0.0,
            "variance": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "edge_energy": 0.0,
            "entropy": 0.0,
            "pixel_count": 0.0,
        }
    flat = [float(patch[y][x]) for y in range(height) for x in range(width)]
    count = len(flat)
    mean = sum(flat) / count
    variance = sum((v - mean) ** 2 for v in flat) / count
    std = math.sqrt(variance)
    vmin = min(flat)
    vmax = max(flat)

    # 4-neighbor gradient magnitude (edge energy)
    grad_sum = 0.0
    grad_count = 0
    for y in range(height):
        row = patch[y]
        for x in range(width):
            val = float(row[x])
            if x + 1 < width:
                grad_sum += abs(float(row[x + 1]) - val)
                grad_count += 1
            if y + 1 < height:
                grad_sum += abs(float(patch[y + 1][x]) - val)
                grad_count += 1
    edge_energy = grad_sum / grad_count if grad_count else 0.0

    # Quantize into 16 bins over [0, 255] (or dynamic range if outside [0, 255])
    lo = 0.0 if vmin >= 0.0 and vmax <= 255.0 else vmin
    hi = 255.0 if vmin >= 0.0 and vmax <= 255.0 else vmax
    span = hi - lo if hi > lo else 1.0
    bins = [0] * 16
    for v in flat:
        idx = int(clamp((v - lo) / span, 0.0, 0.999999) * 16)
        bins[idx] += 1
    entropy = shannon_entropy_from_counts(bins)

    return {
        "mean": mean,
        "variance": variance,
        "std": std,
        "min": vmin,
        "max": vmax,
        "edge_energy": edge_energy,
        "entropy": entropy,
        "pixel_count": float(count),
    }


def make_obs_id(modality: str, node_id: str, revision: int, suffix: str = "") -> str:
    base = f"obs:{modality}:{node_id}:r{revision}"
    return f"{base}:{suffix}" if suffix else base
