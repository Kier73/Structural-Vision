"""Executable innovation oracle backed by shared exact structural algebra.

This is an integration adapter, not a replacement for the Lean contracts in
VLObserver/InnovationRank.lean. It returns checkable right-kernel witnesses
for candidates that increase the current finite row-space rank.
"""
from __future__ import annotations

import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

try:
    from structural_evidence import analyze_filtration
except ModuleNotFoundError:
    _env_dir = os.environ.get("STRUCTURAL_EVIDENCE_DIR")
    _candidates = [Path(_env_dir)] if _env_dir else []
    _ws_root = Path(__file__).resolve().parents[3]
    _candidates.extend(
        (
            _ws_root / "In-Formation-Space-main" / "experiments" / "bsd-structural-transfer",
            _ws_root / "In-Formation-Space" / "experiments" / "bsd-structural-transfer",
        )
    )
    for _cand in _candidates:
        if (_cand / "structural_evidence.py").is_file() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
            break
    from structural_evidence import analyze_filtration


def evaluate_innovation_candidates(
    existing_rows: Sequence[Sequence[int]],
    candidates: Sequence[Mapping],
) -> list[dict]:
    base = analyze_filtration(existing_rows)
    base_rank = base.prefix_ranks[-1]
    width = base.width
    results = []
    seen = set()
    for item in candidates:
        if not isinstance(item, Mapping) or not {"candidate_id", "row", "cost"} <= set(item):
            raise ValueError("each candidate needs candidate_id, row and cost")
        candidate_id = item["candidate_id"]
        if not isinstance(candidate_id, str) or not candidate_id or candidate_id in seen:
            raise ValueError("candidate_id must be unique non-empty text")
        seen.add(candidate_id)
        cost = item["cost"]
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(float(cost)) or cost < 0:
            raise ValueError("candidate cost must be a finite non-negative number")
        row = item["row"]
        if len(row) != width:
            raise ValueError("candidate row width must match the current feature schema")
        report = analyze_filtration(list(existing_rows) + [row])
        gain = report.prefix_ranks[-1] - base_rank
        witness = None
        if gain:
            witness = [str(value) for value in report.innovation_witnesses[-1][1]]
        results.append({
            "candidate_id": candidate_id,
            "rank_gain": gain,
            "innovative": gain == 1,
            "cost": float(cost),
            "witness": witness,
            "selection_score": (1.0 / float(cost)) if gain and cost > 0 else (None if not gain else float("inf")),
            "claim_scope": "exact novelty relative to the supplied finite feature rows",
        })
    return results
