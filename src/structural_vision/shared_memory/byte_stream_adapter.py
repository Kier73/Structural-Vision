"""Model tensor / Raw byte stream geometry-preserving adapter.

Supports BOTH Safetensors model binary headers (reusing Structural Vision's
exact Safetensors dtype/offset rules) AND general sectioned/windowed raw byte
streams. Extracts:
- Exact section/header byte offsets `[byte_start, byte_end)`
- Power-of-two and dtype-width alignment boundaries
- Byte-range Shannon entropy and histogram moments
- Exact repetition / periodicity detection via byte autocorrelation match ratio
  `R(p) = (1/(N-p)) * sum_{i=0}^{N-p-1} 1[b_i == b_{i+p}]`
- Coarse header-only observation followed by targeted tensor/section byte-slice
  acquisition without scanning unrequested binary payloads.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping
from typing import Any

from ..model_ground import DTYPE_BITS, DTYPE_WIDTHS
from .adapter_base import AdapterBundle, clamp, make_obs_id, shannon_entropy_from_counts
from .types import (
    PredictiveResidualRecord,
    ReusableAbstraction,
    SharedMemoryError,
    SourceLinkedObservation,
    StructuralNode,
    StructuralRelationship,
    UncertaintyRecord,
    sha256_payload,
)


def max_power_of_two_alignment(offset: int, cap: int = 4096) -> int:
    """Return the largest power-of-two alignment dividing `offset` (up to `cap`)."""
    if offset <= 0:
        return cap
    low_bit = offset & -offset
    return min(low_bit, cap)


def analyze_byte_slice(data: bytes, *, max_period: int = 64) -> dict[str, float]:
    """Compute exact byte distribution, Shannon entropy, run-length & periodicity."""
    n = len(data)
    if n == 0:
        return {
            "byte_length": 0.0,
            "entropy": 0.0,
            "unique_bytes": 0.0,
            "zero_ratio": 0.0,
            "printable_ratio": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "dominant_period": 0.0,
            "periodicity_ratio": 0.0,
            "run_repetition_ratio": 0.0,
        }
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    entropy = shannon_entropy_from_counts(counts)
    unique_bytes = float(sum(1 for c in counts if c > 0))
    zero_ratio = counts[0] / n
    printable_ratio = sum(1 for b in data if 32 <= b <= 126 or b in (9, 10, 13)) / n
    mean = sum(data) / n
    variance = sum((b - mean) ** 2 for b in data) / n
    std = math.sqrt(variance)

    # Adjacent byte repetition (run-length indicator)
    runs = sum(1 for i in range(1, n) if data[i] == data[i - 1])
    run_repetition_ratio = runs / (n - 1) if n > 1 else 0.0

    # Exact byte autocorrelation periodicity scan over periods 1..min(max_period, n//2)
    upper_p = min(max_period, n // 2)
    best_period = 0
    best_ratio = 0.0
    # Cap scan window on very large buffers while remaining exact on full slices <= 8192 B
    sample = data[:8192]
    sn = len(sample)
    for p in range(1, min(upper_p, sn // 2) + 1):
        matches = sum(1 for i in range(sn - p) if sample[i] == sample[i + p])
        ratio = matches / (sn - p)
        # Prefer smallest period among near-exact matches (fundamental period!)
        if ratio > best_ratio + 1e-6:
            best_ratio = ratio
            best_period = p

    return {
        "byte_length": float(n),
        "entropy": entropy,
        "unique_bytes": unique_bytes,
        "zero_ratio": zero_ratio,
        "printable_ratio": printable_ratio,
        "mean": mean,
        "std": std,
        "dominant_period": float(best_period),
        "periodicity_ratio": best_ratio,
        "run_repetition_ratio": run_repetition_ratio,
    }


def build_safetensors_bytes(
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> bytes:
    """Build a valid Safetensors binary payload from `{name: (dtype, shape, raw_bytes)}`."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    body_parts: list[bytes] = []
    offset = 0
    for name, (dtype, shape, payload) in sorted(tensors.items()):
        if dtype not in DTYPE_BITS:
            raise SharedMemoryError(f"unsupported safetensors dtype {dtype!r}")
        raw = bytes(payload)
        start = offset
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
        body_parts.append(raw)
        offset = end
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    # Pad header JSON with ASCII spaces to 8-byte alignment for realistic tensor alignment
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(body_parts)


def _parse_safetensors_header(header_prefix: bytes, total_bytes: int | None = None) -> dict[str, Any] | None:
    if len(header_prefix) < 10:
        return None
    header_len = struct.unpack("<Q", header_prefix[:8])[0]
    if header_len < 2 or 8 + header_len > len(header_prefix):
        return None
    raw_json = header_prefix[8 : 8 + header_len]
    if not raw_json.lstrip().startswith(b"{"):
        return None
    try:
        parsed = json.loads(raw_json.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None

    data_start = 8 + header_len
    sections: list[dict[str, Any]] = []
    meta = parsed.get("__metadata__", {})
    max_end = data_start
    for name, entry in sorted(parsed.items()):
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict) or "data_offsets" not in entry:
            continue
        dtype = str(entry.get("dtype", "U8"))
        shape = [int(d) for d in entry.get("shape", [])]
        b0, b1 = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        abs_start = data_start + b0
        abs_end = data_start + b1
        max_end = max(max_end, abs_end)
        dtype_width = DTYPE_WIDTHS.get(dtype, 1)
        sections.append(
            {
                "name": name,
                "kind": "tensor_section",
                "dtype": dtype,
                "shape": shape,
                "byte_start": abs_start,
                "byte_end": abs_end,
                "relative_start": b0,
                "relative_end": b1,
                "alignment": max_power_of_two_alignment(abs_start),
                "dtype_aligned": (abs_start % dtype_width == 0) and ((abs_end - abs_start) % dtype_width == 0),
            }
        )
    return {
        "format": "safetensors",
        "header_length": header_len,
        "data_start": data_start,
        "total_bytes": total_bytes if total_bytes is not None else max_end,
        "metadata": meta if isinstance(meta, dict) else {},
        "sections": sections,
    }


def _expected_entropy_for_section(sec: Mapping[str, Any]) -> float:
    dtype = sec.get("dtype")
    if dtype in {"F32", "F64", "BF16", "F16"}:
        return 5.5
    if dtype in {"I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64"}:
        return 4.0
    return 4.5


class ByteTensorStreamAdapter:
    """Geometry-preserving model tensor & raw byte stream adapter."""

    modality = "byte_stream"

    def __init__(self, *, window_size: int = 256) -> None:
        if window_size < 8:
            raise SharedMemoryError("window_size must be at least 8 bytes")
        self.window_size = window_size

    def coarse_observe(
        self,
        source_uri: str,
        coarse_payload: bytes | Mapping[str, Any],
        *,
        source_revision: str,
        revision: int,
        total_bytes: int | None = None,
    ) -> AdapterBundle:
        """Index header & section offsets without reading tensor/body byte slices."""
        header_info: dict[str, Any] | None = None
        if isinstance(coarse_payload, (bytes, bytearray, memoryview)):
            raw = bytes(coarse_payload)
            header_info = _parse_safetensors_header(raw, total_bytes=total_bytes)
            if header_info is None:
                # Generic byte stream header prefix -> partition remaining stream into aligned windows
                eff_total = total_bytes if total_bytes is not None else len(raw)
                sections: list[dict[str, Any]] = []
                for idx, start in enumerate(range(0, eff_total, self.window_size)):
                    end = min(eff_total, start + self.window_size)
                    sections.append(
                        {
                            "name": f"window_{idx}",
                            "kind": "byte_window",
                            "dtype": None,
                            "shape": None,
                            "byte_start": start,
                            "byte_end": end,
                            "alignment": max_power_of_two_alignment(start),
                            "dtype_aligned": True,
                        }
                    )
                header_info = {
                    "format": "raw_byte_stream",
                    "header_length": len(raw),
                    "data_start": 0,
                    "total_bytes": eff_total,
                    "metadata": {},
                    "sections": sections,
                }
        elif isinstance(coarse_payload, Mapping):
            raw_sections = list(coarse_payload.get("sections", ()))
            norm_sections = []
            for s in raw_sections:
                b0 = int(s["byte_start"])
                b1 = int(s["byte_end"])
                dtype = s.get("dtype")
                dtype_width = DTYPE_WIDTHS.get(str(dtype), 1) if dtype else 1
                norm_sections.append(
                    {
                        "name": str(s["name"]),
                        "kind": str(s.get("kind", "binary_section")),
                        "dtype": dtype,
                        "shape": s.get("shape"),
                        "byte_start": b0,
                        "byte_end": b1,
                        "alignment": max_power_of_two_alignment(b0),
                        "dtype_aligned": (b0 % dtype_width == 0) and ((b1 - b0) % dtype_width == 0),
                    }
                )
            header_info = {
                "format": str(coarse_payload.get("format", "sectioned_binary")),
                "header_length": 0,
                "data_start": 0,
                "total_bytes": int(coarse_payload.get("total_bytes", total_bytes or 0)),
                "metadata": dict(coarse_payload.get("metadata", {})),
                "sections": norm_sections,
            }
        else:
            raise SharedMemoryError("byte_stream coarse_payload must be bytes or section manifest mapping")

        sections = sorted(header_info["sections"], key=lambda s: (int(s["byte_start"]), str(s["name"])))
        bundle = AdapterBundle(
            modality=self.modality,
            source_uri=source_uri,
            source_revision=source_revision,
        )
        header_id = f"bytes:{source_uri}:header"
        header_addr = {
            "section": "header",
            "format": header_info["format"],
            "byte_start": 0,
            "byte_end": int(header_info["data_start"] or header_info["header_length"]),
            "alignment": 8,
            "total_bytes": int(header_info["total_bytes"]),
        }
        bundle.nodes.append(
            StructuralNode(
                node_id=header_id,
                modality=self.modality,
                kind="stream_header",
                source_uri=source_uri,
                source_revision=source_revision,
                native_address=header_addr,
                summary_features={
                    "header_length": float(header_info["header_length"]),
                    "data_start": float(header_info["data_start"]),
                    "total_bytes": float(header_info["total_bytes"]),
                    "section_count": float(len(sections)),
                },
                metadata={"format": header_info["format"], "header_metadata": header_info["metadata"]},
            )
        )
        bundle.observations.append(
            SourceLinkedObservation(
                observation_id=make_obs_id(self.modality, header_id, revision, "coarse"),
                node_id=header_id,
                modality=self.modality,
                source_uri=source_uri,
                source_revision=source_revision,
                content_sha256=sha256_payload(coarse_payload),
                native_address=header_addr,
                revision_recorded=revision,
                payload=coarse_payload if not isinstance(coarse_payload, Mapping) else dict(coarse_payload),
                is_coarse=True,
            )
        )
        bundle.uncertainties.append(
            UncertaintyRecord(
                node_id=header_id,
                modality=self.modality,
                epistemic_uncertainty=0.05,
                variance=0.0,
                entropy=0.0,
                status="observed",
                reason="stream_header_parsed",
                revision=revision,
                acquisition_cost=1.0,
            )
        )

        # Create alignment boundary anchor nodes & section nodes
        alignment_nodes: set[int] = set()
        max_len = max((max(1, int(s["byte_end"]) - int(s["byte_start"])) for s in sections), default=1)
        prev_nid: str | None = None
        prev_end = 0

        for sec in sections:
            b0 = int(sec["byte_start"])
            b1 = int(sec["byte_end"])
            blen = max(0, b1 - b0)
            align = int(sec["alignment"])
            sid = f"bytes:{source_uri}:{sec['name']}"
            expected_ent = _expected_entropy_for_section(sec)
            sec_addr = {
                "section": sec["name"],
                "byte_start": b0,
                "byte_end": b1,
                "alignment": align,
                "dtype": sec.get("dtype"),
                "shape": sec.get("shape"),
            }
            bundle.nodes.append(
                StructuralNode(
                    node_id=sid,
                    modality=self.modality,
                    kind=str(sec["kind"]),
                    source_uri=source_uri,
                    source_revision=source_revision,
                    native_address=sec_addr,
                    summary_features={
                        "byte_start": float(b0),
                        "byte_end": float(b1),
                        "byte_length": float(blen),
                        "alignment": float(align),
                        "dtype_aligned": 1.0 if sec.get("dtype_aligned", True) else 0.0,
                        "predicted_entropy": expected_ent,
                    },
                    metadata={"dtype": sec.get("dtype"), "shape": sec.get("shape")},
                )
            )
            bundle.relationships.append(
                StructuralRelationship(header_id, "header_describes", sid, self.modality, {"byte_start": b0, "byte_end": b1})
            )
            if prev_nid is not None:
                bundle.relationships.append(
                    StructuralRelationship(prev_nid, "precedes", sid, self.modality, {"gap_bytes": b0 - prev_end})
                )
                bundle.relationships.append(
                    StructuralRelationship(sid, "follows", prev_nid, self.modality, {"gap_bytes": b0 - prev_end})
                )
            prev_nid = sid
            prev_end = b1

            align_nid = f"bytes:{source_uri}:align_{align}"
            if align not in alignment_nodes:
                alignment_nodes.add(align)
                bundle.nodes.append(
                    StructuralNode(
                        node_id=align_nid,
                        modality=self.modality,
                        kind="alignment_boundary",
                        source_uri=source_uri,
                        source_revision=source_revision,
                        native_address={"alignment": align, "modulus": align},
                        summary_features={"alignment": float(align)},
                    )
                )
                bundle.uncertainties.append(
                    UncertaintyRecord(
                        node_id=align_nid,
                        modality=self.modality,
                        epistemic_uncertainty=0.01,
                        variance=0.0,
                        entropy=0.0,
                        status="observed",
                        reason="alignment_invariant_anchor",
                        revision=revision,
                        acquisition_cost=1.0,
                    )
                )
            bundle.relationships.append(
                StructuralRelationship(sid, "aligned_to", align_nid, self.modality, {"alignment": align})
            )

            # Misaligned tensor section triggers explicit conflict; otherwise unexamined
            misaligned = not bool(sec.get("dtype_aligned", True))
            rel_len = blen / max_len
            unc = 0.96 if misaligned else clamp(0.48 + 0.45 * rel_len, 0.40, 0.94)
            bundle.uncertainties.append(
                UncertaintyRecord(
                    node_id=sid,
                    modality=self.modality,
                    epistemic_uncertainty=unc,
                    variance=0.4 if misaligned else 0.2 * rel_len,
                    entropy=expected_ent,
                    status="conflict" if misaligned else "unexamined",
                    reason="dtype_alignment_boundary_violation" if misaligned else "section_bytes_unexamined",
                    revision=revision,
                    acquisition_cost=max(1.0, blen / 256.0),
                )
            )

        bundle.abstractions.append(
            ReusableAbstraction(
                abstraction_id=f"abs:byte_stream:{source_uri}:layout",
                modality=self.modality,
                kind="byte_stream_section_layout",
                source_uri=source_uri,
                node_ids=tuple(n.node_id for n in bundle.nodes),
                schema_summary={
                    "format": header_info["format"],
                    "total_bytes": int(header_info["total_bytes"]),
                    "data_start": int(header_info["data_start"]),
                    "sections": [
                        {
                            "name": s["name"],
                            "byte_start": s["byte_start"],
                            "byte_end": s["byte_end"],
                            "dtype": s.get("dtype"),
                            "shape": s.get("shape"),
                            "alignment": s["alignment"],
                        }
                        for s in sections
                    ],
                },
                invariants=(
                    {
                        "name": "sections_non_overlapping_within_stream",
                        "total_bytes": int(header_info["total_bytes"]),
                        "all_dtype_aligned": all(bool(s.get("dtype_aligned", True)) for s in sections),
                    },
                ),
                predictive_model={
                    "model_type": "section_entropy_prior",
                    "section_entropy_priors": {
                        f"bytes:{source_uri}:{s['name']}": _expected_entropy_for_section(s)
                        for s in sections
                    },
                },
                confidence=0.72,
                revision=revision,
            )
        )
        return bundle

    def refine_region(
        self,
        target_node: StructuralNode,
        raw_slice: bytes,
        *,
        source_revision: str,
        revision: int,
        peer_sections: Mapping[str, StructuralNode] | None = None,
    ) -> AdapterBundle:
        """Analyze ONLY an acquired byte slice: distribution, periodicity, alignment & residual."""
        chunk = bytes(raw_slice)
        stats = analyze_byte_slice(chunk)
        pred_entropy = float(target_node.summary_features.get("predicted_entropy", 4.5))
        obs_entropy = float(stats["entropy"])
        mag = abs(obs_entropy - pred_entropy)
        norm = mag / 8.0

        bundle = AdapterBundle(
            modality=self.modality,
            source_uri=target_node.source_uri,
            source_revision=source_revision,
        )
        updated = StructuralNode(
            node_id=target_node.node_id,
            modality=self.modality,
            kind=target_node.kind,
            source_uri=target_node.source_uri,
            source_revision=source_revision,
            native_address=dict(target_node.native_address),
            summary_features={**target_node.summary_features, **stats},
            metadata={
                **target_node.metadata,
                "periodic": stats["periodicity_ratio"] >= 0.75 and stats["dominant_period"] >= 1.0,
                "dominant_period": int(stats["dominant_period"]),
            },
        )
        bundle.nodes.append(updated)
        bundle.observations.append(
            SourceLinkedObservation(
                observation_id=make_obs_id(self.modality, target_node.node_id, revision, "region"),
                node_id=target_node.node_id,
                modality=self.modality,
                source_uri=target_node.source_uri,
                source_revision=source_revision,
                content_sha256=sha256_payload(chunk),
                native_address=dict(target_node.native_address),
                revision_recorded=revision,
                payload=chunk,
                is_coarse=False,
                metadata={"dominant_period": int(stats["dominant_period"])},
            )
        )
        bundle.residuals.append(
            PredictiveResidualRecord(
                residual_id=f"res:bytes:{target_node.node_id}:r{revision}",
                node_id=target_node.node_id,
                modality=self.modality,
                revision=revision,
                metric_name="byte_entropy",
                predicted=pred_entropy,
                observed=obs_entropy,
                residual_magnitude=mag,
                normalized_residual=norm,
                exceeded_threshold=mag > 2.5,
                metadata={
                    "dominant_period": int(stats["dominant_period"]),
                    "periodicity_ratio": stats["periodicity_ratio"],
                },
            )
        )

        # Link sections sharing the same strong dominant period via repeats_pattern
        if peer_sections and stats["periodicity_ratio"] >= 0.75 and stats["dominant_period"] >= 1.0:
            for peer_id, peer_node in peer_sections.items():
                if peer_id == target_node.node_id or peer_node.modality != self.modality:
                    continue
                peer_p = peer_node.summary_features.get("dominant_period", 0.0)
                peer_r = peer_node.summary_features.get("periodicity_ratio", 0.0)
                if peer_r >= 0.75 and int(peer_p) == int(stats["dominant_period"]):
                    bundle.relationships.append(
                        StructuralRelationship(
                            target_node.node_id,
                            "repeats_pattern",
                            peer_id,
                            self.modality,
                            {"period": int(stats["dominant_period"])},
                        )
                    )

        misaligned = target_node.summary_features.get("dtype_aligned", 1.0) == 0.0
        bundle.uncertainties.append(
            UncertaintyRecord(
                node_id=target_node.node_id,
                modality=self.modality,
                epistemic_uncertainty=0.55 if misaligned else 0.04,
                variance=float(stats["std"]) ** 2,
                entropy=obs_entropy,
                status="conflict" if misaligned else "refined",
                reason=(
                    "section_acquired_but_alignment_conflict_persists"
                    if misaligned
                    else "section_distribution_and_periodicity_verified"
                ),
                revision=revision,
                acquisition_cost=1.0,
            )
        )
        bundle.abstractions.append(
            ReusableAbstraction(
                abstraction_id=f"abs:byte_stream:{target_node.node_id}:signature",
                modality=self.modality,
                kind="byte_range_statistical_signature",
                source_uri=target_node.source_uri,
                node_ids=(target_node.node_id,),
                schema_summary={
                    "section": target_node.native_address.get("section"),
                    "byte_start": target_node.native_address.get("byte_start"),
                    "byte_end": target_node.native_address.get("byte_end"),
                    "alignment": target_node.native_address.get("alignment"),
                    "dominant_period": int(stats["dominant_period"]),
                    "periodic": stats["periodicity_ratio"] >= 0.75 and stats["dominant_period"] >= 1.0,
                },
                invariants=(
                    {
                        "name": "byte_slice_digest_and_alignment",
                        "sha256": sha256_payload(chunk),
                        "byte_length": len(chunk),
                        "alignment": target_node.native_address.get("alignment"),
                    },
                ),
                predictive_model={
                    "model_type": "byte_slice_moments_and_periodicity",
                    "entropy": obs_entropy,
                    "mean": float(stats["mean"]),
                    "std": float(stats["std"]),
                    "dominant_period": float(stats["dominant_period"]),
                    "periodicity_ratio": float(stats["periodicity_ratio"]),
                },
                confidence=0.96,
                revision=revision,
            )
        )
        return bundle

    def observe(
        self,
        source_uri: str,
        raw_bytes: bytes,
        *,
        source_revision: str = "rev:1",
        revision: int = 1,
    ) -> AdapterBundle:
        """Full coarse header + per-section analysis of a binary/tensor stream."""
        data = bytes(raw_bytes)
        coarse_slice: bytes
        if len(data) >= 8:
            hlen = struct.unpack("<Q", data[:8])[0]
            if 2 <= hlen <= len(data) - 8 and data[8 : 8 + hlen].lstrip().startswith(b"{"):
                coarse_slice = data[: 8 + hlen]
            else:
                coarse_slice = data[: min(len(data), self.window_size)]
        else:
            coarse_slice = data
        bundle = self.coarse_observe(
            source_uri,
            coarse_slice,
            source_revision=source_revision,
            revision=revision,
            total_bytes=len(data),
        )
        observed_peers: dict[str, StructuralNode] = {}
        for node in list(bundle.nodes):
            if node.kind in {"tensor_section", "byte_window", "binary_section"}:
                b0 = int(node.native_address["byte_start"])
                b1 = int(node.native_address["byte_end"])
                sub = self.refine_region(
                    node,
                    data[b0:b1],
                    source_revision=source_revision,
                    revision=revision,
                    peer_sections=observed_peers,
                )
                for n in sub.nodes:
                    observed_peers[n.node_id] = n
                bundle.nodes.extend(sub.nodes)
                bundle.relationships.extend(sub.relationships)
                bundle.observations.extend(sub.observations)
                bundle.uncertainties.extend(sub.uncertainties)
                bundle.residuals.extend(sub.residuals)
                bundle.abstractions.extend(sub.abstractions)
        return bundle
