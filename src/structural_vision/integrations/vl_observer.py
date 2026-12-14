"""Adapter converting Virtual Layer Observer (vl-observer v0.5+) receipts into
canonical Structural Vision ObservationReceipt contracts.

Importing this module has no dependency on the vl-observer package. It enforces
vl-observer's zero-float contract fail-closed, extracts content-addressed
witness digests and ResourceVector measurements, and preserves an honest
external-receipt evidence boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Mapping

from ..contracts import (
    EpistemicStatus,
    GroundSpec,
    ObservationReceipt,
    ObserverIntention,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    SourceRef,
    SourceScope,
    canonical_digest,
)
from ..contracts.canonical import freeze_mapping, require_text, thaw_json
from ..memory import MemoryRevision, PersistentStructuralMemory

VL_OBSERVER_ADAPTER_ID = "structural-vision.vl-observer-receipt-adapter.v1"
VL_OBSERVER_REPRESENTATION_ID = "vl-observer.receipt.v0.5"
VL_OBSERVER_GROUND_LANGUAGE = "vl-observer.zero-float-json.v1"
VL_OBSERVER_EVIDENCE_SCOPE = "external-vlo-receipt"
VL_OBSERVER_REALIZER_ID = "vl-observer"
VL_OBSERVER_DEFAULT_REVISION = "v0.5.0"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_WITNESS_KEYS = frozenset(
    {"sha256", "file_sha256", "shared_lib_sha256", "ledger_sha256"}
)
_SUPPORTED_KINDS = frozenset(
    {"ci-ledger", "phase4-explorer", "daemon-bridge", "frontier-receipt"}
)


class VLObserverAdapterRefused(ValueError):
    """Raised when a vl-observer artifact violates the zero-float or JSON contract."""


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise VLObserverAdapterRefused(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(token: str) -> Any:
    raise VLObserverAdapterRefused(
        f"non-finite JSON constant {token!r} is not admitted"
    )


def _assert_zero_float(value: Any, path: str = "$") -> None:
    """Fail closed if any IEEE float appears anywhere in a vl-observer artifact."""
    if type(value) is float:
        raise VLObserverAdapterRefused(
            f"floating-point value at {path} violates vl-observer zero-float contract"
        )
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_zero_float(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_zero_float(item, f"{path}[{index}]")


def _detect_artifact_kind(payload: Mapping[str, Any]) -> str:
    if "all_ci_passed" in payload and "c11_binaries" in payload:
        return "ci-ledger"
    if "rpc_sequence" in payload and "daemon_transport" in payload:
        return "daemon-bridge"
    if "c11_sheaf_h1_kernel" in payload or "experiment_1_internet_navigation" in payload:
        return "phase4-explorer"
    return "frontier-receipt"


def _collect_witnesses(value: Any, found: list[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if (
                key in _WITNESS_KEYS
                and type(item) is str
                and _HEX64.fullmatch(item) is not None
                and item not in found
            ):
                found.append(item)
            else:
                _collect_witnesses(item, found)
    elif isinstance(value, list):
        for item in value:
            _collect_witnesses(item, found)


def _extract_int_sum(value: Any, target_keys: frozenset[str]) -> int:
    total = 0
    if isinstance(value, dict):
        for key, item in value.items():
            if key in target_keys and type(item) is int and item >= 0:
                total += item
            else:
                total += _extract_int_sum(item, target_keys)
    elif isinstance(value, list):
        for item in value:
            total += _extract_int_sum(item, target_keys)
    return total


def _collect_h1_post_values(value: Any, found: list[int]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"h1_post_frustrated", "c11_h1_frustrated"} and type(item) is int:
                found.append(item)
            else:
                _collect_h1_post_values(item, found)
    elif isinstance(value, list):
        for item in value:
            _collect_h1_post_values(item, found)


def _collect_fp_counts(value: Any, found: list[int]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key.endswith("fp_compute_count") and type(item) is int:
                found.append(item)
            else:
                _collect_fp_counts(item, found)
    elif isinstance(value, list):
        for item in value:
            _collect_fp_counts(item, found)


def _determine_status(payload: Mapping[str, Any]) -> EpistemicStatus:
    for pass_key in ("all_ci_passed", "all_passed", "all_checks_passed"):
        if pass_key in payload:
            flag = payload[pass_key]
            if type(flag) is not bool:
                raise VLObserverAdapterRefused(f"{pass_key} must be a boolean")
            if not flag:
                return EpistemicStatus.FAILED

    fp_counts: list[int] = []
    _collect_fp_counts(payload, fp_counts)
    if any(count != 0 for count in fp_counts):
        raise VLObserverAdapterRefused(
            "non-zero fp_compute_count violates vl-observer zero-float contract"
        )

    h1_post: list[int] = []
    _collect_h1_post_values(payload, h1_post)
    if any(count > 0 for count in h1_post):
        return EpistemicStatus.INDETERMINATE

    return EpistemicStatus.BOUNDED


def _extract_resources(payload: Mapping[str, Any], raw_length: int) -> ResourceVector:
    elapsed_us = _extract_int_sum(payload, frozenset({"elapsed_us"}))
    probed_bytes = _extract_int_sum(
        payload,
        frozenset({"total_probed_bytes", "probed_bytes", "pareto_reprobe_bytes"}),
    )
    verification_ops = _extract_int_sum(
        payload,
        frozenset(
            {
                "c11_total_insns_audited",
                "objdump_total_insns",
                "vlo_objdump_total_insns",
                "gtn_objdump_total_insns",
                "triangles_audited",
            }
        ),
    )
    return ResourceVector(
        latency_ns=elapsed_us * 1_000,
        bytes_read=raw_length,
        communication_bytes=probed_bytes,
        verification_ops=verification_ops,
    )


@dataclass(frozen=True, slots=True)
class VLObserverReceiptAdaptation:
    """Canonical Structural Vision contracts bound to one vl-observer artifact."""

    artifact_kind: str
    source: SourceRef
    representation: RepresentationRef
    ground_spec: GroundSpec
    intention: ObserverIntention
    realizer: RealizerSpec
    receipt: ObservationReceipt
    summary: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": VL_OBSERVER_ADAPTER_ID,
            "artifact_kind": self.artifact_kind,
            "source": self.source.to_dict(),
            "representation": self.representation.to_dict(),
            "ground_spec": self.ground_spec.to_dict(),
            "intention": self.intention.to_dict(),
            "realizer": self.realizer.to_dict(),
            "receipt": self.receipt.to_dict(),
            "summary": thaw_json(self.summary),
        }


def adapt_vl_observer_receipt(
    raw_bytes: bytes,
    *,
    source_id: str,
    revision: str = VL_OBSERVER_DEFAULT_REVISION,
    artifact_kind: str | None = None,
    evidence_scope: str = VL_OBSERVER_EVIDENCE_SCOPE,
) -> VLObserverReceiptAdaptation:
    """Parse, zero-float-validate, and bind a vl-observer JSON artifact to an ObservationReceipt."""
    if type(raw_bytes) is not bytes or not raw_bytes:
        raise VLObserverAdapterRefused("raw_bytes must be non-empty bytes")
    require_text(source_id, "source_id")
    require_text(revision, "revision")
    require_text(evidence_scope, "evidence_scope")

    try:
        payload = json.loads(
            raw_bytes.decode("utf-8", errors="strict"),
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_constant,
        )
    except VLObserverAdapterRefused:
        raise
    except (UnicodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise VLObserverAdapterRefused(
            "vl-observer artifact must be valid strict UTF-8 JSON"
        ) from exc

    if not isinstance(payload, dict):
        raise VLObserverAdapterRefused("vl-observer artifact root must be a JSON object")

    if "contains_float" in payload and payload["contains_float"] is not False:
        raise VLObserverAdapterRefused(
            "vl-observer artifact must declare contains_float=false"
        )
    _assert_zero_float(payload)

    resolved_kind = artifact_kind if artifact_kind is not None else _detect_artifact_kind(payload)
    if resolved_kind not in _SUPPORTED_KINDS:
        raise VLObserverAdapterRefused(f"unsupported vl-observer artifact_kind {resolved_kind!r}")

    status = _determine_status(payload)
    witnesses: list[str] = []
    _collect_witnesses(payload, witnesses)
    resources = _extract_resources(payload, len(raw_bytes))

    source = SourceRef.from_bytes(
        raw_bytes,
        source_id=source_id,
        revision=revision,
        scope=SourceScope.COMPLETE_INLINE_BYTES,
        provenance={
            "adapter": VL_OBSERVER_ADAPTER_ID,
            "artifact_kind": resolved_kind,
            "zero_float_verified": True,
        },
    )
    representation = RepresentationRef.from_payload(
        VL_OBSERVER_REPRESENTATION_ID,
        revision,
        payload,
    )
    ground_spec = GroundSpec(
        ground_id=f"vl-observer:{resolved_kind}",
        revision=revision,
        language=VL_OBSERVER_GROUND_LANGUAGE,
        state_space={
            "domain": "vl-observer.zero-float-state",
            "artifact_kind": resolved_kind,
            "top_level_keys": sorted(payload.keys()),
        },
        transitions=("observe", "compile-capsule", "resolve-h1-drift"),
        invariants=("zero-float-t06", "strict-json-unique-keys"),
        observers=("ci-audit", "sheaf-h1", "parity-lsb"),
        evidence={
            "source_digest": source.content_digest,
            "witness_count": len(witnesses),
        },
    )
    ground_ref = ground_spec.ref

    h1_post: list[int] = []
    _collect_h1_post_values(payload, h1_post)
    summary = freeze_mapping(
        {
            "artifact_kind": resolved_kind,
            "zero_float": True,
            "witness_count": len(witnesses),
            "h1_post_frustrated_max": max(h1_post) if h1_post else 0,
            "status": status.value,
        },
        "summary",
    )

    intention = ObserverIntention(
        ground=ground_ref,
        subject=source,
        task=f"vl-observer.ingest.{resolved_kind}.v1",
        observation={
            "adapter_id": VL_OBSERVER_ADAPTER_ID,
            "artifact_kind": resolved_kind,
            "representation_digest": representation.content_digest,
        },
        coordinate_domain="vl-observer.integer-exact",
        projection=("zero-float", "sheaf-h1", "witness-digests"),
    )
    realizer = RealizerSpec(
        realizer_id=VL_OBSERVER_REALIZER_ID,
        revision=revision,
        capabilities=("zero-float-c11", "sheaf-h1-explorer", "gtn-v22-bridge"),
        numerical_semantics="integer-exact-zero-float",
        evidence_tier="external-receipt",
    )
    output_digest = canonical_digest(
        f"{VL_OBSERVER_ADAPTER_ID}:{resolved_kind}",
        payload,
    )
    receipt = ObservationReceipt(
        source=source,
        representation=representation,
        ground=ground_ref,
        intention=intention,
        realizer=realizer,
        status=status,
        output_digest=output_digest,
        evidence_scope=evidence_scope,
        witnesses=tuple(witnesses),
        resources=resources,
        metadata={
            "adapter_id": VL_OBSERVER_ADAPTER_ID,
            "artifact_kind": resolved_kind,
            "zero_float_verified": True,
            "h1_post_frustrated_max": max(h1_post) if h1_post else 0,
        },
    )
    return VLObserverReceiptAdaptation(
        artifact_kind=resolved_kind,
        source=source,
        representation=representation,
        ground_spec=ground_spec,
        intention=intention,
        realizer=realizer,
        receipt=receipt,
        summary=summary,
    )


def persist_vl_observer_receipt(
    memory: PersistentStructuralMemory,
    adaptation: VLObserverReceiptAdaptation,
    *,
    key: str,
    expected_revision: int,
) -> MemoryRevision:
    """Persist an adapted vl-observer ObservationReceipt into Structural Memory."""
    if not isinstance(memory, PersistentStructuralMemory):
        raise VLObserverAdapterRefused("memory must be a PersistentStructuralMemory")
    if not isinstance(adaptation, VLObserverReceiptAdaptation):
        raise VLObserverAdapterRefused(
            "adaptation must be a VLObserverReceiptAdaptation"
        )
    return memory.put_receipt(
        key,
        adaptation.receipt,
        expected_revision=expected_revision,
    )
