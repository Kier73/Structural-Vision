"""Core typed records for the Shared Structural Memory Substrate.

Every record preserves modality-native coordinates rather than flattening
heterogeneous geometries into a single opaque embedding, and explicitly
separates short-lived raw observation payloads from durable structural
relationships, temporal deltas, epistemic uncertainty, predictive residuals,
attention targets, and distilled reusable abstractions.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..contracts.canonical import canonical_bytes, canonical_digest, require_digest

SHARED_MEMORY_SCHEMA = "structural-vision.shared-structural-memory.v1"

VALID_MODALITIES: frozenset[str] = frozenset(
    {"document", "spreadsheet", "image", "video", "byte_stream"}
)
VALID_RELATION_MODALITIES: frozenset[str] = VALID_MODALITIES | {"cross_modal"}
VALID_UNCERTAINTY_STATUSES: frozenset[str] = frozenset(
    {"unexamined", "coarse", "observed", "refined", "conflict"}
)
VALID_CHANGE_KINDS: frozenset[str] = frozenset(
    {
        "added",
        "modified",
        "refined",
        "drift_detected",
        "invariant_verified",
        "invariant_violated",
        "ephemeral_disposed",
        "cross_modal_linked",
    }
)


class SharedMemoryError(ValueError):
    """Base error raised by the Shared Structural Memory Substrate."""


class SourceRevisionDriftError(SharedMemoryError):
    """Raised fail-closed when a source revision/ETag changes mid-observation."""


def _require_nonempty_str(value: Any, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise SharedMemoryError(f"{name} must be a non-empty string")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SharedMemoryError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise SharedMemoryError(f"{name} must be finite")
    return out


def _require_unit_interval(value: Any, name: str) -> float:
    out = _require_finite_float(value, name)
    if not 0.0 <= out <= 1.0:
        raise SharedMemoryError(f"{name} must be within [0.0, 1.0], got {out}")
    return out


def _require_nonnegative_float(value: Any, name: str) -> float:
    out = _require_finite_float(value, name)
    if out < 0.0:
        raise SharedMemoryError(f"{name} must be non-negative, got {out}")
    return out


def estimate_payload_bytes(payload: Any) -> int:
    """Deterministic UTF-8 / raw-byte footprint of an observation payload."""
    if payload is None:
        return 0
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return len(payload)
    if isinstance(payload, str):
        return len(payload.encode("utf-8"))
    try:
        return len(canonical_bytes(payload))
    except (TypeError, ValueError):
        return len(json.dumps(payload, sort_keys=True, default=str).encode("utf-8"))


def sha256_payload(payload: Any) -> str:
    """Compute a deterministic lowercase SHA-256 hex digest of any payload."""
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return hashlib.sha256(bytes(payload)).hexdigest()
    if isinstance(payload, str):
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


@dataclass(slots=True)
class SourceLinkedObservation:
    """1. Source-linked observation with explicitly separable ephemeral payload.

    Provenance coordinates (`source_uri`, `source_revision`, `content_sha256`,
    `native_address`) stay anchored even after `discard_payload()` frees the
    heavy raw `payload`.
    """

    observation_id: str
    node_id: str
    modality: str
    source_uri: str
    source_revision: str
    content_sha256: str
    native_address: dict[str, Any]
    revision_recorded: int
    payload: Any | None = None
    raw_payload_bytes: int = 0
    payload_disposed: bool = False
    is_coarse: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.observation_id, "observation_id")
        _require_nonempty_str(self.node_id, "node_id")
        if self.modality not in VALID_MODALITIES:
            raise SharedMemoryError(f"unsupported modality {self.modality!r}")
        _require_nonempty_str(self.source_uri, "source_uri")
        _require_nonempty_str(self.source_revision, "source_revision")
        require_digest(self.content_sha256, "content_sha256")
        if not isinstance(self.native_address, Mapping):
            raise SharedMemoryError("native_address must be a mapping")
        self.native_address = dict(self.native_address)
        if type(self.revision_recorded) is not int or self.revision_recorded < 0:
            raise SharedMemoryError("revision_recorded must be a non-negative int")
        self.metadata = dict(self.metadata)
        if self.payload is None:
            if not self.payload_disposed and self.raw_payload_bytes == 0:
                self.raw_payload_bytes = 0
        else:
            measured = estimate_payload_bytes(self.payload)
            if self.raw_payload_bytes <= 0:
                self.raw_payload_bytes = measured
            self.payload_disposed = False

    def active_payload_bytes(self) -> int:
        """Bytes currently held in memory for the raw observation payload."""
        if self.payload_disposed or self.payload is None:
            return 0
        return estimate_payload_bytes(self.payload)

    def discard_payload(self) -> int:
        """Free the short-lived raw payload while retaining source provenance."""
        freed = self.active_payload_bytes()
        self.payload = None
        self.payload_disposed = True
        return freed

    def to_dict(self, *, include_payload: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "observation_id": self.observation_id,
            "node_id": self.node_id,
            "modality": self.modality,
            "source_uri": self.source_uri,
            "source_revision": self.source_revision,
            "content_sha256": self.content_sha256,
            "native_address": dict(self.native_address),
            "revision_recorded": self.revision_recorded,
            "raw_payload_bytes": self.raw_payload_bytes,
            "payload_disposed": self.payload_disposed,
            "is_coarse": self.is_coarse,
            "metadata": dict(self.metadata),
        }
        if include_payload and not self.payload_disposed and self.payload is not None:
            if isinstance(self.payload, (bytes, bytearray, memoryview)):
                out["payload_hex"] = bytes(self.payload).hex()
            else:
                out["payload"] = self.payload
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SourceLinkedObservation:
        payload: Any = None
        if "payload_hex" in data:
            payload = bytes.fromhex(str(data["payload_hex"]))
        elif "payload" in data:
            payload = data["payload"]
        return cls(
            observation_id=str(data["observation_id"]),
            node_id=str(data["node_id"]),
            modality=str(data["modality"]),
            source_uri=str(data["source_uri"]),
            source_revision=str(data["source_revision"]),
            content_sha256=str(data["content_sha256"]),
            native_address=dict(data["native_address"]),
            revision_recorded=int(data["revision_recorded"]),
            payload=payload,
            raw_payload_bytes=int(data["raw_payload_bytes"]),
            payload_disposed=bool(data["payload_disposed"]),
            is_coarse=bool(data.get("is_coarse", False)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(slots=True)
class StructuralNode:
    """Durable structural entity anchored to native modality coordinates.

    Contains ONLY compact structural summary features and native coordinates —
    never heavy raw source payloads.
    """

    node_id: str
    modality: str
    kind: str
    source_uri: str
    source_revision: str
    native_address: dict[str, Any]
    summary_features: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.node_id, "node_id")
        if self.modality not in VALID_MODALITIES:
            raise SharedMemoryError(f"unsupported modality {self.modality!r}")
        _require_nonempty_str(self.kind, "kind")
        _require_nonempty_str(self.source_uri, "source_uri")
        _require_nonempty_str(self.source_revision, "source_revision")
        if not isinstance(self.native_address, Mapping):
            raise SharedMemoryError("native_address must be a mapping")
        self.native_address = dict(self.native_address)
        cleaned_features: dict[str, float] = {}
        for k, v in self.summary_features.items():
            _require_nonempty_str(k, "feature key")
            cleaned_features[k] = _require_finite_float(v, f"summary_features[{k!r}]")
        self.summary_features = cleaned_features
        self.metadata = dict(self.metadata)

    @property
    def digest(self) -> str:
        return canonical_digest("structural-vision.shared-node.v1", self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "modality": self.modality,
            "kind": self.kind,
            "source_uri": self.source_uri,
            "source_revision": self.source_revision,
            "native_address": dict(self.native_address),
            "summary_features": dict(self.summary_features),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StructuralNode:
        return cls(
            node_id=str(data["node_id"]),
            modality=str(data["modality"]),
            kind=str(data["kind"]),
            source_uri=str(data["source_uri"]),
            source_revision=str(data["source_revision"]),
            native_address=dict(data["native_address"]),
            summary_features={str(k): float(v) for k, v in data.get("summary_features", {}).items()},
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True, slots=True)
class StructuralRelationship:
    """2. Typed relational edge (src_node, relation, dst_node, modality, metadata)."""

    src_node: str
    relation: str
    dst_node: str
    modality: str
    metadata: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0

    def __post_init__(self) -> None:
        _require_nonempty_str(self.src_node, "src_node")
        _require_nonempty_str(self.relation, "relation")
        _require_nonempty_str(self.dst_node, "dst_node")
        if self.modality not in VALID_RELATION_MODALITIES:
            raise SharedMemoryError(f"unsupported relationship modality {self.modality!r}")
        w = _require_finite_float(self.weight, "weight")
        if w <= 0.0:
            raise SharedMemoryError("relationship weight must be strictly positive")
        object.__setattr__(self, "weight", w)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def edge_key(self) -> tuple[str, str, str, str]:
        return (self.src_node, self.relation, self.dst_node, self.modality)

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_node": self.src_node,
            "relation": self.relation,
            "dst_node": self.dst_node,
            "modality": self.modality,
            "weight": self.weight,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StructuralRelationship:
        return cls(
            src_node=str(data["src_node"]),
            relation=str(data["relation"]),
            dst_node=str(data["dst_node"]),
            modality=str(data["modality"]),
            weight=float(data.get("weight", 1.0)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True, slots=True)
class TemporalChangeRecord:
    """3. Ordered revision/time delta record tracking changes, drift & invariants."""

    revision: int
    step: int
    change_kind: str
    node_id: str
    modality: str
    source_uri: str
    before_digest: str | None
    after_digest: str | None
    delta_magnitude: float
    invariant_preserved: bool
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.revision) is not int or self.revision < 0:
            raise SharedMemoryError("revision must be a non-negative integer")
        if type(self.step) is not int or self.step < 0:
            raise SharedMemoryError("step must be a non-negative integer")
        if self.change_kind not in VALID_CHANGE_KINDS:
            raise SharedMemoryError(f"unsupported change_kind {self.change_kind!r}")
        _require_nonempty_str(self.node_id, "node_id")
        if self.modality not in VALID_RELATION_MODALITIES:
            raise SharedMemoryError(f"unsupported modality {self.modality!r}")
        _require_nonempty_str(self.source_uri, "source_uri")
        if self.before_digest is not None:
            require_digest(self.before_digest, "before_digest")
        if self.after_digest is not None:
            require_digest(self.after_digest, "after_digest")
        mag = _require_nonnegative_float(self.delta_magnitude, "delta_magnitude")
        object.__setattr__(self, "delta_magnitude", mag)
        object.__setattr__(self, "invariant_preserved", bool(self.invariant_preserved))
        object.__setattr__(self, "details", dict(self.details))

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "step": self.step,
            "change_kind": self.change_kind,
            "node_id": self.node_id,
            "modality": self.modality,
            "source_uri": self.source_uri,
            "before_digest": self.before_digest,
            "after_digest": self.after_digest,
            "delta_magnitude": self.delta_magnitude,
            "invariant_preserved": self.invariant_preserved,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TemporalChangeRecord:
        return cls(
            revision=int(data["revision"]),
            step=int(data["step"]),
            change_kind=str(data["change_kind"]),
            node_id=str(data["node_id"]),
            modality=str(data["modality"]),
            source_uri=str(data["source_uri"]),
            before_digest=data.get("before_digest"),
            after_digest=data.get("after_digest"),
            delta_magnitude=float(data["delta_magnitude"]),
            invariant_preserved=bool(data["invariant_preserved"]),
            details=dict(data.get("details", {})),
        )


@dataclass(slots=True)
class UncertaintyRecord:
    """4. Per-node/per-region epistemic uncertainty with explicit conflict vs unexamined."""

    node_id: str
    modality: str
    epistemic_uncertainty: float
    variance: float
    entropy: float
    status: str
    reason: str
    revision: int
    acquisition_cost: float = 1.0

    def __post_init__(self) -> None:
        _require_nonempty_str(self.node_id, "node_id")
        if self.modality not in VALID_MODALITIES:
            raise SharedMemoryError(f"unsupported modality {self.modality!r}")
        self.epistemic_uncertainty = _require_unit_interval(
            self.epistemic_uncertainty, "epistemic_uncertainty"
        )
        self.variance = _require_nonnegative_float(self.variance, "variance")
        self.entropy = _require_nonnegative_float(self.entropy, "entropy")
        if self.status not in VALID_UNCERTAINTY_STATUSES:
            raise SharedMemoryError(f"unsupported uncertainty status {self.status!r}")
        _require_nonempty_str(self.reason, "reason")
        if type(self.revision) is not int or self.revision < 0:
            raise SharedMemoryError("revision must be a non-negative integer")
        cost = _require_finite_float(self.acquisition_cost, "acquisition_cost")
        if cost <= 0.0:
            raise SharedMemoryError("acquisition_cost must be strictly positive")
        self.acquisition_cost = cost

    @property
    def needs_observation(self) -> bool:
        return self.status in {"unexamined", "coarse", "conflict"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "modality": self.modality,
            "epistemic_uncertainty": self.epistemic_uncertainty,
            "variance": self.variance,
            "entropy": self.entropy,
            "status": self.status,
            "reason": self.reason,
            "revision": self.revision,
            "acquisition_cost": self.acquisition_cost,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UncertaintyRecord:
        return cls(
            node_id=str(data["node_id"]),
            modality=str(data["modality"]),
            epistemic_uncertainty=float(data["epistemic_uncertainty"]),
            variance=float(data["variance"]),
            entropy=float(data["entropy"]),
            status=str(data["status"]),
            reason=str(data["reason"]),
            revision=int(data["revision"]),
            acquisition_cost=float(data.get("acquisition_cost", 1.0)),
        )


@dataclass(frozen=True, slots=True)
class PredictiveResidualRecord:
    """5. Recorded predicted-vs-observed discrepancy driving refinement & attention."""

    residual_id: str
    node_id: str
    modality: str
    revision: int
    metric_name: str
    predicted: float
    observed: float
    residual_magnitude: float
    normalized_residual: float
    exceeded_threshold: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.residual_id, "residual_id")
        _require_nonempty_str(self.node_id, "node_id")
        if self.modality not in VALID_MODALITIES:
            raise SharedMemoryError(f"unsupported modality {self.modality!r}")
        if type(self.revision) is not int or self.revision < 0:
            raise SharedMemoryError("revision must be a non-negative integer")
        _require_nonempty_str(self.metric_name, "metric_name")
        object.__setattr__(self, "predicted", _require_finite_float(self.predicted, "predicted"))
        object.__setattr__(self, "observed", _require_finite_float(self.observed, "observed"))
        object.__setattr__(
            self,
            "residual_magnitude",
            _require_nonnegative_float(self.residual_magnitude, "residual_magnitude"),
        )
        object.__setattr__(
            self,
            "normalized_residual",
            _require_nonnegative_float(self.normalized_residual, "normalized_residual"),
        )
        object.__setattr__(self, "exceeded_threshold", bool(self.exceeded_threshold))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "residual_id": self.residual_id,
            "node_id": self.node_id,
            "modality": self.modality,
            "revision": self.revision,
            "metric_name": self.metric_name,
            "predicted": self.predicted,
            "observed": self.observed,
            "residual_magnitude": self.residual_magnitude,
            "normalized_residual": self.normalized_residual,
            "exceeded_threshold": self.exceeded_threshold,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PredictiveResidualRecord:
        return cls(
            residual_id=str(data["residual_id"]),
            node_id=str(data["node_id"]),
            modality=str(data["modality"]),
            revision=int(data["revision"]),
            metric_name=str(data["metric_name"]),
            predicted=float(data["predicted"]),
            observed=float(data["observed"]),
            residual_magnitude=float(data["residual_magnitude"]),
            normalized_residual=float(data["normalized_residual"]),
            exceeded_threshold=bool(data["exceeded_threshold"]),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True, slots=True)
class AttentionTargetRecord:
    """6. Active-observation target ranked by expected information gain."""

    node_id: str
    modality: str
    source_uri: str
    native_address: dict[str, Any]
    expected_information_gain: float
    epistemic_uncertainty: float
    residual_pressure: float
    acquisition_cost: float
    priority_score: float
    status: str
    reason: str

    def __post_init__(self) -> None:
        _require_nonempty_str(self.node_id, "node_id")
        if self.modality not in VALID_MODALITIES:
            raise SharedMemoryError(f"unsupported modality {self.modality!r}")
        _require_nonempty_str(self.source_uri, "source_uri")
        if not isinstance(self.native_address, Mapping):
            raise SharedMemoryError("native_address must be a mapping")
        object.__setattr__(self, "native_address", dict(self.native_address))
        object.__setattr__(
            self,
            "expected_information_gain",
            _require_nonnegative_float(self.expected_information_gain, "expected_information_gain"),
        )
        object.__setattr__(
            self,
            "epistemic_uncertainty",
            _require_unit_interval(self.epistemic_uncertainty, "epistemic_uncertainty"),
        )
        object.__setattr__(
            self,
            "residual_pressure",
            _require_nonnegative_float(self.residual_pressure, "residual_pressure"),
        )
        cost = _require_finite_float(self.acquisition_cost, "acquisition_cost")
        if cost <= 0.0:
            raise SharedMemoryError("acquisition_cost must be positive")
        object.__setattr__(self, "acquisition_cost", cost)
        object.__setattr__(
            self,
            "priority_score",
            _require_nonnegative_float(self.priority_score, "priority_score"),
        )
        if self.status not in VALID_UNCERTAINTY_STATUSES:
            raise SharedMemoryError(f"unsupported status {self.status!r}")
        _require_nonempty_str(self.reason, "reason")

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "modality": self.modality,
            "source_uri": self.source_uri,
            "native_address": dict(self.native_address),
            "expected_information_gain": self.expected_information_gain,
            "epistemic_uncertainty": self.epistemic_uncertainty,
            "residual_pressure": self.residual_pressure,
            "acquisition_cost": self.acquisition_cost,
            "priority_score": self.priority_score,
            "status": self.status,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AttentionTargetRecord:
        return cls(
            node_id=str(data["node_id"]),
            modality=str(data["modality"]),
            source_uri=str(data["source_uri"]),
            native_address=dict(data["native_address"]),
            expected_information_gain=float(data["expected_information_gain"]),
            epistemic_uncertainty=float(data["epistemic_uncertainty"]),
            residual_pressure=float(data["residual_pressure"]),
            acquisition_cost=float(data["acquisition_cost"]),
            priority_score=float(data["priority_score"]),
            status=str(data["status"]),
            reason=str(data["reason"]),
        )


@dataclass(frozen=True, slots=True)
class ReusableAbstraction:
    """7. Distilled structural invariant/schema/summary retained after payload disposal."""

    abstraction_id: str
    modality: str
    kind: str
    source_uri: str
    node_ids: tuple[str, ...]
    schema_summary: dict[str, Any]
    invariants: tuple[dict[str, Any], ...]
    predictive_model: dict[str, Any]
    confidence: float
    revision: int
    content_digest: str = ""

    def __post_init__(self) -> None:
        _require_nonempty_str(self.abstraction_id, "abstraction_id")
        if self.modality not in VALID_RELATION_MODALITIES:
            raise SharedMemoryError(f"unsupported modality {self.modality!r}")
        _require_nonempty_str(self.kind, "kind")
        _require_nonempty_str(self.source_uri, "source_uri")
        object.__setattr__(self, "node_ids", tuple(str(n) for n in self.node_ids))
        object.__setattr__(self, "schema_summary", dict(self.schema_summary))
        object.__setattr__(self, "invariants", tuple(dict(inv) for inv in self.invariants))
        object.__setattr__(self, "predictive_model", dict(self.predictive_model))
        object.__setattr__(self, "confidence", _require_unit_interval(self.confidence, "confidence"))
        if type(self.revision) is not int or self.revision < 0:
            raise SharedMemoryError("revision must be a non-negative integer")
        computed = canonical_digest(
            "structural-vision.reusable-abstraction.v1",
            self._payload_without_digest(),
        )
        if self.content_digest:
            require_digest(self.content_digest, "content_digest")
            if self.content_digest != computed:
                raise SharedMemoryError("reusable abstraction content_digest mismatch")
        else:
            object.__setattr__(self, "content_digest", computed)

    def _payload_without_digest(self) -> dict[str, Any]:
        return {
            "abstraction_id": self.abstraction_id,
            "modality": self.modality,
            "kind": self.kind,
            "source_uri": self.source_uri,
            "node_ids": list(self.node_ids),
            "schema_summary": dict(self.schema_summary),
            "invariants": [dict(inv) for inv in self.invariants],
            "predictive_model": dict(self.predictive_model),
            "confidence": self.confidence,
            "revision": self.revision,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self._payload_without_digest(), "content_digest": self.content_digest}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReusableAbstraction:
        return cls(
            abstraction_id=str(data["abstraction_id"]),
            modality=str(data["modality"]),
            kind=str(data["kind"]),
            source_uri=str(data["source_uri"]),
            node_ids=tuple(str(n) for n in data["node_ids"]),
            schema_summary=dict(data["schema_summary"]),
            invariants=tuple(dict(inv) for inv in data["invariants"]),
            predictive_model=dict(data["predictive_model"]),
            confidence=float(data["confidence"]),
            revision=int(data["revision"]),
            content_digest=str(data.get("content_digest", "")),
        )


@dataclass(frozen=True, slots=True)
class DisposalReport:
    """Measured footprint reduction from discarding short-lived raw payloads."""

    disposed_count: int
    ephemeral_bytes_before: int
    ephemeral_bytes_after: int
    total_bytes_before: int
    total_bytes_after: int
    bytes_freed: int
    retention_ratio: float
    abstractions_retained: int
    relationships_retained: int
    nodes_retained: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "disposed_count": self.disposed_count,
            "ephemeral_bytes_before": self.ephemeral_bytes_before,
            "ephemeral_bytes_after": self.ephemeral_bytes_after,
            "total_bytes_before": self.total_bytes_before,
            "total_bytes_after": self.total_bytes_after,
            "bytes_freed": self.bytes_freed,
            "retention_ratio": self.retention_ratio,
            "abstractions_retained": self.abstractions_retained,
            "relationships_retained": self.relationships_retained,
            "nodes_retained": self.nodes_retained,
        }


@dataclass(frozen=True, slots=True)
class ActiveObservationStepResult:
    """Telemetry and state delta for one closed-loop active-observation step."""

    step: int
    selected_targets: tuple[AttentionTargetRecord, ...]
    acquired_node_ids: tuple[str, ...]
    new_node_ids: tuple[str, ...]
    new_relationships_count: int
    residuals_recorded: tuple[PredictiveResidualRecord, ...]
    uncertainty_before: dict[str, float]
    uncertainty_after: dict[str, float]
    bytes_acquired: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "selected_targets": [t.to_dict() for t in self.selected_targets],
            "acquired_node_ids": list(self.acquired_node_ids),
            "new_node_ids": list(self.new_node_ids),
            "new_relationships_count": self.new_relationships_count,
            "residuals_recorded": [r.to_dict() for r in self.residuals_recorded],
            "uncertainty_before": dict(self.uncertainty_before),
            "uncertainty_after": dict(self.uncertainty_after),
            "bytes_acquired": self.bytes_acquired,
        }
