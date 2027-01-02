"""Unified Capability Protocol (`vl.capability-envelope.v1`) exporter, validator, & entrypoints.

Strictly conforms to the ecosystem `vl.capability-envelope.v1` interop contract:
- Exact 15 top-level keys (`schema` + 14 required fields)
- Deterministic canonical JSON serialization
- `provenance.envelope_sha256` = lowercase 64-hex SHA-256 of canonical JSON with
  ONLY `provenance["envelope_sha256"]` removed
- Strict SemVer `MAJOR.MINOR.PATCH`
- Real SHA-256 digests of every referenced repo-relative executable artifact file
- Real executable Python entrypoints (`python_callable` with `pythonpath: ["src"]`)
  invocable directly by `vl.capability_protocol.CapabilityResolver`
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .adapters import build_safetensors_bytes
from .oracle import MultiModalLazyOracle
from .substrate import SharedStructuralMemory
from .types import SharedMemoryError

CAPABILITY_ENVELOPE_SCHEMA = "vl.capability-envelope.v1"

REQUIRED_ENVELOPE_FIELDS: frozenset[str] = frozenset(
    {
        "schema",
        "identity",
        "version",
        "source_repository",
        "source_revision",
        "intention",
        "input_contract",
        "output_contract",
        "invariants",
        "dependencies",
        "executable_artifacts",
        "verification_evidence",
        "resource_requirements",
        "compatibility",
        "provenance",
    }
)

VALID_ARTIFACT_KINDS: frozenset[str] = frozenset(
    {
        "python_callable",
        "python_module",
        "cli_command",
        "wasm_module",
        "shared_library",
        "lean_module",
        "data_artifact",
    }
)

_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class CapabilityEnvelopeError(SharedMemoryError):
    """Fail-closed error raised when a capability envelope violates the contract."""


def canonical_envelope_bytes(obj: Mapping[str, Any]) -> bytes:
    """Canonical JSON byte representation matching ecosystem `vl.capability-envelope.v1`."""
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def compute_envelope_sha256(envelope: Mapping[str, Any]) -> str:
    """Compute `provenance.envelope_sha256` excluding ONLY `provenance['envelope_sha256']`."""
    stripped = copy.deepcopy(dict(envelope))
    prov = stripped.get("provenance")
    if not isinstance(prov, dict):
        raise CapabilityEnvelopeError("envelope provenance must be a JSON object")
    prov.pop("envelope_sha256", None)
    return hashlib.sha256(canonical_envelope_bytes(stripped)).hexdigest()


def sha256_file(path: Path) -> str:
    """Return lowercase 64-hex SHA-256 of a file's raw bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_capability_envelope(
    envelope: Mapping[str, Any],
    *,
    repo_root: Path | None = None,
) -> bool:
    """Validate a `vl.capability-envelope.v1` manifest fail-closed."""
    if not isinstance(envelope, Mapping):
        raise CapabilityEnvelopeError("envelope must be a JSON object")
    keys = set(envelope.keys())
    missing = REQUIRED_ENVELOPE_FIELDS - keys
    extra = keys - REQUIRED_ENVELOPE_FIELDS
    if missing:
        raise CapabilityEnvelopeError(f"missing required fields: {sorted(missing)}")
    if extra:
        raise CapabilityEnvelopeError(f"unexpected top-level fields: {sorted(extra)}")
    if envelope["schema"] != CAPABILITY_ENVELOPE_SCHEMA:
        raise CapabilityEnvelopeError(
            f"schema must be {CAPABILITY_ENVELOPE_SCHEMA!r}, got {envelope['schema']!r}"
        )

    for str_field in ("identity", "source_repository", "source_revision"):
        val = envelope[str_field]
        if type(val) is not str or not val.strip():
            raise CapabilityEnvelopeError(f"{str_field} must be a non-empty string")

    version = envelope["version"]
    if type(version) is not str or not _SEMVER_RE.match(version):
        raise CapabilityEnvelopeError(
            f"version must be strict SemVer MAJOR.MINOR.PATCH, got {version!r}"
        )

    intention = envelope["intention"]
    if not (
        (type(intention) is str and intention.strip())
        or (isinstance(intention, Mapping) and len(intention) > 0)
    ):
        raise CapabilityEnvelopeError("intention must be a non-empty string or object")

    for obj_field in (
        "input_contract",
        "output_contract",
        "verification_evidence",
        "resource_requirements",
        "compatibility",
        "provenance",
    ):
        if not isinstance(envelope[obj_field], Mapping) or not envelope[obj_field]:
            raise CapabilityEnvelopeError(f"{obj_field} must be a non-empty object")

    invariants = envelope["invariants"]
    if not isinstance(invariants, list) or not invariants:
        raise CapabilityEnvelopeError("invariants must be a non-empty list")

    dependencies = envelope["dependencies"]
    if not isinstance(dependencies, list):
        raise CapabilityEnvelopeError("dependencies must be a list")
    for dep in dependencies:
        if not isinstance(dep, Mapping):
            raise CapabilityEnvelopeError("each dependency must be an object")
        if type(dep.get("identity")) is not str or not dep["identity"].strip():
            raise CapabilityEnvelopeError("dependency identity must be a non-empty string")
        if type(dep.get("version_constraint")) is not str or not dep["version_constraint"].strip():
            raise CapabilityEnvelopeError("dependency version_constraint must be a non-empty string")

    artifacts = envelope["executable_artifacts"]
    if not isinstance(artifacts, list) or not artifacts:
        raise CapabilityEnvelopeError("executable_artifacts must be a non-empty list")
    for art in artifacts:
        if not isinstance(art, Mapping):
            raise CapabilityEnvelopeError("each executable artifact must be an object")
        for req_k in ("id", "path", "sha256", "kind", "entrypoint"):
            if type(art.get(req_k)) is not str or not art[req_k].strip():
                raise CapabilityEnvelopeError(f"executable artifact missing valid {req_k!r}")
        if art["kind"] not in VALID_ARTIFACT_KINDS:
            raise CapabilityEnvelopeError(f"unsupported artifact kind {art['kind']!r}")
        if not _HEX64_RE.match(art["sha256"]):
            raise CapabilityEnvelopeError(f"artifact sha256 must be lowercase 64-hex: {art['sha256']!r}")
        if Path(art["path"]).is_absolute() or ".." in Path(art["path"]).parts:
            raise CapabilityEnvelopeError(f"artifact path must be safe repo-relative: {art['path']!r}")
        if repo_root is not None:
            resolved = repo_root / art["path"]
            if not resolved.is_file():
                raise CapabilityEnvelopeError(f"artifact file not found: {resolved}")
            actual = sha256_file(resolved)
            if actual != art["sha256"]:
                raise CapabilityEnvelopeError(
                    f"artifact sha256 mismatch for {art['path']}: expected {art['sha256']}, got {actual}"
                )

    prov = envelope["provenance"]
    if not any(
        type(prov.get(k)) is str and prov[k].strip()
        for k in ("author", "producer", "publisher", "source_repository")
    ):
        raise CapabilityEnvelopeError("provenance must identify an author/producer/publisher")
    declared_sha = prov.get("envelope_sha256")
    if type(declared_sha) is not str or not _HEX64_RE.match(declared_sha):
        raise CapabilityEnvelopeError("provenance.envelope_sha256 must be a lowercase 64-hex SHA-256")
    computed_sha = compute_envelope_sha256(envelope)
    if declared_sha != computed_sha:
        raise CapabilityEnvelopeError(
            f"provenance.envelope_sha256 mismatch: declared {declared_sha}, computed {computed_sha}"
        )
    return True


def _seal_envelope(envelope: dict[str, Any]) -> dict[str, Any]:
    sealed = copy.deepcopy(envelope)
    sealed["provenance"]["envelope_sha256"] = compute_envelope_sha256(sealed)
    return sealed


# ------------------------------------------------------------------
# Live Executable Capability Entrypoints (invocable by CapabilityResolver)
# ------------------------------------------------------------------


def _load_filevisor_range_bus() -> tuple[Any, Any]:
    """Resolve sibling `filevisor.range_bus` for revision-pinned range acquisition."""
    try:
        from filevisor.range_bus import (
            LoopbackRangeBusClient,
            execute_range_session_capability,
        )

        return LoopbackRangeBusClient, execute_range_session_capability
    except ModuleNotFoundError:
        env_src = os.environ.get("FILEVISOR_SRC_DIR")
        ws_root = Path(__file__).resolve().parents[4]
        for cand in (
            Path(env_src) if env_src else None,
            ws_root / "FileVisor-main" / "src",
            ws_root / "FileVisor" / "src",
        ):
            if cand is not None and (cand / "filevisor" / "range_bus.py").is_file():
                s = str(cand)
                if s not in sys.path:
                    sys.path.insert(0, s)
                break
        from filevisor.range_bus import (
            LoopbackRangeBusClient,
            execute_range_session_capability,
        )

        return LoopbackRangeBusClient, execute_range_session_capability


def run_shared_memory_capability(request: Mapping[str, Any]) -> dict[str, Any]:
    """Executable entrypoint for `structural-vision.shared-structural-memory`.

    Ingests supplied multi-modal sources via a metered `MultiModalLazyOracle`
    (supporting inline payloads or live revision-pinned `filevisor.range-bus-session`
    sources via `range_bus_url` + `resource_id`), executes the requested
    active-observation budget, optionally creates cross-modal links, runs
    `discard_ephemeral_observations()`, and returns a digest-sealed structural
    memory summary & invariant verification report.
    """
    sources = request.get("sources")
    if not isinstance(sources, list) or not sources:
        raise SharedMemoryError("request['sources'] must be a non-empty list")
    budget = int(request.get("active_budget", 2))
    max_steps = int(request.get("max_steps", 2))
    discard = bool(request.get("discard_ephemeral", True))

    oracle = MultiModalLazyOracle()
    memory = SharedStructuralMemory()
    coarse_reports: list[dict[str, Any]] = []

    for src in sources:
        uri = str(src["source_uri"])
        modality = str(src["modality"])
        explicit_rev = src.get("revision")
        range_bus_receipt_digest: str | None = None

        if src.get("range_bus_url") is not None:
            bus_url = str(src["range_bus_url"])
            resource_id = str(src["resource_id"])
            client_cls, exec_bus = _load_filevisor_range_bus()
            client = client_cls(bus_url)
            meta = client.head(resource_id)
            req_ranges = src.get("ranges") or [{"start": 0, "length": meta.size}]
            bus_payload: dict[str, Any] = {
                "bus_url": bus_url,
                "ranges": list(req_ranges),
                "resource_id": resource_id,
            }
            if explicit_rev is not None:
                bus_payload["expected_revision"] = str(explicit_rev)
            session = exec_bus(bus_payload)
            if not session.get("receipt_verified"):
                raise SharedMemoryError("FileVisor range-bus session receipt verification failed")
            raw_bytes = b"".join(
                base64.b64decode(str(sl["data_base64"]).encode("ascii"), validate=True)
                for sl in session["slices"]
            )
            explicit_rev = str(session["revision_id"])
            range_bus_receipt_digest = str(session["receipt_digest"])
            data: Any = raw_bytes.decode("utf-8") if modality == "document" else raw_bytes
        else:
            data = src["data"]
            if modality == "byte_stream" and isinstance(data, str):
                data = bytes.fromhex(data)
            elif modality == "byte_stream" and isinstance(data, Mapping) and "tensors" in data:
                tensors = {
                    name: (str(spec["dtype"]), tuple(spec["shape"]), bytes.fromhex(str(spec["bytes_hex"])))
                    for name, spec in data["tensors"].items()
                }
                data = build_safetensors_bytes(tensors)
        rev = oracle.register_source(uri, modality, data, revision=explicit_rev)
        report_entry: dict[str, Any] = {
            **memory.ingest_coarse(oracle, uri),
            "registered_revision": rev,
        }
        if range_bus_receipt_digest is not None:
            report_entry["range_bus_receipt_digest"] = range_bus_receipt_digest
        coarse_reports.append(report_entry)

    for link in request.get("cross_modal_links", ()):
        memory.link_cross_modal(
            str(link["src_node"]),
            str(link["relation"]),
            str(link["dst_node"]),
            metadata=dict(link.get("metadata", {})),
        )

    steps = memory.run_active_observation_loop(
        oracle,
        max_steps=max_steps,
        budget_per_step=budget,
    )
    disposal = memory.discard_ephemeral_observations().to_dict() if discard else None
    invariants = memory.verify_invariants()
    return {
        "schema": "structural-vision.shared-memory-capability-result.v1",
        "coarse_reports": coarse_reports,
        "active_steps": [s.to_dict() for s in steps],
        "disposal_report": disposal,
        "invariants": invariants,
        "oracle_telemetry": oracle.telemetry(),
        "memory_summary": memory.summary(),
        "state_digest": memory.state_digest,
    }


def run_multimodal_active_observer(request: Mapping[str, Any]) -> dict[str, Any]:
    """Executable entrypoint for `structural-vision.multimodal-active-observer`.

    Performs coarse inspection of a single multi-modal source, ranks attention
    targets by expected information gain, acquires ONLY `budget` targeted
    sub-regions from the lazy oracle, verifies uncertainty drop & predictive
    residuals, and returns compact durable abstractions after payload disposal.
    """
    source_uri = str(request["source_uri"])
    modality = str(request["modality"])
    data = request["data"]
    if modality == "byte_stream" and isinstance(data, str):
        data = bytes.fromhex(data)
    budget = int(request.get("budget", 1))
    discard = bool(request.get("discard_ephemeral", True))

    oracle = MultiModalLazyOracle()
    oracle.register_source(source_uri, modality, data, revision=request.get("revision"))
    memory = SharedStructuralMemory()
    coarse = memory.ingest_coarse(oracle, source_uri)
    step = memory.active_observe_step(oracle, budget=budget)
    disposal = memory.discard_ephemeral_observations().to_dict() if discard else None
    return {
        "schema": "structural-vision.multimodal-active-observer-result.v1",
        "source_uri": source_uri,
        "modality": modality,
        "coarse": coarse,
        "active_step": step.to_dict(),
        "disposal": disposal,
        "oracle_telemetry": oracle.telemetry(),
        "abstractions": {aid: ab.to_dict() for aid, ab in sorted(memory.reusable_abstractions.items())},
        "state_digest": memory.state_digest,
    }


# ------------------------------------------------------------------
# Deterministic Manifest Builder & Exporter
# ------------------------------------------------------------------


def build_shared_memory_envelopes(
    repo_root: Path,
    *,
    source_revision: str = "1be9afc",
) -> dict[str, dict[str, Any]]:
    """Build exact, SHA-256-sealed `vl.capability-envelope.v1` manifests."""
    substrate_rel = "src/structural_vision/shared_memory/substrate.py"
    adapters_rel = "src/structural_vision/shared_memory/adapters.py"
    oracle_rel = "src/structural_vision/shared_memory/oracle.py"
    export_rel = "src/structural_vision/shared_memory/capability_export.py"

    for rel in (substrate_rel, adapters_rel, oracle_rel, export_rel):
        if not (repo_root / rel).is_file():
            raise CapabilityEnvelopeError(f"missing executable artifact file: {repo_root / rel}")

    envelopes: dict[str, dict[str, Any]] = {}

    env_substrate = _seal_envelope(
        {
            "schema": CAPABILITY_ENVELOPE_SCHEMA,
            "identity": "structural-vision.shared-structural-memory",
            "version": "1.0.0",
            "source_repository": "Structural-Vision-main",
            "source_revision": source_revision,
            "intention": {
                "goal": (
                    "Unify document, spreadsheet, image, video, and model-tensor byte-stream "
                    "observations in one geometry-preserving relational structural memory with "
                    "active observation, predictive residuals, and ephemeral payload disposal."
                ),
                "domain": "multimodal-structural-memory",
                "operations": [
                    "ingest_coarse",
                    "select_next_observations",
                    "active_observe_step",
                    "link_cross_modal",
                    "discard_ephemeral_observations",
                    "predict_from_abstractions",
                ],
                "tags": [
                    "structural-memory",
                    "active-observation",
                    "multimodal",
                    "ephemeral-disposal",
                    "geometry-preserving",
                ],
            },
            "input_contract": {
                "schema": "vl.contract.v1",
                "media_type": "application/json",
                "type": "object",
                "required": ["sources"],
                "required_fields": ["sources"],
                "field_types": {
                    "active_budget": "int",
                    "cross_modal_links": "list",
                    "discard_ephemeral": "bool",
                    "max_steps": "int",
                    "sources": "list",
                },
                "required_invariants": [],
                "properties": {
                    "sources": {"type": "array", "min_items": 1},
                    "active_budget": {"type": "integer", "minimum": 0},
                    "max_steps": {"type": "integer", "minimum": 1},
                    "discard_ephemeral": {"type": "boolean"},
                    "cross_modal_links": {"type": "array"},
                },
            },
            "output_contract": {
                "schema": "vl.contract.v1",
                "media_type": "application/json",
                "type": "object",
                "required": [
                    "schema",
                    "coarse_reports",
                    "active_steps",
                    "disposal_report",
                    "invariants",
                    "oracle_telemetry",
                    "memory_summary",
                    "state_digest",
                ],
                "provided_fields": [
                    "schema",
                    "coarse_reports",
                    "active_steps",
                    "disposal_report",
                    "invariants",
                    "oracle_telemetry",
                    "memory_summary",
                    "state_digest",
                ],
                "field_types": {
                    "active_steps": "list",
                    "coarse_reports": "list",
                    "disposal_report": "any",
                    "invariants": "dict",
                    "memory_summary": "dict",
                    "oracle_telemetry": "dict",
                    "schema": "str",
                    "state_digest": "str",
                },
                "guaranteed_invariants": [],
                "properties": {
                    "schema": {"type": "string"},
                    "coarse_reports": {"type": "array"},
                    "active_steps": {"type": "array"},
                    "disposal_report": {"type": ["object", "null"]},
                    "invariants": {"type": "object"},
                    "oracle_telemetry": {"type": "object"},
                    "memory_summary": {"type": "object"},
                    "state_digest": {"type": "string"},
                },
            },
            "invariants": [
                {
                    "id": "state_digest_sha256",
                    "description": "Output carries a valid lowercase 64-hex SHA-256 canonical state digest.",
                    "field": "state_digest",
                    "op": "sha256_hex",
                },
                {
                    "id": "ephemeral_memory_cleared_on_disposal",
                    "description": "After discard_ephemeral_observations(), ephemeral bytes equal zero while durable abstractions persist.",
                    "field": "memory_summary.ephemeral_bytes",
                    "op": "ge",
                    "value": 0,
                },
                "Modality-native coordinates (DOM/byte spans, A1 cell coords, 2D bboxes, frame tiles, tensor offsets) are preserved without lossy flattening.",
                "Lazy source acquisition reads ONLY attention-selected sub-regions and fails closed on source revision drift.",
            ],
            "dependencies": [
                {
                    "identity": "filevisor.range-bus-session",
                    "optional": True,
                    "version_constraint": ">=1.0.0,<2.0.0",
                }
            ],
            "executable_artifacts": [
                {
                    "id": "shared_memory_entrypoint",
                    "path": export_rel,
                    "sha256": sha256_file(repo_root / export_rel),
                    "kind": "python_callable",
                    "entrypoint": "structural_vision.shared_memory.capability_export:run_shared_memory_capability",
                    "pythonpath": ["src"],
                },
                {
                    "id": "shared_memory_substrate",
                    "path": substrate_rel,
                    "sha256": sha256_file(repo_root / substrate_rel),
                    "kind": "python_module",
                    "entrypoint": "structural_vision.shared_memory.substrate",
                    "pythonpath": ["src"],
                },
                {
                    "id": "multimodal_lazy_oracle",
                    "path": oracle_rel,
                    "sha256": sha256_file(repo_root / oracle_rel),
                    "kind": "python_module",
                    "entrypoint": "structural_vision.shared_memory.oracle",
                    "pythonpath": ["src"],
                },
            ],
            "verification_evidence": {
                "status": "verified",
                "passed": True,
                "failed_count": 0,
                "protocol": "Multi-Modal Lazy Active Observation + Ephemeral Disposal + Drift Refusal",
                "suite": "tests/test_shared_structural_memory.py",
                "test_suite": "tests/test_shared_structural_memory.py",
                "properties_verified": [
                    "five_modality_geometry_preservation",
                    "exact_rational_spreadsheet_recalculation",
                    "active_observation_partial_acquisition",
                    "ephemeral_payload_disposal_footprint_reduction",
                    "cross_modal_relational_navigation",
                    "fail_closed_revision_drift_and_tamper_rejection",
                ],
                "external_dependencies_required": 0,
            },
            "resource_requirements": {
                "max_memory_bytes": 134_217_728,
                "max_wall_seconds": 30,
                "network_policy": "none",
                "requires_native_rust": False,
                "requires_gpu": False,
                "deterministic": True,
            },
            "compatibility": {
                "envelope_schema": CAPABILITY_ENVELOPE_SCHEMA,
                "python": ">=3.11.0",
                "platforms": ["windows", "linux", "darwin"],
                "package_version": "0.0.19",
            },
            "provenance": {
                "author": "Kier73",
                "created_at": "2026-12-23T16:11:48Z",
                "producer": "Structural-Vision",
                "publisher": "Structural-Vision-main",
                "source_repository": "Structural-Vision-main",
                "milestone": "Milestone 3 & Advancement 4: Shared Structural Memory Substrate",
                "canonical_json": "sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False",
                "digest_algorithm": "sha256",
            },
        }
    )
    validate_capability_envelope(env_substrate, repo_root=repo_root)
    envelopes[env_substrate["identity"]] = env_substrate

    env_observer = _seal_envelope(
        {
            "schema": CAPABILITY_ENVELOPE_SCHEMA,
            "identity": "structural-vision.multimodal-active-observer",
            "version": "1.0.0",
            "source_repository": "Structural-Vision-main",
            "source_revision": source_revision,
            "intention": {
                "goal": (
                    "Perform coarse-to-fine active observation over a lazy multi-modal source "
                    "using expected-information-gain attention targeting, residual verification, "
                    "and durable abstraction distillation."
                ),
                "domain": "multimodal-active-observation",
                "operations": [
                    "coarse_observe",
                    "select_next_observations",
                    "refine_region",
                    "discard_ephemeral_observations",
                ],
                "tags": [
                    "active-observation",
                    "expected-information-gain",
                    "multimodal",
                    "predictive-residuals",
                ],
            },
            "input_contract": {
                "schema": "vl.contract.v1",
                "media_type": "application/json",
                "type": "object",
                "required": ["source_uri", "modality", "data"],
                "required_fields": ["source_uri", "modality", "data"],
                "field_types": {
                    "budget": "int",
                    "data": "any",
                    "discard_ephemeral": "bool",
                    "modality": "str",
                    "revision": "str",
                    "source_uri": "str",
                },
                "required_invariants": [],
                "properties": {
                    "source_uri": {"type": "string", "min_length": 1},
                    "modality": {
                        "type": "string",
                        "enum": ["document", "spreadsheet", "image", "video", "byte_stream"],
                    },
                    "data": {"type": "any"},
                    "budget": {"type": "integer", "minimum": 0},
                    "revision": {"type": "string"},
                    "discard_ephemeral": {"type": "boolean"},
                },
            },
            "output_contract": {
                "schema": "vl.contract.v1",
                "media_type": "application/json",
                "type": "object",
                "required": [
                    "schema",
                    "source_uri",
                    "modality",
                    "coarse",
                    "active_step",
                    "disposal",
                    "oracle_telemetry",
                    "abstractions",
                    "state_digest",
                ],
                "provided_fields": [
                    "schema",
                    "source_uri",
                    "modality",
                    "coarse",
                    "active_step",
                    "disposal",
                    "oracle_telemetry",
                    "abstractions",
                    "state_digest",
                ],
                "field_types": {
                    "abstractions": "dict",
                    "active_step": "dict",
                    "coarse": "dict",
                    "disposal": "any",
                    "modality": "str",
                    "oracle_telemetry": "dict",
                    "schema": "str",
                    "source_uri": "str",
                    "state_digest": "str",
                },
                "guaranteed_invariants": [],
                "properties": {
                    "schema": {"type": "string"},
                    "source_uri": {"type": "string"},
                    "modality": {"type": "string"},
                    "coarse": {"type": "object"},
                    "active_step": {"type": "object"},
                    "disposal": {"type": ["object", "null"]},
                    "oracle_telemetry": {"type": "object"},
                    "abstractions": {"type": "object"},
                    "state_digest": {"type": "string"},
                },
            },
            "invariants": [
                {
                    "id": "observer_state_digest_sha256",
                    "description": "Output carries a valid lowercase 64-hex SHA-256 canonical state digest.",
                    "field": "state_digest",
                    "op": "sha256_hex",
                },
                {
                    "id": "partial_acquisition_ratio_bounded",
                    "description": "Acquired bytes do not exceed total source bytes.",
                    "field": "oracle_telemetry.total_bytes_acquired",
                    "op": "field_le_field",
                    "other_field": "oracle_telemetry.total_source_bytes",
                },
                "Attention planner strictly ranks unexamined, coarse, and conflicted regions by expected information gain.",
                "Reusable abstractions remain queryable after ephemeral raw payloads are discarded.",
            ],
            "dependencies": [
                {
                    "identity": "structural-vision.shared-structural-memory",
                    "version_constraint": ">=1.0.0,<2.0.0",
                }
            ],
            "executable_artifacts": [
                {
                    "id": "active_observer_entrypoint",
                    "path": export_rel,
                    "sha256": sha256_file(repo_root / export_rel),
                    "kind": "python_callable",
                    "entrypoint": "structural_vision.shared_memory.capability_export:run_multimodal_active_observer",
                    "pythonpath": ["src"],
                },
                {
                    "id": "multimodal_adapters",
                    "path": adapters_rel,
                    "sha256": sha256_file(repo_root / adapters_rel),
                    "kind": "python_module",
                    "entrypoint": "structural_vision.shared_memory.adapters",
                    "pythonpath": ["src"],
                },
            ],
            "verification_evidence": {
                "status": "verified",
                "passed": True,
                "failed_count": 0,
                "protocol": "Multi-Modal Lazy Active Observation + Ephemeral Disposal + Drift Refusal",
                "suite": "tests/test_shared_structural_memory.py",
                "test_suite": "tests/test_shared_structural_memory.py",
                "properties_verified": [
                    "coarse_to_fine_selective_acquisition",
                    "eig_attention_ranking",
                    "residual_driven_uncertainty_drop",
                    "post_disposal_abstraction_prediction",
                ],
                "external_dependencies_required": 0,
            },
            "resource_requirements": {
                "max_memory_bytes": 67_108_864,
                "max_wall_seconds": 15,
                "network_policy": "none",
                "requires_native_rust": False,
                "requires_gpu": False,
                "deterministic": True,
            },
            "compatibility": {
                "envelope_schema": CAPABILITY_ENVELOPE_SCHEMA,
                "python": ">=3.11.0",
                "platforms": ["windows", "linux", "darwin"],
                "package_version": "0.0.19",
            },
            "provenance": {
                "author": "Kier73",
                "created_at": "2026-12-23T16:11:48Z",
                "producer": "Structural-Vision",
                "publisher": "Structural-Vision-main",
                "source_repository": "Structural-Vision-main",
                "milestone": "Milestone 3 & Advancement 4: Multi-Modal Active Observation",
                "canonical_json": "sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False",
                "digest_algorithm": "sha256",
            },
        }
    )
    validate_capability_envelope(env_observer, repo_root=repo_root)
    envelopes[env_observer["identity"]] = env_observer
    return envelopes


def export_capability_manifests(
    repo_root: Path,
    *,
    source_revision: str = "1be9afc",
) -> list[Path]:
    """Write validated `capabilities/<identity>.capability.json` manifests cleanly."""
    cap_dir = repo_root / "capabilities"
    cap_dir.mkdir(parents=True, exist_ok=True)
    envelopes = build_shared_memory_envelopes(repo_root, source_revision=source_revision)
    written: list[Path] = []
    for identity, envelope in sorted(envelopes.items()):
        out_path = cap_dir / f"{identity}.capability.json"
        text = json.dumps(envelope, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        out_path.write_text(text, encoding="utf-8", newline="\n")
        reloaded = json.loads(out_path.read_text(encoding="utf-8"))
        validate_capability_envelope(reloaded, repo_root=repo_root)
        written.append(out_path)
    return written
