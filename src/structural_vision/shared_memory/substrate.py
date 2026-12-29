"""Shared Structural Memory Substrate — unified multi-modal relational reasoning & active observation.

Implements all 7 core memory structures in ONE coherent substrate without
flattening any modality's native geometry:
1. `source_linked_observations` — provenance-anchored observations with explicitly separable raw payloads
2. `structural_relationships`   — typed relational graph `(src_node, relation, dst_node, modality, metadata)`
3. `temporal_changes`           — ordered revision/time delta log (additions, modifications, drift, invariants)
4. `uncertainty`                — per-node/per-region epistemic uncertainty (variance, entropy, conflict vs unexamined)
5. `predictive_residuals`       — predicted-vs-observed discrepancies driving refinement & attention
6. `attention_targets`          — EIG-ranked active observation planner (`select_next_observations(budget)`)
7. `reusable_abstractions`      — distilled invariants/schemas/models retained cleanly after `discard_ephemeral_observations()`
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..contracts.canonical import canonical_bytes, canonical_digest
from .adapter_base import AdapterBundle, clamp
from .adapters import get_default_adapters
from .oracle import MultiModalLazyOracle
from .spreadsheet_adapter import evaluate_formula_exact
from .types import (
    SHARED_MEMORY_SCHEMA,
    VALID_MODALITIES,
    VALID_RELATION_MODALITIES,
    ActiveObservationStepResult,
    AttentionTargetRecord,
    DisposalReport,
    PredictiveResidualRecord,
    ReusableAbstraction,
    SharedMemoryError,
    SourceLinkedObservation,
    SourceRevisionDriftError,
    StructuralNode,
    StructuralRelationship,
    TemporalChangeRecord,
    UncertaintyRecord,
    sha256_payload,
)


class SharedStructuralMemory:
    """Unified multi-modal structural memory with active observation & ephemeral disposal."""

    SCHEMA = SHARED_MEMORY_SCHEMA

    def __init__(self, *, adapters: Mapping[str, Any] | None = None) -> None:
        self._adapters: dict[str, Any] = dict(adapters) if adapters is not None else get_default_adapters()
        self._revision: int = 0
        self._step: int = 0

        # Durable structural node registry (lightweight coordinates & summary features, NO raw payloads)
        self._nodes: dict[str, StructuralNode] = {}
        self._source_revisions: dict[str, str] = {}
        self._source_digests: dict[str, str] = {}
        self._acquired_at_revision: dict[str, str] = {}

        # --- All 7 Core Memory Structures ---
        # 1. Source-linked observations (separable ephemeral payloads)
        self.source_linked_observations: dict[str, SourceLinkedObservation] = {}
        # 2. Typed structural relationships (with fast graph adjacency indices)
        self.structural_relationships: list[StructuralRelationship] = []
        self._edge_keys: set[tuple[str, str, str, str]] = set()
        self._out_edges: dict[str, list[StructuralRelationship]] = {}
        self._in_edges: dict[str, list[StructuralRelationship]] = {}
        # 3. Ordered temporal change & drift delta log
        self.temporal_changes: list[TemporalChangeRecord] = []
        # 4. Per-node/per-region epistemic uncertainty
        self.uncertainty: dict[str, UncertaintyRecord] = {}
        # 5. Predictive residuals log (plus fast per-node latest pressure lookup)
        self.predictive_residuals: list[PredictiveResidualRecord] = []
        self._node_residual_pressure: dict[str, float] = {}
        # 6. Active attention targets (kept synchronized via refresh_attention_targets)
        self.attention_targets: tuple[AttentionTargetRecord, ...] = ()
        # 7. Distilled reusable abstractions surviving ephemeral disposal
        self.reusable_abstractions: dict[str, ReusableAbstraction] = {}

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def step(self) -> int:
        return self._step

    @property
    def nodes(self) -> dict[str, StructuralNode]:
        return self._nodes

    def _next_revision(self) -> int:
        self._revision += 1
        return self._revision

    # ------------------------------------------------------------------
    # Low-level structure mutators with temporal change tracking
    # ------------------------------------------------------------------

    def add_node(self, node: StructuralNode, *, revision: int | None = None) -> None:
        rev = self._revision if revision is None else revision
        existing = self._nodes.get(node.node_id)
        before_digest = existing.digest if existing is not None else None
        after_digest = node.digest
        self._nodes[node.node_id] = node

        if existing is None:
            self.temporal_changes.append(
                TemporalChangeRecord(
                    revision=rev,
                    step=self._step,
                    change_kind="added",
                    node_id=node.node_id,
                    modality=node.modality,
                    source_uri=node.source_uri,
                    before_digest=None,
                    after_digest=after_digest,
                    delta_magnitude=1.0,
                    invariant_preserved=True,
                    details={"kind": node.kind, "source_revision": node.source_revision},
                )
            )
        elif before_digest != after_digest:
            # Measure L1 feature delta across shared numeric summary features
            shared_keys = set(existing.summary_features) & set(node.summary_features)
            delta = sum(
                abs(node.summary_features[k] - existing.summary_features[k])
                for k in shared_keys
            )
            rev_changed = existing.source_revision != node.source_revision
            kind = "drift_detected" if rev_changed else "refined"
            self.temporal_changes.append(
                TemporalChangeRecord(
                    revision=rev,
                    step=self._step,
                    change_kind=kind,
                    node_id=node.node_id,
                    modality=node.modality,
                    source_uri=node.source_uri,
                    before_digest=before_digest,
                    after_digest=after_digest,
                    delta_magnitude=delta,
                    invariant_preserved=not rev_changed,
                    details={
                        "previous_source_revision": existing.source_revision,
                        "new_source_revision": node.source_revision,
                    },
                )
            )

    def add_relationship(
        self,
        rel: StructuralRelationship,
        *,
        record_change: bool = False,
        revision: int | None = None,
    ) -> bool:
        if rel.edge_key in self._edge_keys:
            return False
        self._edge_keys.add(rel.edge_key)
        self.structural_relationships.append(rel)
        self._out_edges.setdefault(rel.src_node, []).append(rel)
        self._in_edges.setdefault(rel.dst_node, []).append(rel)
        if record_change:
            rev = self._revision if revision is None else revision
            src_uri = self._nodes[rel.src_node].source_uri if rel.src_node in self._nodes else "cross_modal"
            self.temporal_changes.append(
                TemporalChangeRecord(
                    revision=rev,
                    step=self._step,
                    change_kind="cross_modal_linked" if rel.modality == "cross_modal" else "modified",
                    node_id=rel.src_node,
                    modality=rel.modality,
                    source_uri=src_uri,
                    before_digest=None,
                    after_digest=canonical_digest("structural-vision.edge.v1", rel.to_dict()),
                    delta_magnitude=rel.weight,
                    invariant_preserved=True,
                    details={"relation": rel.relation, "dst_node": rel.dst_node},
                )
            )
        return True

    def link_cross_modal(
        self,
        src_node: str,
        relation: str,
        dst_node: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        weight: float = 1.0,
    ) -> StructuralRelationship:
        """Create an explicit cross-modal relational link between two existing nodes."""
        if src_node not in self._nodes:
            raise SharedMemoryError(f"unknown src_node {src_node!r}")
        if dst_node not in self._nodes:
            raise SharedMemoryError(f"unknown dst_node {dst_node!r}")
        rev = self._next_revision()
        meta = {
            "src_modality": self._nodes[src_node].modality,
            "dst_modality": self._nodes[dst_node].modality,
            **dict(metadata or {}),
        }
        rel = StructuralRelationship(
            src_node=src_node,
            relation=relation,
            dst_node=dst_node,
            modality="cross_modal",
            metadata=meta,
            weight=weight,
        )
        self.add_relationship(rel, record_change=True, revision=rev)
        self.refresh_attention_targets()
        return rel

    def register_observation(self, obs: SourceLinkedObservation) -> None:
        self.source_linked_observations[obs.observation_id] = obs

    def update_uncertainty(self, record: UncertaintyRecord) -> None:
        self.uncertainty[record.node_id] = record

    def record_residual(self, record: PredictiveResidualRecord) -> None:
        self.predictive_residuals.append(record)
        prev = self._node_residual_pressure.get(record.node_id, 0.0)
        pressure = record.normalized_residual + (0.35 if record.exceeded_threshold else 0.0)
        self._node_residual_pressure[record.node_id] = max(prev * 0.5, pressure)

    def record_prediction_and_residual(
        self,
        node_id: str,
        metric_name: str,
        *,
        predicted: float,
        observed: float,
        threshold: float = 0.15,
        metadata: Mapping[str, Any] | None = None,
    ) -> PredictiveResidualRecord:
        """Compare a prediction against a new observation and update uncertainty."""
        if node_id not in self._nodes:
            raise SharedMemoryError(f"unknown node_id {node_id!r}")
        node = self._nodes[node_id]
        rev = self._next_revision()
        mag = abs(observed - predicted)
        norm = mag / max(1.0, abs(predicted), abs(observed))
        exceeded = norm > threshold
        rec = PredictiveResidualRecord(
            residual_id=f"res:{node.modality}:{node_id}:{metric_name}:r{rev}",
            node_id=node_id,
            modality=node.modality,
            revision=rev,
            metric_name=metric_name,
            predicted=predicted,
            observed=observed,
            residual_magnitude=mag,
            normalized_residual=norm,
            exceeded_threshold=exceeded,
            metadata=dict(metadata or {}),
        )
        self.record_residual(rec)
        # Update epistemic uncertainty according to residual agreement vs conflict
        prior_unc = self.uncertainty.get(node_id)
        if exceeded:
            self.update_uncertainty(
                UncertaintyRecord(
                    node_id=node_id,
                    modality=node.modality,
                    epistemic_uncertainty=clamp(max(0.65, norm), 0.5, 0.98),
                    variance=mag * mag,
                    entropy=prior_unc.entropy if prior_unc else 0.5,
                    status="conflict",
                    reason=f"residual_exceeded_threshold:{metric_name}",
                    revision=rev,
                    acquisition_cost=prior_unc.acquisition_cost if prior_unc else 1.0,
                )
            )
        else:
            new_u = clamp((prior_unc.epistemic_uncertainty if prior_unc else 0.3) * 0.25, 0.02, 0.15)
            self.update_uncertainty(
                UncertaintyRecord(
                    node_id=node_id,
                    modality=node.modality,
                    epistemic_uncertainty=new_u,
                    variance=mag * mag,
                    entropy=prior_unc.entropy if prior_unc else 0.0,
                    status="refined",
                    reason=f"prediction_confirmed:{metric_name}",
                    revision=rev,
                    acquisition_cost=1.0,
                )
            )
        self.refresh_attention_targets()
        return rec

    def _apply_bundle(self, bundle: AdapterBundle, *, revision: int) -> dict[str, Any]:
        # Detect source revision drift if same source_uri re-ingested under a new revision
        prior_rev = self._source_revisions.get(bundle.source_uri)
        prior_digest = self._source_digests.get(bundle.source_uri)
        bundle_digest = sha256_payload(
            {
                "source_uri": bundle.source_uri,
                "source_revision": bundle.source_revision,
                "nodes": [n.digest for n in bundle.nodes],
            }
        )
        if prior_rev is not None and prior_rev != bundle.source_revision:
            self.temporal_changes.append(
                TemporalChangeRecord(
                    revision=revision,
                    step=self._step,
                    change_kind="drift_detected",
                    node_id=bundle.nodes[0].node_id if bundle.nodes else bundle.source_uri,
                    modality=bundle.modality,
                    source_uri=bundle.source_uri,
                    before_digest=prior_digest,
                    after_digest=bundle_digest,
                    delta_magnitude=1.0,
                    invariant_preserved=False,
                    details={
                        "previous_source_revision": prior_rev,
                        "new_source_revision": bundle.source_revision,
                    },
                )
            )
        self._source_revisions[bundle.source_uri] = bundle.source_revision
        self._source_digests[bundle.source_uri] = bundle_digest

        new_node_ids: list[str] = []
        for node in bundle.nodes:
            if node.node_id not in self._nodes:
                new_node_ids.append(node.node_id)
            self.add_node(node, revision=revision)

        new_rels = 0
        for rel in bundle.relationships:
            if self.add_relationship(rel, record_change=False, revision=revision):
                new_rels += 1

        for obs in bundle.observations:
            self.register_observation(obs)

        for unc in bundle.uncertainties:
            self.update_uncertainty(unc)

        for res in bundle.residuals:
            self.record_residual(res)

        for abs_rec in bundle.abstractions:
            self.reusable_abstractions[abs_rec.abstraction_id] = abs_rec
            # Log invariant verification status
            all_ok = all(inv.get("holds", True) and inv.get("all_claimed_match", True) for inv in abs_rec.invariants)
            self.temporal_changes.append(
                TemporalChangeRecord(
                    revision=revision,
                    step=self._step,
                    change_kind="invariant_verified" if all_ok else "invariant_violated",
                    node_id=abs_rec.abstraction_id,
                    modality=abs_rec.modality,
                    source_uri=abs_rec.source_uri,
                    before_digest=None,
                    after_digest=abs_rec.content_digest,
                    delta_magnitude=0.0 if all_ok else 1.0,
                    invariant_preserved=all_ok,
                    details={"kind": abs_rec.kind, "invariant_count": len(abs_rec.invariants)},
                )
            )

        self.refresh_attention_targets()
        return {
            "new_node_ids": new_node_ids,
            "new_relationships_count": new_rels,
            "residuals": tuple(bundle.residuals),
        }

    # ------------------------------------------------------------------
    # Multi-modal coarse & full ingestion
    # ------------------------------------------------------------------

    def ingest_coarse(
        self,
        oracle: MultiModalLazyOracle,
        source_uri: str,
        *,
        keyframe_stride: int = 2,
        coarse_grid: int = 2,
    ) -> dict[str, Any]:
        """Coarse-inspect ONE source via the lazy oracle without acquiring full payloads."""
        rev = self._next_revision()
        info = oracle.get_source_info(source_uri)
        modality = info["modality"]
        adapter = self._adapters.get(modality)
        if adapter is None:
            raise SharedMemoryError(f"no adapter registered for modality {modality!r}")
        coarse_slice = oracle.read_coarse(
            source_uri,
            keyframe_stride=keyframe_stride,
            coarse_grid=coarse_grid,
        )
        if modality == "byte_stream":
            bundle = adapter.coarse_observe(
                source_uri,
                coarse_slice.payload,
                source_revision=coarse_slice.source_revision,
                revision=rev,
                total_bytes=int(info["total_bytes"]),
            )
        else:
            bundle = adapter.coarse_observe(
                source_uri,
                coarse_slice.payload,
                source_revision=coarse_slice.source_revision,
                revision=rev,
            )
        applied = self._apply_bundle(bundle, revision=rev)
        return {
            "source_uri": source_uri,
            "modality": modality,
            "source_revision": coarse_slice.source_revision,
            "bytes_acquired": coarse_slice.bytes_read,
            "new_nodes": len(applied["new_node_ids"]),
            "new_relationships": applied["new_relationships_count"],
        }

    def ingest_full(
        self,
        modality: str,
        source_uri: str,
        data: Any,
        *,
        source_revision: str = "rev:1",
    ) -> dict[str, Any]:
        """Directly ingest a complete multi-modal artifact without a lazy oracle."""
        if modality not in VALID_MODALITIES:
            raise SharedMemoryError(f"unsupported modality {modality!r}")
        adapter = self._adapters.get(modality)
        if adapter is None:
            raise SharedMemoryError(f"no adapter registered for modality {modality!r}")
        rev = self._next_revision()
        bundle = adapter.observe(
            source_uri,
            data,
            source_revision=source_revision,
            revision=rev,
        )
        applied = self._apply_bundle(bundle, revision=rev)
        return {
            "source_uri": source_uri,
            "modality": modality,
            "source_revision": source_revision,
            "new_nodes": len(applied["new_node_ids"]),
            "new_relationships": applied["new_relationships_count"],
        }

    # ------------------------------------------------------------------
    # 6. Active Observation Attention Planner (Expected Information Gain)
    # ------------------------------------------------------------------

    def _node_degree(self, node_id: str) -> int:
        return len(self._out_edges.get(node_id, ())) + len(self._in_edges.get(node_id, ()))

    def refresh_attention_targets(self) -> tuple[AttentionTargetRecord, ...]:
        """Recompute EIG-ranked attention targets across all unexamined/coarse/conflict nodes."""
        max_deg = max((self._node_degree(nid) for nid in self._nodes), default=1)
        log_denom = math.log2(2.0 + max_deg)
        ranked: list[AttentionTargetRecord] = []

        for nid, unc in self.uncertainty.items():
            if not unc.needs_observation:
                continue
            node = self._nodes.get(nid)
            if node is None:
                continue
            # Spreadsheet circular references cannot be resolved by re-reading identical cells,
            # but are still surfaced as conflict attention targets unless explicitly resolved.
            norm_ent = clamp(unc.entropy / 8.0, 0.0, 1.0)
            res_pressure = clamp(self._node_residual_pressure.get(nid, 0.0), 0.0, 1.5)
            deg_bonus = math.log2(1.0 + self._node_degree(nid)) / log_denom
            conflict_bonus = 0.45 if unc.status == "conflict" else 0.0
            eig = (
                0.55 * unc.epistemic_uncertainty
                + 0.15 * norm_ent
                + 0.20 * res_pressure
                + 0.10 * deg_bonus
                + conflict_bonus
            )
            cost = max(0.25, unc.acquisition_cost)
            # Soft cost damping (log-cost) so high-EIG larger sections aren't starved by tiny stubs
            priority = eig / (1.0 + 0.15 * math.log2(1.0 + cost))
            ranked.append(
                AttentionTargetRecord(
                    node_id=nid,
                    modality=node.modality,
                    source_uri=node.source_uri,
                    native_address=dict(node.native_address),
                    expected_information_gain=eig,
                    epistemic_uncertainty=unc.epistemic_uncertainty,
                    residual_pressure=res_pressure,
                    acquisition_cost=cost,
                    priority_score=priority,
                    status=unc.status,
                    reason=unc.reason,
                )
            )

        ranked.sort(
            key=lambda t: (-t.priority_score, -t.expected_information_gain, t.node_id)
        )
        self.attention_targets = tuple(ranked)
        return self.attention_targets

    def select_next_observations(
        self,
        budget: int,
        *,
        modalities: Sequence[str] | None = None,
        cost_budget: float | None = None,
        include_conflicts: bool = True,
        allow_reacquire: bool = False,
    ) -> tuple[AttentionTargetRecord, ...]:
        """Select up to `budget` highest-EIG regions to acquire next."""
        if type(budget) is not int or budget < 0:
            raise SharedMemoryError("budget must be a non-negative integer")
        if cost_budget is not None and (cost_budget < 0 or not math.isfinite(cost_budget)):
            raise SharedMemoryError("cost_budget must be a non-negative finite number")
        allowed = set(modalities) if modalities is not None else None
        if allowed is not None:
            unknown = allowed - VALID_MODALITIES
            if unknown:
                raise SharedMemoryError(f"unknown modalities in filter: {sorted(unknown)}")

        candidates = self.refresh_attention_targets()
        selected: list[AttentionTargetRecord] = []
        spent = 0.0
        for target in candidates:
            if len(selected) >= budget:
                break
            if allowed is not None and target.modality not in allowed:
                continue
            if not include_conflicts and target.status == "conflict":
                continue
            node = self._nodes.get(target.node_id)
            if (
                not allow_reacquire
                and node is not None
                and self._acquired_at_revision.get(target.node_id) == node.source_revision
            ):
                continue
            if cost_budget is not None and spent + target.acquisition_cost > cost_budget:
                continue
            selected.append(target)
            spent += target.acquisition_cost
        return tuple(selected)

    def _known_spreadsheet_values(self, source_uri: str, sheet: str) -> dict[str, Fraction]:
        known: dict[str, Fraction] = {}
        for node in self._nodes.values():
            if node.modality != "spreadsheet" or node.source_uri != source_uri:
                continue
            if node.native_address.get("sheet") != sheet:
                continue
            a1 = node.native_address.get("a1")
            exact_str = node.metadata.get("exact_rational")
            if a1 and exact_str is not None:
                try:
                    known[str(a1).upper()] = Fraction(str(exact_str))
                except ValueError:
                    pass
        return known

    def active_observe_step(
        self,
        oracle: MultiModalLazyOracle,
        *,
        budget: int = 1,
        modalities: Sequence[str] | None = None,
        cost_budget: float | None = None,
    ) -> ActiveObservationStepResult:
        """Execute ONE closed-loop active observation step:

        select attention targets -> acquire ONLY targeted sub-regions from lazy
        oracle (pinning source revision fail-closed) -> update relational graph
        -> compute predictive residuals -> drop epistemic uncertainty -> update
        reusable abstractions.
        """
        targets = self.select_next_observations(
            budget,
            modalities=modalities,
            cost_budget=cost_budget,
        )
        self._step += 1
        step_num = self._step

        unc_before: dict[str, float] = {}
        unc_after: dict[str, float] = {}
        acquired_ids: list[str] = []
        all_new_nodes: list[str] = []
        total_new_rels = 0
        all_residuals: list[PredictiveResidualRecord] = []
        total_bytes = 0

        for target in targets:
            node = self._nodes[target.node_id]
            unc_before[target.node_id] = self.uncertainty[target.node_id].epistemic_uncertainty
            try:
                region_slice = oracle.read_region(
                    target.source_uri,
                    target.native_address,
                    expected_revision=node.source_revision,
                )
            except SourceRevisionDriftError:
                rev = self._next_revision()
                self.temporal_changes.append(
                    TemporalChangeRecord(
                        revision=rev,
                        step=step_num,
                        change_kind="drift_detected",
                        node_id=target.node_id,
                        modality=target.modality,
                        source_uri=target.source_uri,
                        before_digest=node.digest,
                        after_digest=None,
                        delta_magnitude=1.0,
                        invariant_preserved=False,
                        details={"expected_revision": node.source_revision, "refused_fail_closed": True},
                    )
                )
                raise

            total_bytes += region_slice.bytes_read
            rev = self._next_revision()
            adapter = self._adapters[target.modality]
            if target.modality == "spreadsheet":
                sheet = str(target.native_address.get("sheet", "Sheet1"))
                known = self._known_spreadsheet_values(target.source_uri, sheet)
                bundle = adapter.refine_region(
                    node,
                    region_slice.payload,
                    source_revision=region_slice.source_revision,
                    revision=rev,
                    known_values=known,
                )
            elif target.modality == "byte_stream":
                bundle = adapter.refine_region(
                    node,
                    region_slice.payload,
                    source_revision=region_slice.source_revision,
                    revision=rev,
                    peer_sections=self._nodes,
                )
            else:
                bundle = adapter.refine_region(
                    node,
                    region_slice.payload,
                    source_revision=region_slice.source_revision,
                    revision=rev,
                )

            applied = self._apply_bundle(bundle, revision=rev)
            self._acquired_at_revision[target.node_id] = region_slice.source_revision
            acquired_ids.append(target.node_id)
            all_new_nodes.extend(applied["new_node_ids"])
            total_new_rels += applied["new_relationships_count"]
            all_residuals.extend(applied["residuals"])
            unc_after[target.node_id] = self.uncertainty[target.node_id].epistemic_uncertainty

        self.refresh_attention_targets()
        return ActiveObservationStepResult(
            step=step_num,
            selected_targets=targets,
            acquired_node_ids=tuple(acquired_ids),
            new_node_ids=tuple(all_new_nodes),
            new_relationships_count=total_new_rels,
            residuals_recorded=tuple(all_residuals),
            uncertainty_before=unc_before,
            uncertainty_after=unc_after,
            bytes_acquired=total_bytes,
        )

    def run_active_observation_loop(
        self,
        oracle: MultiModalLazyOracle,
        *,
        max_steps: int = 5,
        budget_per_step: int = 1,
        modalities: Sequence[str] | None = None,
        uncertainty_threshold: float = 0.2,
    ) -> list[ActiveObservationStepResult]:
        """Run active observation steps until budget exhausted or uncertainty below threshold."""
        if max_steps < 1 or budget_per_step < 1:
            raise SharedMemoryError("max_steps and budget_per_step must be >= 1")
        history: list[ActiveObservationStepResult] = []
        for _ in range(max_steps):
            targets = self.select_next_observations(budget_per_step, modalities=modalities)
            if not targets or all(t.epistemic_uncertainty <= uncertainty_threshold for t in targets):
                break
            step_result = self.active_observe_step(
                oracle,
                budget=budget_per_step,
                modalities=modalities,
            )
            history.append(step_result)
        return history

    # ------------------------------------------------------------------
    # 7. Ephemeral Observation Payload Disposal & Memory Accounting
    # ------------------------------------------------------------------

    def ephemeral_memory_bytes(self) -> int:
        """Total bytes currently held in short-lived raw observation payloads."""
        return sum(obs.active_payload_bytes() for obs in self.source_linked_observations.values())

    def durable_memory_bytes(self) -> int:
        """Canonical UTF-8 bytes of durable structure (nodes, edges, abstractions, metadata)."""
        durable_payload = {
            "nodes": {nid: n.to_dict() for nid, n in sorted(self._nodes.items())},
            "structural_relationships": [r.to_dict() for r in self.structural_relationships],
            "reusable_abstractions": {
                aid: a.to_dict() for aid, a in sorted(self.reusable_abstractions.items())
            },
            "uncertainty": {nid: u.to_dict() for nid, u in sorted(self.uncertainty.items())},
        }
        return len(canonical_bytes(durable_payload))

    def total_memory_bytes(self) -> int:
        return self.ephemeral_memory_bytes() + self.durable_memory_bytes()

    def discard_ephemeral_observations(
        self,
        *,
        max_age_revisions: int | None = None,
        modalities: Sequence[str] | None = None,
    ) -> DisposalReport:
        """Purge short-lived raw observation payloads while preserving durable structure."""
        allowed = set(modalities) if modalities is not None else None
        ephemeral_before = self.ephemeral_memory_bytes()
        total_before = self.total_memory_bytes()
        disposed = 0
        freed_total = 0

        for obs in self.source_linked_observations.values():
            if obs.payload_disposed or obs.payload is None:
                continue
            if allowed is not None and obs.modality not in allowed:
                continue
            if max_age_revisions is not None:
                age = self._revision - obs.revision_recorded
                if age < max_age_revisions:
                    continue
            freed = obs.discard_payload()
            if freed > 0 or obs.payload_disposed:
                disposed += 1
                freed_total += freed

        ephemeral_after = self.ephemeral_memory_bytes()
        total_after = self.total_memory_bytes()
        rev = self._next_revision()
        self.temporal_changes.append(
            TemporalChangeRecord(
                revision=rev,
                step=self._step,
                change_kind="ephemeral_disposed",
                node_id="memory:ephemeral_pool",
                modality="cross_modal",
                source_uri="memory://substrate",
                before_digest=None,
                after_digest=canonical_digest(
                    "structural-vision.disposal.v1",
                    {
                        "disposed_count": disposed,
                        "bytes_freed": freed_total,
                        "abstractions_retained": len(self.reusable_abstractions),
                    },
                ),
                delta_magnitude=float(freed_total),
                invariant_preserved=True,
                details={
                    "disposed_count": disposed,
                    "ephemeral_bytes_before": ephemeral_before,
                    "ephemeral_bytes_after": ephemeral_after,
                },
            )
        )
        retention_ratio = total_after / total_before if total_before > 0 else 1.0
        return DisposalReport(
            disposed_count=disposed,
            ephemeral_bytes_before=ephemeral_before,
            ephemeral_bytes_after=ephemeral_after,
            total_bytes_before=total_before,
            total_bytes_after=total_after,
            bytes_freed=freed_total,
            retention_ratio=retention_ratio,
            abstractions_retained=len(self.reusable_abstractions),
            relationships_retained=len(self.structural_relationships),
            nodes_retained=len(self._nodes),
        )

    # ------------------------------------------------------------------
    # Cross-modal & Geometry-preserving Graph Queries
    # ------------------------------------------------------------------

    def query_relationships(
        self,
        *,
        src_node: str | None = None,
        dst_node: str | None = None,
        relation: str | None = None,
        modality: str | None = None,
    ) -> tuple[StructuralRelationship, ...]:
        if modality is not None and modality not in VALID_RELATION_MODALITIES:
            raise SharedMemoryError(f"unknown modality filter {modality!r}")
        if src_node is not None:
            pool = self._out_edges.get(src_node, ())
        elif dst_node is not None:
            pool = self._in_edges.get(dst_node, ())
        else:
            pool = self.structural_relationships
        return tuple(
            rel
            for rel in pool
            if (src_node is None or rel.src_node == src_node)
            and (dst_node is None or rel.dst_node == dst_node)
            and (relation is None or rel.relation == relation)
            and (modality is None or rel.modality == modality)
        )

    def neighbors(
        self,
        node_id: str,
        *,
        direction: str = "out",
        relation: str | None = None,
        modality: str | None = None,
    ) -> tuple[StructuralNode, ...]:
        if direction not in {"out", "in", "both"}:
            raise SharedMemoryError("direction must be 'out', 'in', or 'both'")
        neighbor_ids: list[str] = []
        seen: set[str] = set()
        if direction in {"out", "both"}:
            for rel in self._out_edges.get(node_id, ()):
                if (
                    (relation is None or rel.relation == relation)
                    and (modality is None or rel.modality == modality)
                    and rel.dst_node not in seen
                    and rel.dst_node in self._nodes
                ):
                    seen.add(rel.dst_node)
                    neighbor_ids.append(rel.dst_node)
        if direction in {"in", "both"}:
            for rel in self._in_edges.get(node_id, ()):
                if (
                    (relation is None or rel.relation == relation)
                    and (modality is None or rel.modality == modality)
                    and rel.src_node not in seen
                    and rel.src_node in self._nodes
                ):
                    seen.add(rel.src_node)
                    neighbor_ids.append(rel.src_node)
        return tuple(self._nodes[nid] for nid in neighbor_ids)

    def shortest_path(
        self,
        src_node: str,
        dst_node: str,
        *,
        max_depth: int = 12,
        directed: bool = False,
        allowed_modalities: Sequence[str] | None = None,
    ) -> tuple[StructuralRelationship, ...] | None:
        """BFS shortest relational path across intra-modal and cross-modal edges."""
        if src_node not in self._nodes or dst_node not in self._nodes:
            return None
        if src_node == dst_node:
            return ()
        allowed = set(allowed_modalities) if allowed_modalities is not None else None
        queue: deque[tuple[str, tuple[StructuralRelationship, ...]]] = deque([(src_node, ())])
        visited: set[str] = {src_node}
        while queue:
            cur, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            candidates: list[tuple[str, StructuralRelationship]] = [
                (rel.dst_node, rel) for rel in self._out_edges.get(cur, ())
            ]
            if not directed:
                candidates.extend((rel.src_node, rel) for rel in self._in_edges.get(cur, ()))
            for nxt, rel in candidates:
                if allowed is not None and rel.modality not in allowed:
                    continue
                if nxt == dst_node:
                    return (*path, rel)
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, (*path, rel)))
        return None

    def cross_modal_subgraph(self, seed_node: str, *, max_hops: int = 3) -> dict[str, Any]:
        """Extract a multi-hop neighborhood spanning all connected modalities."""
        if seed_node not in self._nodes:
            raise SharedMemoryError(f"unknown seed_node {seed_node!r}")
        visited: set[str] = {seed_node}
        frontier: deque[tuple[str, int]] = deque([(seed_node, 0)])
        edges_seen: set[tuple[str, str, str, str]] = set()
        edges: list[StructuralRelationship] = []

        while frontier:
            cur, depth = frontier.popleft()
            if depth >= max_hops:
                continue
            for rel in (*self._out_edges.get(cur, ()), *self._in_edges.get(cur, ())):
                nxt = rel.dst_node if rel.src_node == cur else rel.src_node
                if rel.edge_key not in edges_seen:
                    edges_seen.add(rel.edge_key)
                    edges.append(rel)
                if nxt not in visited and nxt in self._nodes:
                    visited.add(nxt)
                    frontier.append((nxt, depth + 1))

        nodes = [self._nodes[nid] for nid in sorted(visited)]
        modalities_present = sorted({n.modality for n in nodes})
        return {
            "seed_node": seed_node,
            "max_hops": max_hops,
            "modalities": modalities_present,
            "node_ids": [n.node_id for n in nodes],
            "relationship_count": len(edges),
            "relationships": [e.to_dict() for e in edges],
        }

    def query_by_modality(self, modality: str) -> tuple[StructuralNode, ...]:
        if modality not in VALID_MODALITIES:
            raise SharedMemoryError(f"unsupported modality {modality!r}")
        return tuple(
            node for nid, node in sorted(self._nodes.items()) if node.modality == modality
        )

    def query_by_coordinate(
        self,
        modality: str,
        predicate: Callable[[Mapping[str, Any]], bool],
    ) -> tuple[StructuralNode, ...]:
        """Filter nodes using their preserved native modality coordinate mapping."""
        return tuple(
            node for node in self.query_by_modality(modality) if predicate(node.native_address)
        )

    # ------------------------------------------------------------------
    # Durable Prediction & Invariant Verification (works AFTER disposal!)
    # ------------------------------------------------------------------

    def predict_from_abstractions(
        self,
        node_id: str,
        metric_name: str,
        *,
        override_inputs: Mapping[str, float | int | Fraction] | None = None,
    ) -> dict[str, Any]:
        """Predict a node metric using ONLY distilled `reusable_abstractions` (zero raw payloads)."""
        if node_id not in self._nodes:
            raise SharedMemoryError(f"unknown node_id {node_id!r}")
        node = self._nodes[node_id]

        # Collect relevant abstractions referencing this node or its source_uri
        relevant = [
            a
            for a in self.reusable_abstractions.values()
            if node_id in a.node_ids or a.source_uri == node.source_uri
        ]
        # Prefer higher-confidence, more-recent abstractions
        relevant.sort(key=lambda a: (a.confidence, a.revision, a.abstraction_id), reverse=True)

        for ab in relevant:
            pm = ab.predictive_model
            mtype = pm.get("model_type")

            if node.modality == "document":
                if mtype == "observed_section_metrics" and node_id in ab.node_ids:
                    metrics = pm.get("metrics", {})
                    if metric_name in metrics:
                        return {
                            "node_id": node_id,
                            "metric_name": metric_name,
                            "predicted": float(metrics[metric_name]),
                            "abstraction_id": ab.abstraction_id,
                            "confidence": ab.confidence,
                        }
                if mtype == "bytes_to_word_density":
                    preds = pm.get("section_predictions", {}).get(node_id, {})
                    if metric_name in preds:
                        return {
                            "node_id": node_id,
                            "metric_name": metric_name,
                            "predicted": float(preds[metric_name]),
                            "abstraction_id": ab.abstraction_id,
                            "confidence": ab.confidence,
                        }

            if node.modality == "spreadsheet":
                a1 = str(node.native_address.get("a1", "")).upper()
                if mtype in {"exact_rational_cell_values", "formula_dependency_equations"}:
                    exact_map = {k: Fraction(v) for k, v in pm.get("exact_values", {}).items()}
                    if override_inputs:
                        for k, v in override_inputs.items():
                            exact_map[str(k).upper()] = Fraction(str(v))
                        formulas = pm.get("formulas", {})
                        if a1 in formulas:
                            recalc = evaluate_formula_exact(formulas[a1], exact_map)
                            return {
                                "node_id": node_id,
                                "metric_name": metric_name,
                                "predicted": float(recalc),
                                "exact_rational": str(recalc),
                                "abstraction_id": ab.abstraction_id,
                                "confidence": ab.confidence,
                            }
                    if a1 in exact_map:
                        return {
                            "node_id": node_id,
                            "metric_name": metric_name,
                            "predicted": float(exact_map[a1]),
                            "exact_rational": str(exact_map[a1]),
                            "abstraction_id": ab.abstraction_id,
                            "confidence": ab.confidence,
                        }

            if (
                node.modality == "image"
                and mtype in {"subtile_mean_lookup", "quadtree_tile_means"}
                and metric_name in {"mean", "tile_mean_intensity"}
            ):
                tile_means = pm.get("tile_means", {})
                if node_id in tile_means:
                    return {
                        "node_id": node_id,
                        "metric_name": metric_name,
                        "predicted": float(tile_means[node_id]),
                        "abstraction_id": ab.abstraction_id,
                        "confidence": ab.confidence,
                    }

            if node.modality == "video":
                if (
                    mtype == "observed_frame_tile_mean"
                    and node_id in ab.node_ids
                    and metric_name in {"mean", "temporal_interpolated_mean"}
                ):
                    return {
                        "node_id": node_id,
                        "metric_name": metric_name,
                        "predicted": float(pm["observed_mean"]),
                        "abstraction_id": ab.abstraction_id,
                        "confidence": ab.confidence,
                    }
                if mtype == "piecewise_linear_temporal_interpolation":
                    tkey = f"{node.native_address.get('tile_x')}_{node.native_address.get('tile_y')}"
                    p_means = pm.get("persistent_tile_means", {})
                    if tkey in p_means and metric_name in {"mean", "temporal_interpolated_mean"}:
                        return {
                            "node_id": node_id,
                            "metric_name": metric_name,
                            "predicted": float(p_means[tkey]),
                            "abstraction_id": ab.abstraction_id,
                            "confidence": ab.confidence,
                        }

            if node.modality == "byte_stream":
                if (
                    mtype == "byte_slice_moments_and_periodicity"
                    and node_id in ab.node_ids
                    and metric_name in pm
                ):
                    return {
                        "node_id": node_id,
                        "metric_name": metric_name,
                        "predicted": float(pm[metric_name]),
                        "abstraction_id": ab.abstraction_id,
                        "confidence": ab.confidence,
                    }
                if mtype == "section_entropy_prior" and metric_name in {"entropy", "byte_entropy"}:
                    priors = pm.get("section_entropy_priors", {})
                    if node_id in priors:
                        return {
                            "node_id": node_id,
                            "metric_name": metric_name,
                            "predicted": float(priors[node_id]),
                            "abstraction_id": ab.abstraction_id,
                            "confidence": ab.confidence,
                        }

        # Fallback to durable summary feature on the node itself (never touches raw payload!)
        if metric_name in node.summary_features:
            return {
                "node_id": node_id,
                "metric_name": metric_name,
                "predicted": float(node.summary_features[metric_name]),
                "abstraction_id": None,
                "confidence": 0.5,
            }
        raise SharedMemoryError(
            f"no distilled abstraction or summary feature predicts {metric_name!r} for {node_id!r}"
        )

    def verify_invariants(self) -> dict[str, Any]:
        """Verify structural invariants retained across all durable abstractions."""
        checked = 0
        passed = 0
        violations: list[dict[str, Any]] = []
        for aid, ab in sorted(self.reusable_abstractions.items()):
            for inv in ab.invariants:
                checked += 1
                ok = True
                if inv.get("holds") is False:
                    ok = False
                if inv.get("all_claimed_match") is False:
                    ok = False
                if inv.get("acyclic") is False:
                    ok = False
                if inv.get("all_dtype_aligned") is False:
                    ok = False
                if ok:
                    passed += 1
                else:
                    violations.append(
                        {
                            "abstraction_id": aid,
                            "modality": ab.modality,
                            "invariant": dict(inv),
                        }
                    )
        return {
            "checked": checked,
            "passed": passed,
            "violations": violations,
            "all_passed": len(violations) == 0,
        }

    # ------------------------------------------------------------------
    # Canonical Serialization & PersistentStructuralMemory Integration
    # ------------------------------------------------------------------

    def to_dict(self, *, include_ephemeral_payloads: bool = False) -> dict[str, Any]:
        payload = {
            "schema": self.SCHEMA,
            "revision": self._revision,
            "step": self._step,
            "nodes": {nid: n.to_dict() for nid, n in sorted(self._nodes.items())},
            "source_linked_observations": {
                oid: obs.to_dict(include_payload=include_ephemeral_payloads)
                for oid, obs in sorted(self.source_linked_observations.items())
            },
            "structural_relationships": [r.to_dict() for r in self.structural_relationships],
            "temporal_changes": [c.to_dict() for c in self.temporal_changes],
            "uncertainty": {nid: u.to_dict() for nid, u in sorted(self.uncertainty.items())},
            "predictive_residuals": [r.to_dict() for r in self.predictive_residuals],
            "attention_targets": [t.to_dict() for t in self.attention_targets],
            "reusable_abstractions": {
                aid: a.to_dict() for aid, a in sorted(self.reusable_abstractions.items())
            },
        }
        return {
            **payload,
            "state_digest": canonical_digest(self.SCHEMA, payload),
        }

    @property
    def state_digest(self) -> str:
        return str(self.to_dict()["state_digest"])

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> SharedStructuralMemory:
        if document.get("schema") != cls.SCHEMA:
            raise SharedMemoryError(f"unsupported shared memory schema {document.get('schema')!r}")
        expected_digest = document.get("state_digest")
        body = {k: v for k, v in document.items() if k != "state_digest"}
        computed = canonical_digest(cls.SCHEMA, body)
        if expected_digest != computed:
            raise SharedMemoryError("SharedStructuralMemory state_digest verification failed")

        mem = cls()
        mem._revision = int(document["revision"])
        mem._step = int(document["step"])
        for nid, ndata in document["nodes"].items():
            node = StructuralNode.from_dict(ndata)
            mem._nodes[nid] = node
            mem._source_revisions[node.source_uri] = node.source_revision
        for oid, odata in document["source_linked_observations"].items():
            mem.source_linked_observations[oid] = SourceLinkedObservation.from_dict(odata)
        for rdata in document["structural_relationships"]:
            mem.add_relationship(StructuralRelationship.from_dict(rdata), record_change=False)
        for cdata in document["temporal_changes"]:
            mem.temporal_changes.append(TemporalChangeRecord.from_dict(cdata))
        for nid, udata in document["uncertainty"].items():
            mem.uncertainty[nid] = UncertaintyRecord.from_dict(udata)
        for pdata in document["predictive_residuals"]:
            mem.record_residual(PredictiveResidualRecord.from_dict(pdata))
        for aid, adata in document["reusable_abstractions"].items():
            mem.reusable_abstractions[aid] = ReusableAbstraction.from_dict(adata)
        mem.refresh_attention_targets()
        return mem

    def persist(self, persistent_memory: Any, key: str, *, expected_revision: int) -> Any:
        """Persist durable structural memory snapshot into PersistentStructuralMemory."""
        put = getattr(persistent_memory, "put", None)
        if not callable(put):
            raise SharedMemoryError("persistent_memory must expose put(key, value, expected_revision=...)")
        return put(key, self.to_dict(include_ephemeral_payloads=False), expected_revision=expected_revision)

    @classmethod
    def restore(cls, persistent_memory: Any, key: str, *, revision: int | None = None) -> SharedStructuralMemory:
        """Restore a verified SharedStructuralMemory snapshot from PersistentStructuralMemory."""
        get = getattr(persistent_memory, "get", None)
        if not callable(get):
            raise SharedMemoryError("persistent_memory must expose get(key, revision=...)")
        return cls.from_dict(get(key, revision=revision))

    def summary(self) -> dict[str, Any]:
        modalities = sorted({n.modality for n in self._nodes.values()})
        return {
            "revision": self._revision,
            "step": self._step,
            "modalities": modalities,
            "node_count": len(self._nodes),
            "observation_count": len(self.source_linked_observations),
            "relationship_count": len(self.structural_relationships),
            "temporal_change_count": len(self.temporal_changes),
            "uncertainty_count": len(self.uncertainty),
            "residual_count": len(self.predictive_residuals),
            "attention_target_count": len(self.attention_targets),
            "abstraction_count": len(self.reusable_abstractions),
            "ephemeral_bytes": self.ephemeral_memory_bytes(),
            "durable_bytes": self.durable_memory_bytes(),
        }
