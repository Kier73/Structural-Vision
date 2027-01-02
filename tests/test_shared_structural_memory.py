"""Comprehensive tests for the Shared Structural Memory Substrate (Milestone 3 & Advancement 4)."""

from __future__ import annotations

import copy
import json
import struct
from fractions import Fraction
from pathlib import Path

import pytest

from structural_vision import (
    CAPABILITY_ENVELOPE_SCHEMA,
    REQUIRED_ENVELOPE_FIELDS,
    CapabilityEnvelopeError,
    DocumentHierarchyAdapter,
    FormulaSyntaxError,
    ImageSpatialFieldAdapter,
    MultiModalLazyOracle,
    PersistentStructuralMemory,
    SharedMemoryError,
    SharedStructuralMemory,
    SourceRevisionDriftError,
    build_safetensors_bytes,
    compute_envelope_sha256,
    evaluate_formula_exact,
    export_capability_manifests,
    run_multimodal_active_observer,
    run_shared_memory_capability,
    validate_capability_envelope,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers to construct realistic multi-modal fixtures
# ---------------------------------------------------------------------------


def _sample_markdown() -> str:
    return (
        "# Architecture Overview\n\n"
        "Introductory paragraph explaining [Structural Vision](https://example.org/sv) "
        "and its multi-modal observer.\n\n"
        "## Telemetry Spec\n\n"
        "```python\n"
        "# Not a heading inside fenced code!\n"
        "x = 42\n"
        "```\n\n"
        "- Metric alpha linked to [Sheet1!D2](sheet://metrics#D2)\n"
        "- Metric beta tracks thermal quadrant variance.\n\n"
        "### Calibration Notes\n\n"
        "Detailed calibration paragraph repeated for realistic section span length. "
        "Verification checks exact byte offsets and line spans without full body scan.\n\n"
        "## Appendix\n\n"
        "Short appendix note.\n"
    )


def _sample_html() -> str:
    return (
        "<!DOCTYPE html>\n"
        "<html>\n"
        "<body>\n"
        "<section id=\"intro\">\n"
        "  <h1>System Report</h1>\n"
        "  <p>Overview text with <a href=\"https://example.org/doc\">reference link</a>.</p>\n"
        "</section>\n"
        "<section id=\"analysis\">\n"
        "  <h2>Deep Analysis</h2>\n"
        "  <p>Extensive analysis paragraph describing structural invariants across modalities. "
        "Repeated context ensures this section has a significantly larger byte span than intro.</p>\n"
        "  <ul><li>Item one</li><li>Item two</li></ul>\n"
        "</section>\n"
        "</body>\n"
        "</html>\n"
    )


def _sample_spreadsheet(*, corrupt_d2: bool = False) -> dict:
    return {
        "sheet": "Budget",
        "cells": {
            "A1": "Item",
            "B1": "Units",
            "C1": "UnitCost",
            "D1": "Total",
            "A2": "SensorA",
            "B2": 3,
            "C2": "1/3",
            "D2": {"formula": "=B2*C2", "claimed": 99 if corrupt_d2 else 1},
            "A3": "SensorB",
            "B3": 4,
            "C3": 5,
            "D3": {"formula": "=B3*C3", "claimed": 20},
            "A4": "SensorC",
            "B4": 2,
            "C4": 7,
            "D4": {"formula": "=B4*C4", "claimed": 14},
            "A5": "Summary",
            "B5": {"formula": "=SUM(B2:B4)", "claimed": 9},
            "C5": {"formula": "=AVG(C3:C4)", "claimed": 6},
            "D5": {"formula": "=IF(SUM(D2:D4)>30, SUM(D2:D4), 0)", "claimed": 35},
            # Additional unreferenced rows to verify selective acquisition ignores them
            "A6": "Archive1",
            "B6": 100,
            "C6": 200,
            "D6": 300,
            "A7": "Archive2",
            "B7": 400,
            "C7": 500,
            "D7": 600,
        },
    }


def _sample_image_grid(size: int = 16) -> list[list[float]]:
    """16x16 image: 3 uniform quadrants + 1 high-contrast checkerboard quadrant (top-right)."""
    grid = [[30.0 for _ in range(size)] for _ in range(size)]
    half = size // 2
    for y in range(half):
        for x in range(half, size):
            # High variance + strong edges concentrated ONLY in top-right quadrant
            grid[y][x] = 240.0 if ((x // 2 + y // 2) % 2 == 0) else 15.0
    return grid


def _sample_video_frames(n_frames: int = 5, size: int = 8) -> list[list[list[float]]]:
    """5-frame 8x8 sequence: 2 bottom tiles static persistent; bright object moves top-left -> top-right."""
    frames: list[list[list[float]]] = []
    half = size // 2
    for t in range(n_frames):
        frame = [[20.0 for _ in range(size)] for _ in range(size)]
        # Persistent bright block in bottom-right tile (1, 1) across all frames
        for y in range(half, size):
            for x in range(half, size):
                frame[y][x] = 110.0
        # Moving transient object: bright in top-left at t=0, shifts right across frames
        if t == 0:
            for y in range(half):
                for x in range(half):
                    frame[y][x] = 220.0
        elif t == 1:
            # Non-linear flash peak at intermediate frame t=1 (creates real interpolation residual!)
            for y in range(half):
                for x in range(half):
                    frame[y][x] = 250.0
            for y in range(half):
                for x in range(half, size):
                    frame[y][x] = 190.0
        elif t == 2:
            for y in range(half):
                for x in range(half, size):
                    frame[y][x] = 220.0
        elif t == 3:
            for y in range(half):
                for x in range(half, size):
                    frame[y][x] = 140.0
        else:
            for y in range(half):
                for x in range(half, size):
                    frame[y][x] = 60.0
        frames.append(frame)
    return frames


def _sample_safetensors() -> bytes:
    """Safetensors artifact with periodic, high-entropy, and zero tensors."""
    periodic_a = b"\x11\x22\x33\x44" * 256  # 1024 B, exact period 4
    periodic_b = b"\xaa\xbb\xcc\xdd" * 128  # 512 B, exact period 4
    # Deterministic pseudo-random high-entropy F32 tensor (2048 B)
    rng_bytes = bytes((i * 73 + (i >> 2) * 37 + 19) & 0xFF for i in range(2048))
    zeros_bias = b"\x00" * 512
    return build_safetensors_bytes(
        {
            "layer0.bias": ("F32", (128,), zeros_bias),
            "layer0.periodic_a": ("U8", (1024,), periodic_a),
            "layer0.periodic_b": ("U8", (512,), periodic_b),
            "layer0.weight": ("F32", (16, 32), rng_bytes),
        },
        metadata={"model": "sv-test-net", "format": "pt"},
    )


# ---------------------------------------------------------------------------
# 1. Modality 1: Document / Webpage Hierarchy (Markdown + HTML)
# ---------------------------------------------------------------------------


def test_document_markdown_hierarchy_spans_and_selective_acquisition() -> None:
    md = _sample_markdown()
    raw = md.encode("utf-8")
    oracle = MultiModalLazyOracle()
    oracle.register_source("doc://arch.md", "document", md, revision="rev:md1")

    mem = SharedStructuralMemory()
    coarse = mem.ingest_coarse(oracle, "doc://arch.md")
    assert coarse["modality"] == "document"
    # Coarse read only touched heading outline, far less than full document bytes
    assert oracle.acquisition_ratio("doc://arch.md") < 0.45

    sec_nodes = [n for n in mem.query_by_modality("document") if n.kind == "document_section"]
    titles = [n.metadata["title"] for n in sec_nodes]
    assert titles == ["Architecture Overview", "Telemetry Spec", "Calibration Notes", "Appendix"]
    # Fenced code `# Not a heading...` was NOT misparsed as a heading!
    assert all("Not a heading" not in t for t in titles)

    # Verify exact hierarchy: Telemetry Spec -> parent_of -> Calibration Notes, next_sibling -> Appendix
    by_title = {n.metadata["title"]: n for n in sec_nodes}
    tel = by_title["Telemetry Spec"]
    cal = by_title["Calibration Notes"]
    app = by_title["Appendix"]
    assert mem.query_relationships(src_node=tel.node_id, relation="parent_of", dst_node=cal.node_id)
    assert mem.query_relationships(src_node=cal.node_id, relation="child_of", dst_node=tel.node_id)
    assert mem.query_relationships(src_node=tel.node_id, relation="next_sibling", dst_node=app.node_id)
    assert mem.query_relationships(src_node=app.node_id, relation="prev_sibling", dst_node=tel.node_id)

    # Exact byte span matches original source bytes
    cal_slice = raw[cal.native_address["byte_start"] : cal.native_address["byte_end"]].decode("utf-8")
    assert cal_slice.startswith("### Calibration Notes")
    assert cal.native_address["line_start"] < cal.native_address["line_end"]

    # Active observation acquires ONLY 1 section (highest EIG / largest unexamined span)
    step = mem.active_observe_step(oracle, budget=1)
    assert len(step.acquired_node_ids) == 1
    acquired_id = step.acquired_node_ids[0]
    assert step.uncertainty_after[acquired_id] < step.uncertainty_before[acquired_id]
    assert len(step.residuals_recorded) == 1
    # Unacquired sections remain unexamined and were NOT read from oracle
    remaining_unexamined = [
        nid for nid, u in mem.uncertainty.items()
        if u.modality == "document" and u.status == "unexamined"
    ]
    assert len(remaining_unexamined) == len(sec_nodes) - 1


def test_document_html_dom_tree_and_links() -> None:
    html = _sample_html()
    raw = html.encode("utf-8")
    adapter = DocumentHierarchyAdapter()
    bundle = adapter.observe("doc://report.html", html, source_revision="rev:html1", revision=1)

    mem = SharedStructuralMemory()
    mem.ingest_full("document", "doc://report.html", html, source_revision="rev:html1")
    nodes = mem.query_by_modality("document")
    assert any(n.kind == "document_link" and n.metadata.get("href") == "https://example.org/doc" for n in nodes)
    assert mem.query_relationships(relation="links_to", modality="document")
    assert mem.query_relationships(relation="parent_of", modality="document")
    assert mem.query_relationships(relation="next_sibling", modality="document")
    # Verify byte spans are valid slices of original HTML
    for n in bundle.nodes:
        b0 = n.native_address.get("byte_start")
        b1 = n.native_address.get("byte_end")
        if b0 is not None and b1 is not None:
            assert 0 <= b0 <= b1 <= len(raw)


# ---------------------------------------------------------------------------
# 2. Modality 2: Spreadsheet / Tabular Grid (Formula DAG & Exact Recalc)
# ---------------------------------------------------------------------------


def test_spreadsheet_exact_fraction_formula_engine() -> None:
    vals = {
        "A1": Fraction(1, 3),
        "A2": Fraction(1, 3),
        "A3": Fraction(1, 3),
        "B1": Fraction(10),
        "B2": Fraction(2),
    }
    assert evaluate_formula_exact("=SUM(A1:A3)", vals) == Fraction(1, 1)
    assert evaluate_formula_exact("=AVG(A1:A3) * 9 - B2^2", vals) == Fraction(-1, 1)
    assert evaluate_formula_exact("=IF(SUM(A1:A3)=1, B1/B2 + ABS(-3), 0)", vals) == Fraction(8, 1)
    with pytest.raises(FormulaSyntaxError):
        evaluate_formula_exact("=B1/0", vals)
    with pytest.raises(FormulaSyntaxError):
        evaluate_formula_exact("=__import__('os')", vals)


def test_spreadsheet_dag_residual_conflict_and_cycle_detection() -> None:
    # Case A: Corrupted claimed value in D2 (claimed 99 vs exact 3 * 1/3 = 1)
    oracle = MultiModalLazyOracle()
    oracle.register_source("sheet://budget", "spreadsheet", _sample_spreadsheet(corrupt_d2=True))
    mem = SharedStructuralMemory()
    mem.ingest_coarse(oracle, "sheet://budget")

    # Formula DAG edges exist from coarse skeleton alone
    d5_id = "sheet:sheet://budget:Budget:D5"
    d2_id = "sheet:sheet://budget:Budget:D2"
    b2_id = "sheet:sheet://budget:Budget:B2"
    assert mem.query_relationships(src_node=d5_id, relation="depends_on", dst_node=d2_id)
    assert mem.query_relationships(src_node=d2_id, relation="depends_on", dst_node=b2_id)

    # Acquire formula dependencies via active observation loop (5 steps covers B5, D5, D3, D4, D2)
    mem.run_active_observation_loop(oracle, max_steps=5, budget_per_step=1, modalities=["spreadsheet"])
    # D2 discrepancy MUST produce a residual with exceeded_threshold=True and conflict status
    d2_residuals = [r for r in mem.predictive_residuals if r.node_id == d2_id]
    assert d2_residuals
    assert d2_residuals[-1].observed == pytest.approx(1.0)
    assert d2_residuals[-1].predicted == pytest.approx(99.0)
    assert d2_residuals[-1].exceeded_threshold is True
    assert mem.uncertainty[d2_id].status == "conflict"
    # Unreferenced archive rows (row 6-7) were NEVER acquired from the lazy oracle
    assert not any(
        "A6" in str(e.native_address) or "A7" in str(e.native_address)
        for e in oracle.acquisition_log
        if e.access_kind == "region"
    )

    # Case B: Circular formula reference detected cleanly as conflict
    cyclic_sheet = {
        "sheet": "Cycle",
        "cells": {
            "A1": {"formula": "=B1+1", "claimed": 1},
            "B1": {"formula": "=A1+1", "claimed": 2},
        },
    }
    mem_cycle = SharedStructuralMemory()
    mem_cycle.ingest_full("spreadsheet", "sheet://cycle", cyclic_sheet)
    assert mem_cycle.uncertainty["sheet:sheet://cycle:Cycle:A1"].status == "conflict"
    assert mem_cycle.uncertainty["sheet:sheet://cycle:Cycle:B1"].status == "conflict"
    inv = mem_cycle.verify_invariants()
    assert inv["all_passed"] is False


# ---------------------------------------------------------------------------
# 3. Modality 3: Image / 2D Spatial Field (Quadtree + Adjacency + PGM)
# ---------------------------------------------------------------------------


def test_image_quadtree_adjacency_and_selective_high_variance_refinement() -> None:
    grid = _sample_image_grid(16)
    oracle = MultiModalLazyOracle()
    oracle.register_source("img://scene", "image", grid, revision="rev:img1")

    mem = SharedStructuralMemory()
    mem.ingest_coarse(oracle, "img://scene", coarse_grid=2)
    assert oracle.acquisition_ratio("img://scene") < 0.05

    # Verify 4-connected spatial adjacency on the 2x2 coarse tiles
    tl = "img:img://scene:L1:0:0"
    tr = "img:img://scene:L1:1:0"
    bl = "img:img://scene:L1:0:1"
    br = "img:img://scene:L1:1:1"
    assert mem.query_relationships(src_node=tl, relation="east", dst_node=tr)
    assert mem.query_relationships(src_node=tr, relation="west", dst_node=tl)
    assert mem.query_relationships(src_node=tl, relation="south", dst_node=bl)
    assert mem.query_relationships(src_node=bl, relation="north", dst_node=tl)
    assert mem.query_relationships(src_node=tr, relation="south", dst_node=br)

    # ONLY the high-contrast top-right tile (1, 0) needs refinement; the 3 uniform tiles are observed!
    assert mem.uncertainty[tr].status == "coarse"
    assert mem.uncertainty[tl].status == "observed"
    assert mem.uncertainty[bl].status == "observed"
    assert mem.uncertainty[br].status == "observed"

    # Active observation step selects ONLY top-right tile and splits it into 4 L2 children
    step = mem.active_observe_step(oracle, budget=1)
    assert step.acquired_node_ids == (tr,)
    assert step.uncertainty_after[tr] < step.uncertainty_before[tr]
    assert mem.uncertainty[tr].status == "refined"

    l2_children = mem.neighbors(tr, direction="out", relation="refines")
    assert len(l2_children) == 4
    # Acquired ONLY 1 quadrant (64 pixels * 4 B = 256 B) + 16 B coarse out of 1024 B total (~26.5%)
    assert oracle.acquisition_ratio("img://scene") < 0.35
    # Verify uniform quadrants were NEVER requested from the lazy oracle
    region_reads = [e for e in oracle.acquisition_log if e.access_kind == "region"]
    assert len(region_reads) == 1
    assert region_reads[0].native_address["x0"] == 8 and region_reads[0].native_address["y0"] == 0


def test_image_zero_dependency_pgm_p2_and_p5_parsing() -> None:
    p2 = b"P2\n# comment\n4 4\n255\n0 0 255 255\n0 0 255 255\n10 10 10 10\n10 10 10 10\n"
    g2 = ImageSpatialFieldAdapter.decode_to_grid(p2)
    assert len(g2) == 4 and len(g2[0]) == 4
    assert g2[0][2] == pytest.approx(255.0)

    p5 = b"P5\n4 4\n255\n" + bytes([0, 0, 200, 200, 0, 0, 200, 200, 5, 5, 5, 5, 5, 5, 5, 5])
    g5 = ImageSpatialFieldAdapter.decode_to_grid(p5)
    assert g5[1][3] == pytest.approx(200.0)


# ---------------------------------------------------------------------------
# 4. Modality 4: Video / Temporal Sequence (next_frame + motion + persistent/transient)
# ---------------------------------------------------------------------------


def test_video_temporal_correspondence_persistence_and_keyframe_active_refinement() -> None:
    frames = _sample_video_frames(n_frames=5, size=8)
    oracle = MultiModalLazyOracle()
    oracle.register_source("vid://cam0", "video", frames, revision="rev:vid1")

    mem = SharedStructuralMemory()
    mem.ingest_coarse(oracle, "vid://cam0", keyframe_stride=2)

    # Coarse pass read ONLY keyframes 0, 2, 4 (3/5 = 60% of frames; frames 1 and 3 untouched)
    assert oracle.acquisition_ratio("vid://cam0") == pytest.approx(0.60)
    # Temporal correspondence edges & motion tracking across keyframes
    assert mem.query_relationships(relation="next_frame", modality="video")
    assert mem.query_relationships(relation="tracks_region", modality="video")

    # Persistent vs transient classification distilled in reusable abstraction
    dyn_abs = mem.reusable_abstractions["abs:video:vid://cam0:dynamics"]
    assert "0_1" in dyn_abs.schema_summary["persistent_regions"]
    assert "1_1" in dyn_abs.schema_summary["persistent_regions"]
    assert "0_0" in dyn_abs.schema_summary["transient_regions"]
    assert "1_0" in dyn_abs.schema_summary["transient_regions"]

    # Static bottom tiles at intermediate frame 1 are NOT unexamined; moving top tiles ARE!
    assert mem.uncertainty["vid:vid://cam0:f1:t0_1"].status == "observed"
    assert mem.uncertainty["vid:vid://cam0:f1:t0_0"].status == "unexamined"

    # Active observation acquires ONLY 1 intermediate moving tile (4x4 pixels out of full frame!)
    step = mem.active_observe_step(oracle, budget=1)
    assert len(step.acquired_node_ids) == 1
    target_id = step.acquired_node_ids[0]
    assert ":f1:" in target_id or ":f3:" in target_id
    assert step.uncertainty_after[target_id] < step.uncertainty_before[target_id]
    assert len(step.residuals_recorded) == 1
    # Residual reflects real non-linear spike at frame 1 vs linear interpolation
    assert step.residuals_recorded[0].residual_magnitude > 0.0


# ---------------------------------------------------------------------------
# 5. Modality 5: Model Tensor / Raw Byte Stream (Safetensors + Periodicity + Alignment)
# ---------------------------------------------------------------------------


def test_byte_stream_safetensors_header_only_periodicity_and_alignment() -> None:
    st_bytes = _sample_safetensors()
    oracle = MultiModalLazyOracle()
    oracle.register_source("bytes://model.safetensors", "byte_stream", st_bytes, revision="rev:st1")

    mem = SharedStructuralMemory()
    mem.ingest_coarse(oracle, "bytes://model.safetensors")

    # Coarse pass read ONLY the header (< 10% of total Safetensors bytes!)
    assert oracle.acquisition_ratio("bytes://model.safetensors") < 0.10
    assert mem.query_relationships(relation="header_describes", modality="byte_stream")
    assert mem.query_relationships(relation="precedes", modality="byte_stream")
    assert mem.query_relationships(relation="follows", modality="byte_stream")
    assert mem.query_relationships(relation="aligned_to", modality="byte_stream")

    # Acquire the 2 periodic tensors & weight tensor via active observation (budget 3 out of 4 tensors)
    mem.run_active_observation_loop(oracle, max_steps=3, budget_per_step=1, modalities=["byte_stream"])
    pa = mem.nodes["bytes:bytes://model.safetensors:layer0.periodic_a"]
    assert pa.summary_features["dominant_period"] == pytest.approx(4.0)
    assert pa.summary_features["periodicity_ratio"] >= 0.99
    assert pa.metadata["periodic"] is True

    # Because bias (all zeros, smallest) wasn't needed yet if budget=3, we still stayed strictly partial!
    assert oracle.acquisition_ratio("bytes://model.safetensors") < 0.95

    # Full observation of both periodic sections discovers cross-section `repeats_pattern` link!
    mem_full = SharedStructuralMemory()
    mem_full.ingest_full("byte_stream", "bytes://full.safetensors", st_bytes)
    rep_edges = mem_full.query_relationships(relation="repeats_pattern", modality="byte_stream")
    assert rep_edges and rep_edges[0].metadata["period"] == 4

    # Misaligned dtype tensor raises explicit conflict status
    raw_hdr = json.dumps(
        {"bad_f32": {"dtype": "F32", "shape": [2], "data_offsets": [1, 9]}},
        separators=(",", ":"),
    ).encode("utf-8")
    bad_st = struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"\x00" * 16
    mem_bad = SharedStructuralMemory()
    oracle_bad = MultiModalLazyOracle()
    oracle_bad.register_source("bytes://bad.st", "byte_stream", bad_st)
    mem_bad.ingest_coarse(oracle_bad, "bytes://bad.st")
    assert mem_bad.uncertainty["bytes:bytes://bad.st:bad_f32"].status == "conflict"
    assert mem_bad.verify_invariants()["all_passed"] is False


# ---------------------------------------------------------------------------
# 6. End-to-End Closed Loop Across ALL 5 Modalities + Ephemeral Disposal
# ---------------------------------------------------------------------------


def test_end_to_end_five_modality_active_loop_cross_modal_and_ephemeral_disposal() -> None:
    oracle = MultiModalLazyOracle()
    oracle.register_source("doc://spec.md", "document", _sample_markdown(), revision="etag:doc1")
    oracle.register_source("sheet://metrics", "spreadsheet", _sample_spreadsheet(corrupt_d2=False), revision="etag:sh1")
    oracle.register_source("img://sensor", "image", _sample_image_grid(16), revision="etag:im1")
    oracle.register_source("vid://feed", "video", _sample_video_frames(5, 8), revision="etag:vd1")
    oracle.register_source("bytes://weights.st", "byte_stream", _sample_safetensors(), revision="etag:st1")

    mem = SharedStructuralMemory()
    for uri in ("doc://spec.md", "sheet://metrics", "img://sensor", "vid://feed", "bytes://weights.st"):
        mem.ingest_coarse(oracle, uri)

    # All 5 modalities live in ONE SharedStructuralMemory with native coordinates intact
    assert set(mem.summary()["modalities"]) == {
        "document", "spreadsheet", "image", "video", "byte_stream"
    }
    assert oracle.acquisition_ratio() < 0.30

    # Verify all 7 core memory structures exist and are populated
    assert len(mem.source_linked_observations) >= 5
    assert len(mem.structural_relationships) >= 20
    assert len(mem.temporal_changes) >= 20
    assert len(mem.uncertainty) >= 20
    assert len(mem.attention_targets) >= 5
    assert len(mem.reusable_abstractions) >= 5

    # Wire cross-modal relational chain across ALL 5 modalities:
    # Document section -> Spreadsheet cell -> Image quadrant -> Video tile -> Model tensor
    doc_sec = "doc:doc://spec.md:sec_1"
    sheet_cell = "sheet:sheet://metrics:Budget:D2"
    img_tile = "img:img://sensor:L1:1:0"
    vid_tile = "vid:vid://feed:f1:t0_0"
    tensor_sec = "bytes:bytes://weights.st:layer0.periodic_a"

    mem.link_cross_modal(doc_sec, "describes_metric", sheet_cell)
    mem.link_cross_modal(sheet_cell, "summarizes_region", img_tile)
    mem.link_cross_modal(img_tile, "corresponds_to_frame_tile", vid_tile)
    mem.link_cross_modal(vid_tile, "processed_by_tensor", tensor_sec)

    # Verify 4-hop cross-modal shortest path spanning all 5 modalities!
    path = mem.shortest_path(doc_sec, tensor_sec)
    assert path is not None and len(path) == 4
    subgraph = mem.cross_modal_subgraph(img_tile, max_hops=2)
    assert set(subgraph["modalities"]) == {"document", "spreadsheet", "image", "video", "byte_stream"}

    # Execute targeted active-observation steps (1 targeted region per modality = 5 targeted reads!)
    mean_unc_before = sum(u.epistemic_uncertainty for u in mem.uncertainty.values()) / len(mem.uncertainty)
    for mod in ("document", "spreadsheet", "image", "video", "byte_stream"):
        step = mem.active_observe_step(oracle, budget=1, modalities=[mod])
        assert len(step.acquired_node_ids) == 1
        aid = step.acquired_node_ids[0]
        assert step.uncertainty_after[aid] < step.uncertainty_before[aid]

    # Predictive residuals were recorded across active acquisitions and mean uncertainty dropped
    assert len(mem.predictive_residuals) >= 5
    mean_unc_after = sum(u.epistemic_uncertainty for u in mem.uncertainty.values()) / len(mem.uncertainty)
    assert mean_unc_after < mean_unc_before
    # Still strictly partial overall acquisition (never downloaded full sources!)
    assert oracle.acquisition_ratio() < 0.65

    # Capture predictions BEFORE ephemeral payload disposal
    acquired_img_child = mem.neighbors(img_tile, direction="out", relation="refines")[0].node_id
    pred_img_before = mem.predict_from_abstractions(acquired_img_child, "tile_mean_intensity")
    pred_sheet_before = mem.predict_from_abstractions(
        "sheet:sheet://metrics:Budget:D2",
        "numeric_value",
        override_inputs={"B2": 9, "C2": Fraction(1, 3)},
    )
    assert pred_sheet_before["exact_rational"] == "3"

    # Discard short-lived raw observation payloads!
    ephemeral_before = mem.ephemeral_memory_bytes()
    assert ephemeral_before > 1000
    disposal = mem.discard_ephemeral_observations()
    assert disposal.disposed_count >= 10
    assert disposal.ephemeral_bytes_after == 0
    assert disposal.bytes_freed == ephemeral_before
    assert disposal.total_bytes_after < disposal.total_bytes_before
    assert disposal.retention_ratio < 1.0
    assert all(obs.payload is None and obs.payload_disposed for obs in mem.source_linked_observations.values())

    # AFTER disposal: structural graph, cross-modal paths, invariants, & predictions stay 100% intact!
    path_after = mem.shortest_path(doc_sec, tensor_sec)
    assert path_after is not None and len(path_after) == 4
    assert mem.verify_invariants()["all_passed"] is True
    assert mem.predict_from_abstractions(acquired_img_child, "tile_mean_intensity")["predicted"] == pytest.approx(
        pred_img_before["predicted"]
    )
    assert mem.predict_from_abstractions(
        "sheet:sheet://metrics:Budget:D2",
        "numeric_value",
        override_inputs={"B2": 9, "C2": Fraction(1, 3)},
    )["exact_rational"] == "3"

    # Coordinate-preserving query still works across native geometry after disposal
    high_res_tiles = mem.query_by_coordinate("image", lambda addr: addr.get("level") == 2)
    assert len(high_res_tiles) == 4
    aligned_tensors = mem.query_by_coordinate(
        "byte_stream", lambda addr: addr.get("dtype") == "F32" and addr.get("alignment", 0) >= 8
    )
    assert len(aligned_tensors) == 2


# ---------------------------------------------------------------------------
# 7. Fail-Closed Revision Drift, Tamper Detection & Persistence Round-Trip
# ---------------------------------------------------------------------------


def test_fail_closed_revision_drift_and_persistence_roundtrip(tmp_path: Path) -> None:
    oracle = MultiModalLazyOracle()
    oracle.register_source("doc://live.md", "document", _sample_markdown(), revision="etag:v1")

    mem = SharedStructuralMemory()
    mem.ingest_coarse(oracle, "doc://live.md")

    # Mutate source revision behind the observer's back -> active observation MUST fail closed!
    oracle.update_source_revision(
        "doc://live.md",
        _sample_markdown() + "\n## Mutated Section\nChanged content.\n",
        revision="etag:v2",
    )
    with pytest.raises(SourceRevisionDriftError):
        mem.active_observe_step(oracle, budget=1)
    assert any(c.change_kind == "drift_detected" for c in mem.temporal_changes)

    # Re-ingesting coarse at v2 explicitly logs temporal drift
    mem.ingest_coarse(oracle, "doc://live.md")
    drift_events = [c for c in mem.temporal_changes if c.change_kind == "drift_detected"]
    assert len(drift_events) >= 2

    # Canonical serialization round-trip + tamper detection
    snapshot = mem.to_dict()
    restored = SharedStructuralMemory.from_dict(snapshot)
    assert restored.state_digest == mem.state_digest
    assert len(restored.structural_relationships) == len(mem.structural_relationships)
    assert len(restored.reusable_abstractions) == len(mem.reusable_abstractions)

    tampered = copy.deepcopy(snapshot)
    tampered["revision"] = 99999
    with pytest.raises(SharedMemoryError, match="state_digest"):
        SharedStructuralMemory.from_dict(tampered)

    # Integration with Structural Vision's existing PersistentStructuralMemory
    pmem = PersistentStructuralMemory(tmp_path / "sv-mem")
    mem.persist(pmem, "shared/multimodal/v2", expected_revision=0)
    reloaded = SharedStructuralMemory.restore(pmem, "shared/multimodal/v2")
    assert reloaded.state_digest == mem.state_digest


# ---------------------------------------------------------------------------
# 8. Unified Capability Protocol Export (`vl.capability-envelope.v1`)
# ---------------------------------------------------------------------------


def test_exported_capability_manifests_schema_digests_and_tamper_rejection() -> None:
    cap_dir = REPO_ROOT / "capabilities"
    files = sorted(cap_dir.glob("*.capability.json"))
    assert len(files) >= 2

    for manifest_path in files:
        env = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert set(env.keys()) == REQUIRED_ENVELOPE_FIELDS
        assert env["schema"] == CAPABILITY_ENVELOPE_SCHEMA
        assert validate_capability_envelope(env, repo_root=REPO_ROOT) is True
        assert env["provenance"]["envelope_sha256"] == compute_envelope_sha256(env)

        # Fail-closed tamper checks
        missing_field = copy.deepcopy(env)
        del missing_field["invariants"]
        with pytest.raises(CapabilityEnvelopeError):
            validate_capability_envelope(missing_field, repo_root=REPO_ROOT)

        bad_digest = copy.deepcopy(env)
        bad_digest["version"] = "9.9.9"
        with pytest.raises(CapabilityEnvelopeError, match="envelope_sha256 mismatch"):
            validate_capability_envelope(bad_digest, repo_root=REPO_ROOT)

        bad_art = copy.deepcopy(env)
        bad_art["executable_artifacts"][0]["sha256"] = "0" * 64
        bad_art["provenance"]["envelope_sha256"] = compute_envelope_sha256(bad_art)
        with pytest.raises(CapabilityEnvelopeError, match="artifact sha256 mismatch"):
            validate_capability_envelope(bad_art, repo_root=REPO_ROOT)

        escape_art = copy.deepcopy(env)
        escape_art["executable_artifacts"][0]["path"] = "../outside.py"
        escape_art["provenance"]["envelope_sha256"] = compute_envelope_sha256(escape_art)
        with pytest.raises(CapabilityEnvelopeError, match="safe repo-relative"):
            validate_capability_envelope(escape_art, repo_root=REPO_ROOT)


def test_exported_capability_entrypoints_execute_end_to_end() -> None:
    res1 = run_shared_memory_capability(
        {
            "sources": [
                {"source_uri": "doc://a.md", "modality": "document", "data": _sample_markdown()},
                {"source_uri": "sheet://b", "modality": "spreadsheet", "data": _sample_spreadsheet()},
                {"source_uri": "img://c", "modality": "image", "data": _sample_image_grid(8)},
                {"source_uri": "vid://d", "modality": "video", "data": _sample_video_frames(5, 8)},
                {"source_uri": "bytes://e.st", "modality": "byte_stream", "data": _sample_safetensors().hex()},
            ],
            "active_budget": 2,
            "max_steps": 2,
            "discard_ephemeral": True,
        }
    )
    assert res1["invariants"]["all_passed"] is True
    assert res1["disposal_report"]["ephemeral_bytes_after"] == 0
    assert res1["disposal_report"]["bytes_freed"] > 0
    assert len(res1["state_digest"]) == 64

    res2 = run_multimodal_active_observer(
        {
            "source_uri": "img://patch",
            "modality": "image",
            "data": _sample_image_grid(16),
            "budget": 1,
            "discard_ephemeral": True,
        }
    )
    assert res2["oracle_telemetry"]["overall_acquisition_ratio"] < 0.35
    assert res2["disposal"]["ephemeral_bytes_after"] == 0
    assert len(res2["abstractions"]) >= 2


def test_reexport_manifests_is_idempotent() -> None:
    # Verify export_capability_manifests produces byte-identical canonical digests
    cap_dir = REPO_ROOT / "capabilities"
    before = {p.name: p.read_bytes() for p in sorted(cap_dir.glob("*.capability.json"))}
    export_capability_manifests(REPO_ROOT)
    after = {p.name: p.read_bytes() for p in sorted(cap_dir.glob("*.capability.json"))}
    assert before == after


def test_csv_spreadsheet_and_sectioned_binary_and_png_inputs() -> None:
    # 1. CSV spreadsheet input with formulas
    csv_text = "Item,Qty,Price,Subtotal\nWidget,5,12,=B2*C2\nGadget,3,7,=B3*C3\n"
    mem = SharedStructuralMemory()
    mem.ingest_full("spreadsheet", "sheet://orders.csv", csv_text)
    d2 = mem.nodes["sheet:sheet://orders.csv:Sheet1:D2"]
    d3 = mem.nodes["sheet:sheet://orders.csv:Sheet1:D3"]
    assert d2.metadata["exact_rational"] == "60"
    assert d3.metadata["exact_rational"] == "21"
    assert mem.query_relationships(src_node=d2.node_id, relation="depends_on")

    # 2. General sectioned binary stream (non-Safetensors)
    blob = (b"ABCD" * 64) + bytes(range(256))
    oracle = MultiModalLazyOracle()
    oracle.register_source(
        "bytes://firmware.bin",
        "byte_stream",
        blob,
        metadata={
            "sections": [
                {"name": "table_a", "byte_start": 0, "byte_end": 256, "kind": "binary_section"},
                {"name": "payload_b", "byte_start": 256, "byte_end": 512, "kind": "binary_section"},
            ]
        },
    )
    mem_bin = SharedStructuralMemory()
    mem_bin.ingest_coarse(oracle, "bytes://firmware.bin")
    mem_bin.run_active_observation_loop(oracle, max_steps=2, budget_per_step=1)
    sec_a = mem_bin.nodes["bytes:bytes://firmware.bin:table_a"]
    sec_b = mem_bin.nodes["bytes:bytes://firmware.bin:payload_b"]
    assert sec_a.summary_features["dominant_period"] == pytest.approx(4.0)
    assert sec_a.summary_features["entropy"] == pytest.approx(2.0)
    assert sec_b.summary_features["entropy"] == pytest.approx(8.0)

    # 3. Real PNG bytes via Pillow when available
    pil_image = pytest.importorskip("PIL.Image")
    import io

    img = pil_image.new("L", (16, 16), color=20)
    for y in range(8):
        for x in range(8, 16):
            img.putpixel((x, y), 240 if (x + y) % 2 == 0 else 10)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    oracle_png = MultiModalLazyOracle()
    oracle_png.register_source("img://real.png", "image", buf.getvalue())
    mem_png = SharedStructuralMemory()
    mem_png.ingest_coarse(oracle_png, "img://real.png", coarse_grid=2)
    step = mem_png.active_observe_step(oracle_png, budget=1)
    assert step.acquired_node_ids == ("img:img://real.png:L1:1:0",)


def test_attention_planner_controls_residuals_selective_disposal_and_guards() -> None:
    oracle = MultiModalLazyOracle()
    oracle.register_source("doc://p.md", "document", _sample_markdown())
    oracle.register_source("img://p", "image", _sample_image_grid(16))

    mem = SharedStructuralMemory()
    mem.ingest_coarse(oracle, "doc://p.md")
    mem.ingest_coarse(oracle, "img://p")

    # Cost budget caps selection strictly
    tight = mem.select_next_observations(budget=10, cost_budget=2.0)
    assert sum(t.acquisition_cost for t in tight) <= 2.0

    # Explicit prediction confirmation drops uncertainty; large discrepancy flags conflict
    target_doc = "doc:doc://p.md:sec_0"
    res_bad = mem.record_prediction_and_residual(
        target_doc, "word_count", predicted=10.0, observed=50.0, threshold=0.2
    )
    assert res_bad.exceeded_threshold is True
    assert mem.uncertainty[target_doc].status == "conflict"
    # include_conflicts=False hides conflicted targets while leaving unexamined ones
    no_conf = mem.select_next_observations(budget=10, include_conflicts=False)
    assert all(t.status != "conflict" for t in no_conf)

    res_ok = mem.record_prediction_and_residual(
        target_doc, "word_count", predicted=50.0, observed=51.0, threshold=0.2
    )
    assert res_ok.exceeded_threshold is False
    assert mem.uncertainty[target_doc].status == "refined"
    assert mem.uncertainty[target_doc].epistemic_uncertainty <= 0.15

    # Selective modality-only disposal frees only document payloads, preserving image payload
    rep_doc = mem.discard_ephemeral_observations(modalities=["document"])
    assert rep_doc.disposed_count >= 1
    assert rep_doc.ephemeral_bytes_after > 0
    rep_rest = mem.discard_ephemeral_observations()
    assert rep_rest.ephemeral_bytes_after == 0

    # Fail-closed validation guards
    with pytest.raises(SharedMemoryError):
        mem.select_next_observations(-1)
    with pytest.raises(SharedMemoryError):
        mem.select_next_observations(1, modalities=["unknown_modality"])
    with pytest.raises(SharedMemoryError):
        oracle.read_region("doc://p.md", {"byte_start": 0, "byte_end": 9999999})


def test_filevisor_range_bus_bridge_ingests_verified_document_and_disposes_ephemeral() -> None:
    """Verify live loopback `filevisor.range-bus-session` -> `structural-vision.shared-structural-memory` bridge."""
    import sys

    fv_src = Path(__file__).resolve().parents[2] / "FileVisor-main" / "src"
    if not (fv_src / "filevisor" / "range_bus.py").is_file():
        pytest.skip("Sibling FileVisor-main checkout not present")
    if str(fv_src) not in sys.path:
        sys.path.insert(0, str(fv_src))

    from filevisor.range_bus import LoopbackRangeBusServer

    doc_bytes = _sample_markdown().encode("utf-8")
    with LoopbackRangeBusServer() as bus:
        meta = bus.register_resource("sv-live-doc", doc_bytes, content_type="text/markdown")
        res = run_shared_memory_capability(
            {
                "active_budget": 1,
                "discard_ephemeral": True,
                "max_steps": 1,
                "sources": [
                    {
                        "modality": "document",
                        "range_bus_url": bus.base_url,
                        "resource_id": "sv-live-doc",
                        "source_uri": f"filevisor://{meta.resource_id}",
                    }
                ],
            }
        )
    assert res["coarse_reports"][0]["registered_revision"] == meta.revision_id
    assert len(res["coarse_reports"][0]["range_bus_receipt_digest"]) == 64
    assert res["memory_summary"]["ephemeral_bytes"] == 0
    assert len(res["state_digest"]) == 64

