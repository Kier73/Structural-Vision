"""Tests for the Virtual Layer Observer (vl-observer v0.5+) ObservationReceipt adapter."""

import json

import pytest

from structural_vision.contracts import EpistemicStatus
from structural_vision.integrations import (
    VL_OBSERVER_ADAPTER_ID,
    VL_OBSERVER_EVIDENCE_SCOPE,
    VLObserverAdapterRefused,
    adapt_vl_observer_receipt,
    persist_vl_observer_receipt,
)
from structural_vision.memory import PersistentStructuralMemory


def _encode(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True).encode("utf-8")


def test_adapt_ci_ledger_extracts_witnesses_resources_and_persists(tmp_path):
    sha_a = "a" * 64
    sha_b = "b" * 64
    ledger = {
        "all_ci_passed": True,
        "contains_float": False,
        "c11_binary_count": 2,
        "c11_total_fp_compute_count": 0,
        "c11_total_insns_audited": 282,
        "c11_binaries": [
            {"binary": "build/libvlo_a.so", "fp_compute_count": 0, "sha256": sha_a},
            {"binary": "build/libvlo_b.so", "fp_compute_count": 0, "sha256": sha_b},
        ],
        "ledger_sha256": sha_a,
    }
    raw = _encode(ledger)

    adapted = adapt_vl_observer_receipt(
        raw,
        source_id="vl-observer/vlo_v0_5_ci_ledger.json",
        revision="v0.5.0",
    )

    assert adapted.artifact_kind == "ci-ledger"
    assert adapted.receipt.verify() is True
    assert adapted.receipt.status is EpistemicStatus.BOUNDED
    assert adapted.receipt.evidence_scope == VL_OBSERVER_EVIDENCE_SCOPE
    assert adapted.receipt.witnesses == (sha_a, sha_b)
    assert adapted.receipt.resources.bytes_read == len(raw)
    assert adapted.receipt.resources.verification_ops == 282
    assert adapted.receipt.metadata["adapter_id"] == VL_OBSERVER_ADAPTER_ID

    memory = PersistentStructuralMemory(tmp_path / "memory")
    rev = persist_vl_observer_receipt(
        memory,
        adapted,
        key="vlo/ci-ledger",
        expected_revision=0,
    )
    assert rev.revision == 1

    reloaded = PersistentStructuralMemory(tmp_path / "memory")
    stored = reloaded.get_receipt("vlo/ci-ledger")
    assert stored["receipt_digest"] == adapted.receipt.receipt_digest
    assert stored["output_digest"] == adapted.receipt.output_digest


def test_adapt_daemon_bridge_tracks_latency_and_probed_bytes():
    lib_sha = "c" * 64
    payload = {
        "all_checks_passed": True,
        "contains_float": False,
        "daemon_transport": "AF_UNIX_STREAM",
        "c11_ipc_audit": {
            "fp_compute_count": 0,
            "shared_lib_sha256": lib_sha,
            "vlo_objdump_total_insns": 226,
            "gtn_objdump_total_insns": 227,
        },
        "rpc_sequence": {
            "rpc1_observe_and_compile": {
                "elapsed_us": 7440619,
                "probed_bytes": 40382,
            },
            "rpc3_etag_412_drift_recovery": {
                "elapsed_us": 1178023,
                "pareto_reprobe_bytes": 520,
                "h1_pre_frustrated": 1,
                "h1_post_frustrated": 0,
            },
        },
    }

    adapted = adapt_vl_observer_receipt(
        _encode(payload),
        source_id="vl-observer/frontier_daemon_bridge_receipt.json",
    )

    assert adapted.artifact_kind == "daemon-bridge"
    assert adapted.receipt.verify() is True
    assert adapted.receipt.status is EpistemicStatus.BOUNDED
    assert adapted.receipt.witnesses == (lib_sha,)
    assert adapted.receipt.resources.latency_ns == (7440619 + 1178023) * 1_000
    assert adapted.receipt.resources.communication_bytes == 40382 + 520
    assert adapted.receipt.resources.verification_ops == 226 + 227


def test_adapt_unresolved_h1_is_indeterminate_and_failed_check_is_failed():
    unresolved = {
        "all_passed": True,
        "contains_float": False,
        "c11_sheaf_h1_kernel": {"fp_compute_count": 0, "triangles_audited": 4},
        "experiment_1_internet_navigation": {
            "models": [{"h1_pre_frustrated": 1, "h1_post_frustrated": 1}]
        },
    }
    adapted_ind = adapt_vl_observer_receipt(
        _encode(unresolved),
        source_id="vl-observer/phase4-unresolved.json",
    )
    assert adapted_ind.artifact_kind == "phase4-explorer"
    assert adapted_ind.receipt.status is EpistemicStatus.INDETERMINATE
    assert adapted_ind.summary["h1_post_frustrated_max"] == 1

    failed = {
        "all_passed": False,
        "contains_float": False,
        "c11_sheaf_h1_kernel": {"fp_compute_count": 0},
    }
    adapted_fail = adapt_vl_observer_receipt(
        _encode(failed),
        source_id="vl-observer/phase4-failed.json",
    )
    assert adapted_fail.receipt.status is EpistemicStatus.FAILED


def test_adapt_rejects_floats_nonzero_fp_and_duplicate_keys():
    with pytest.raises(VLObserverAdapterRefused, match="floating-point"):
        adapt_vl_observer_receipt(
            b'{"all_passed": true, "contains_float": false, "drift": 0.001}',
            source_id="vl-observer/bad-float.json",
        )

    with pytest.raises(VLObserverAdapterRefused, match="contains_float=false"):
        adapt_vl_observer_receipt(
            b'{"all_passed": true, "contains_float": true}',
            source_id="vl-observer/contains-float-true.json",
        )

    with pytest.raises(VLObserverAdapterRefused, match="fp_compute_count"):
        adapt_vl_observer_receipt(
            b'{"all_passed": true, "contains_float": false, "fp_compute_count": 2}',
            source_id="vl-observer/nonzero-fp.json",
        )

    with pytest.raises(VLObserverAdapterRefused, match="duplicate JSON key"):
        adapt_vl_observer_receipt(
            b'{"all_passed": true, "all_passed": true}',
            source_id="vl-observer/dup-key.json",
        )
