# Structural Vision (`v0.0.19`) — Subsystem Inventory and Implementation Status

This document preserves the detailed subsystem inventory and incremental capability descriptions moved out of `README.md`.

## Core Observation Layers

| Layer | Method | Output |
|---|---|---|
| Shared observation model | Typed source-neutral contract | Units, numeric features, positions, provenance, relationships |
| Raw byte / Text / HTML / CSV / JSON adapters | Deterministic structural extractors | Modality-specific units with provenance and graph edges |
| Image adapter (optional Pillow) | Multi-scale grayscale patch statistics | Spatial feature units |
| Latent field & batch prediction | Deterministic feature hashing + neighbor/global centroids | Fixed-width vectors, residuals, context coverage |
| Incremental stream observer (`OnlineObserver`) | Predict-before-update with fast and slow traces ($O(d)$ per unit) | Per-unit residual, route label, nanosecond latency receipt, snapshot |
| Active attention | Residual and context-uncertainty ranking | Ordered inspection targets |
| Exact finite future quotient | Partition refinement + replay verification | Minimal future-observation equivalence classes + shortest witnesses |

## Extended Subsystems (`v0.0.2` through `v0.0.19`)

- **Shared Ground & Evidence Contracts ([contracts.md](contracts.md), [data-ground.md](data-ground.md)):** `DataGround` byte windows, declared lenses (raw, integer, UTF-8, rational-JSON, IPv4), typed `ObserverIntention`, and content-addressed `ObservationReceipt`.
- **Formal Kernel (`formal/`, [../formal/README.md](../formal/README.md)):** Combines `VL-Math` representation/observer results with future-equivalence, action-sufficiency, fiber-factorization, and Ground-transformation theorems (`cd formal && lake build`).
- **Polynomial Trace Identification, Weighted-Matroid Insight & Frontier Expansion ([polynomial-trace-identification.md](polynomial-trace-identification.md), [polynomial-shared-acquisition.md](polynomial-shared-acquisition.md), [polynomial-insight-engine.md](polynomial-insight-engine.md), [polynomial-hypothesis-expansion.md](polynomial-hypothesis-expansion.md)):** Exact $\mathbb{F}_p$ polynomial family identification, linear-matroid greedy query selection, adjacent-degree nullspace expansion, and bounded frontier traversal without silent measurement execution.
- **Durable Structural Memory & Pluggable Realizers ([memory.md](memory.md), [realization.md](realization.md)):** 4 KiB CAS pages, append-only hash-chained journal, Pareto-frontier realizer selection, budget enforcement, and independent replay verification.
- **Neural Architecture Grounds, F32 Tensor Streams & Causal State Memory ([model-grounds.md](model-grounds.md), [neural-graphs.md](neural-graphs.md), [tensor-streams.md](tensor-streams.md), [f32-linear.md](f32-linear.md), [model-state.md](model-state.md), [integrations/vli-qwen-state.md](integrations/vli-qwen-state.md)):** `ModelGround v2`, bounded row-streaming F32 linear realizer with exact-rational verifier, page-backed causal snapshots, and optional VL-I Qwen grouped-head state adapter (synthetic fixture CI).
- **MCP Peer Interoperability & Trust Lifecycle ([agent-interoperability.md](agent-interoperability.md), [peer-authentication.md](peer-authentication.md), [shared-structural-state.md](shared-structural-state.md)):** Read-only stdio MCP server (`python -m structural_vision mcp`), optional Ed25519 `PeerTrustStore` (key rotation, revocation, sequence replay defense), and FileVisor range-bus shared structural memory ingestion (`capabilities/structural-vision.shared-structural-memory.capability.json`).
- **Local Microbenchmark:** `python benchmarks/bench_stream.py --units 512 --repeats 5` (same-host synthetic batch-vs-stream comparison only).
