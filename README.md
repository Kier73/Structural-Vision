# Structural Vision

Structural Vision observes raw byte streams, text, HTML, tables, JSON, and images through one shared provenance-linked latent observation contract, incremental predict-before-update streaming, exact finite-observer quotients, and durable content-addressed memory. It consumes supplied local payloads or FileVisor byte ranges, and it outputs structured inspection reports, attention priorities, polynomial acquisition insights, and zero-float capability receipts.

Part of the Virtual Layer (VL-E) stack. Sits between `FileVisor-main` (optional range-bus upstream) and `VL-Math` (formal kernel lineage) and `The Virtual Layer`, `temp-main`, `V.I.P`, and `Intelligent-Emulation-main` (downstream).

## Quick Start

Requires Python >=3.11 with zero mandatory third-party dependencies (`Pillow`, `mcp`, and Ed25519 `cryptography` are optional extras). Run from the repository root:

```sh
python -m pytest -q
python -m structural_vision inspect path/to/file.csv --top-k 5
```

Observed result on cold local run:

- `python -m pytest -q`: `664 passed, 30 skipped` (`0 failed`; skipped tests gate optional `mcp` SDK and `VL_CORE_LIBRARY` native conformance runs).

Optional formal Lean 4 kernel build:

```sh
cd formal && lake build
```

## Contracts and Invariants

- **Determinism:** Modality extraction, deterministic feature hashing, relational context propagation, `OnlineObserver` fast/slow updates, exact finite quotients, and canonical SHA-256 receipts are deterministic for fixed inputs and configuration.
- **Numeric policy:** Core structural features and online latent projections use finite IEEE-754 floats; the narrow F32 linear realizer checks every output against an exact rational verifier (`fractions.Fraction`) and rejects mismatches. Finite-field polynomial acquisition operates exactly over $\mathbb{F}_p$, and exported capability envelopes enforce zero-float wire rules (`contains_float == False`).
- **Failure mode:** Invalid signatures, revoked peer keys, replay sequence violations, exceeded byte/step budgets, F32 verifier mismatches, and unresolved polynomial degree frontiers fail closed with explicit refusal or `INDETERMINATE` status.
- **Data boundary:** The core processes caller-supplied inputs locally and parses HTML as inert data without executing scripts or fetching external URLs. Observed tensor windows carry `OBSERVED_RANGE` scope unless backed by an independent full-file proof, and proposed acquisition queries are never silently treated as acquired measurements.

## Codebase Map

- `src/structural_vision/adapters/`: Modality adapters for bytes, text, HTML, CSV/TSV, JSON, and optional images.
- `src/structural_vision/{models,latent,prediction,streaming,attention,engine,cli}.py`: Shared observation contract, deterministic feature hashing, contextual residuals, `OnlineObserver`, active attention, and CLI.
- `src/structural_vision/{contracts/,data_ground.py,finite_observer.py,quotient.py}`: Source-linked `DataGround`, declared lenses, and exact finite future-observation quotients.
- `src/structural_vision/{storage,memory,cache,realization}.py`: 4 KiB CAS page store, hash-chained journal, Pareto realizer registry, and causal model-state snapshots.
- `src/structural_vision/shared_memory/`: Shared structural memory, `PeerTrustStore`, FileVisor range-bus bridge, and capability exporter (`capability_export.py`).
- `capabilities/`: 15-key manifests (`structural-vision.shared-structural-memory.capability.json`, `structural-vision.multimodal-active-observer.capability.json`).
- `formal/`: Lean 4 kernel combining `VLMath` and `VLObserver` theorems.
- `tests/`, `examples/`, `benchmarks/`, `docs/`: 64 test suites, runnable examples, same-host stream microbenchmark (`benchmarks/bench_stream.py`), and architecture specs.

## Component Status

| Component | Status | Verification |
|---|---|---|
| Modality Adapters, Latent Field, `OnlineObserver` & Quotients | Verified | `python -m pytest -q` (664 passed, 30 skipped) |
| Shared Structural Memory & FileVisor Range-Bus Capability | Verified | `python -m pytest tests/test_shared_structural_memory.py -q` (16 passed) |
| Polynomial Trace Identification, Matroid Insight & Frontier Engines | Verified | `tests/test_polynomial_*.py`, `examples/polynomial_*.py` |
| Durable CAS Memory, F32 Rational-Verified Linear Realizer & Model-State Snapshots | Verified | `tests/` + `examples/f32_linear.py`, `examples/model_state_roundtrip.py` |
| Read-Only MCP Server & Ed25519 `PeerTrustStore` | Optional extra | Requires `.[agents,security]` (`tests/test_agent_interoperability.py`, `tests/test_peer_trust.py`) |
| Lean 4 Formal Kernel (`formal/`) | Verified (CI) | `cd formal && lake build` |

## Documentation

- Conceptual model, diagram, design principles, and open questions: [docs/THEORY.md](docs/THEORY.md)
- Detailed `v0.0.2`–`v0.0.19` subsystem status: [docs/STATUS.md](docs/STATUS.md)
- Contracts, memory, realization, ecosystem, and peer authentication: [docs/architecture.md](docs/architecture.md), [docs/contracts.md](docs/contracts.md), [docs/memory.md](docs/memory.md), [docs/system-contracts.md](docs/system-contracts.md), [docs/ecosystem/README.md](docs/ecosystem/README.md), [docs/agent-interoperability.md](docs/agent-interoperability.md)
