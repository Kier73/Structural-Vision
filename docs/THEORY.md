# Structural Vision — Conceptual Model, Design Principles, and Research Questions

This document preserves the conceptual framing, architecture diagram, design principles, open research questions, and development philosophy moved out of `README.md`.

## The Central Idea

Webpages, spreadsheets, images, documents, and raw byte streams have distinct native geometries (hierarchy/links, cells/formulas, spatial patches, byte offsets/distributions). Structural Vision translates modality-specific evidence into one shared latent observation contract while keeping every latent unit linked to its original source provenance.

```mermaid
flowchart TD
    A[External observations] --> B1[HTML / web adapter]
    A --> B2[Image adapter]
    A --> B3[Table adapter]
    A --> B4[JSON / text adapter]
    A --> B5[Raw byte adapter]
    B1 --> C[Observation units + relationships]
    B2 --> C
    B3 --> C
    B4 --> C
    B5 --> C
    C --> D[Multi-perspective structural features]
    D --> E[Shared latent observation field]
    E --> F[Relational context propagation]
    F --> G[Predictive observation]
    G --> H[Residuals / uncertainty / anomalies]
    H --> I[Active attention policy]
    I --> J[Inspection targets]
    J -. request deeper observation .-> A
    E --> K[Classification and reasoning interfaces]
    E <--> L[Structural memory]
```

## Design Principles

1. **Observe before interpreting:** Separate acquisition and structural description from semantic conclusions.
2. **One internal contract, multiple adapters:** Modality adapters expose evidence through `ObservationUnit`, features, positions, provenance, relationships, and metadata.
3. **Preserve provenance:** Link units to source identity, locator, or byte range.
4. **Preserve relationships:** Retain hierarchy, adjacency, containment, sequence, and dependencies.
5. **Use multiple resolutions:** Inspect coarse global structure and fine local detail independently.
6. **Separate evidence from inference:** Keep features, latent vectors, predictions, residuals, and attention priorities distinct.
7. **Make uncertainty actionable:** Prioritize inspection using prediction residuals and context uncertainty.
8. **Keep a deterministic reference:** Evaluate learned representations against reproducible deterministic feature hashing.
9. **Preserve source linkage:** Every compression stage retains provenance back to original evidence.
10. **Build through falsifiable experiments:** Pair each architectural claim with an experiment, metric, and test.

## Open Research Questions

1. **Latent geometry:** Organizing cross-modal observations through discovered relationships.
2. **Cross-modal structure:** Identifying features reusable across modalities vs. modality-specific encoders.
3. **Hierarchical observation:** Creating, merging, splitting, and revisiting coarse-to-fine units.
4. **Predictive learning:** Predicting hidden structural representations vs. reconstructing raw input.
5. **Active perception:** Allocating observation budget using uncertainty, expected information gain, and task relevance.
6. **Epistemic vs. representational failure:** Separating prediction error from inadequate latent basis.
7. **Memory:** Versioning, reconstructing, and verifying persistent structural abstractions.
8. **Evaluation:** Isolating format detection, feature design, and representation learning contributions.

See [architecture.md](architecture.md), [ecosystem/README.md](ecosystem/README.md), [system-contracts.md](system-contracts.md), and [latency-and-adaptation.md](latency-and-adaptation.md).
