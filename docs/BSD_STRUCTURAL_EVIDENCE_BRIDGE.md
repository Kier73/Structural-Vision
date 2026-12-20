# Structural evidence bridge: innovation rank and BSD-inspired transfer

Date: 2026-12-20

## Existing foundation

Structural Vision already contains a formal foundation for the key innovation
operation:

- `formal/VLObserver/InnovationRank.lean` states that a candidate response
  row is outside the current row span exactly when it has nonzero pairing with
  some vector in the current right kernel.
- `formal/VLObserver/WeightedMatroidGreedy.lean` develops weighted selection
  under independence constraints.
- `src/structural_vision/prediction.py` and the acquisition modules provide
  operational prediction and observation-selection context.

The shared executable counterpart is being developed in
[Kier73/In-Formation-Space, experiments/bsd-structural-transfer](https://github.com/Kier73/In-Formation-Space/tree/bsd-structural-transfer-20261220/experiments/bsd-structural-transfer).

## Contract alignment

For an observation row (r) and current row family (A):

[
r 
otin operatorname{rowspan}(A)
iff
exists v in ker(A): r v 
e 0.
]

The Python implementation emits the witness (v), not merely a Boolean
novelty score. This makes innovation independently checkable.

## Integration direction

1. Convert candidate visual measurements into rows over a declared feature
   coordinate schema.
2. Ask the exact innovation engine whether a candidate adds rank.
3. Preserve the right-kernel witness with the candidate's source/frame receipt.
4. Use weighted matroid selection to choose useful observations under cost.
5. Keep approximate participation-ratio diagnostics separate from exact rank.
6. Preserve a separate global consistency check when constraints include
   nonzero right-hand sides.

## Formal boundary

The Lean structure makes annihilator duality and rank insertion explicit.
Its module comments identify construction of the concrete certificates from
the Python RREF routine as remaining work. Do not claim the Python engine is
formally verified by the existing Lean theorem. The bridge is an executable
counterpart with shared mathematical contracts; a future refinement should
prove the implementation-to-Lean correspondence.

## Acceptance tests

- Every reported innovation includes a right-kernel witness.
- Witness annihilates all previously admitted rows.
- Candidate row has nonzero pairing with witness.
- Exact rank agrees with the number of admitted innovations.
- Active acquisition reports cost and source provenance separately from
  mathematical novelty.
