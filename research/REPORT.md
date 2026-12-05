# Contractive loops, measured

2026-12-05.

## Claim

A looped model only gains from additional passes if the pass map is contractive. Residual
passes are not, and cannot be made so by any hyperparameter that leaves the identity term in
place.

## Evidence

Four attempts to contract a residual loop on a live 106M checkpoint, all measured by
finite differences over 128-token windows:

| attempt | pass norm |
|---|---|
| baseline | 1.135 |
| learned gate multiplier 0.7 | 1.102 |
| per-weight spectral normalisation | 1.106 |
| pure outer write, residual inside the block | 1.099 |
| skip-free block, spectral cap 0.9 | 1.001 |

The first four fail for the same reason: `J = I + J_f`. Only removing the residual inside the
loop window removes the identity term.

Quality follows: on a 12k-step model, held-out cross-entropy falls 5.2319 / 5.0165 / 4.8815 /
4.8424 at 1 / 2 / 4 / 8 passes, while the residual model bottoms out at two passes
(5.3001) and regresses at four (5.3393).

## What would refute this

- A residual loop whose finite-difference pass norm stays below one after training: that
  would mean the branch has negative eigenvalues and cancels the identity, which we never
  observed.
- A skip-free loop whose pass curve is not monotone: that would mean contraction is not the
  binding constraint.

## Cost of the alternative

Contraction is not free at fixed compute. 96 dense layers reach 1.487 BPB against 1.507 for
eight passes at 5999 steps. The loop pays off in bytes, not FLOPs: the same quality from a
file that is eight times smaller.
