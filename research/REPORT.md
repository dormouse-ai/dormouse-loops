# Depth sharing: more passes help, contraction does not explain it

2026-12-05. Revised after the operator-norm measurement was re-run with power iteration.

## Claim

On equal computation, a skip-free loop improves held-out cross-entropy at every pass count we
tested, from one to eight. A residual loop does not: it is best at two passes and worse at
four. The improvement is not explained by contraction. The earlier claim that the skip-free
loop is contractive is retracted.

## The retraction

An earlier version of this report measured the pass norm by finite differences over random
directions and reported 1.001 for the skip-free block, then concluded that contraction drives
the pass curve. Finite differences under-sample the top singular direction: the estimate was
about 2.8x low. Power iteration on the same weights gives:

| measurement | pass norm |
|---|---|
| skip-free block map, power iteration | 2.770 |
| skip-free gated update, power iteration | 1.194 |

Both are above one. The loop is not contractive by operator norm, and convergence is not a
requirement for the pass curve below. What remains from the first measurement is the
finite-difference table, kept here as a record of the method that failed:

| configuration | finite-difference norm |
|---|---|
| residual baseline | 1.135 |
| learned gate multiplier 0.7 | 1.102 |
| per-weight spectral normalisation | 1.106 |
| pure outer write, residual inside the block | 1.099 |
| skip-free block, spectral cap 0.9, random probe | 1.001 (under-estimate) |

The first four keep the identity term `I + J_f` inside the loop window. Removing it allows
contraction in principle; on the trained weights it did not produce contraction in practice.

## Quality

Held-out cross-entropy at evaluation. The skip-free model is a 12k-step checkpoint; the
residual checkpoint is 4k steps:

| model | 1 pass | 2 passes | 4 passes | 8 passes |
|---|---|---|---|---|
| residual | 5.3522 | **5.3001** | 5.3393 | - |
| skip-free | 5.2319 | 5.0165 | 4.8815 | **4.8424** |

The skip-free model improves by 4.1%, 6.7% and 7.4% relative to one pass. The residual model
regresses after the second pass. The two forms are not step-matched; the within-model pass
curve is the comparison, not the cross-form gap.

## Cost of the alternative

At equal FLOPs, stacking parameters beat looping: a 96-layer dense stack reached 1.487 BPB
against 1.507 BPB for an eight-pass loop over 12 layers at 5999 steps. The loop is a bytes
trade, since it holds 12 layers instead of 96. This report does not measure an equal-bytes
quality comparison.

## What would refute this

- A skip-free loop whose pass curve is not monotone on equal computation. That would make the
  surviving result conditional.
- A residual loop that improves monotonically at the same scale and budget. That would weaken
  the contrast between the two forms.
- A power-iteration measurement below one on a trained skip-free checkpoint. That would revive
  contraction as a description, though not as a requirement.

## Prior art

- *Rotate the Loop: Blockwise Conformality for Looped Transformers*, Zemtsov et al.,
  arXiv:2610.14030.
- *Solve the Loop: Attractor Models for Language and Reasoning*, Fein-Ashley and Rashidinejad,
  arXiv:2605.12466.
- *Loop-Count Schedules in Looped Transformers: An Empirical Study*, Kolokolov,
  arXiv:2611.29704.

No novelty is claimed for contraction, loop-map geometry, or convergence as a requirement.

## Reproduction

`src/loops.py` contains both block forms and the finite-difference measurement.
`src/measure.py` runs an untrained 64-wide toy on CPU. The 106M checkpoint and the FLA kernel
needed for the power-iteration measurement are not part of this repository; the numbers above
come from the training stack and are recorded here as the primary source.
