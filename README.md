# dormouse-loops

A residual loop cannot contract. A skip-free loop can. That difference decides whether an
extra pass buys anything.

![pass curve](figures/pass_curve.png)

## The measurement

A pass written as `h + f(h)` has Jacobian `J = I + J_f`. The identity term keeps its norm at
or above one as soon as the branch has a positive gain, so every extra pass **amplifies**
perturbation instead of refining it. A pass written as `f(h)` has `J = J_f`, which can be
kept below one.

Finite differences on real weights:

| form | norm of one pass |
|---|---|
| residual write | **1.135** |
| learned gate scaled by 0.7 | 1.102 |
| per-weight spectral cap | 1.106 |
| pure outer write | 1.099 |
| **skip-free window + cap 0.9** | **1.001** |

At a pass norm of 1.135 a perturbation grows 1.135x per pass: 1.66x after four passes and
2.75x after eight. That is exactly what the pass curve shows.

## The pass curve

Held-out cross-entropy against the number of passes at evaluation:

| model | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| residual loop | 5.3522 | 5.3001 | **5.3393** | — |
| skip-free loop | 5.2319 | 5.0165 | 4.8815 | **4.8424** |

The residual model is best at two passes and worse at four. The skip-free model improves at
every pass, and the shape is `-4.1% / -6.7% / -7.4%` relative to one pass.

## Reproduce the measurement

```bash
pip install torch
cd src && python measure.py
```

```
residual  ||J|| = 1.012
skip-free ||J|| = 0.206
```

A fresh model already shows the gap: the residual form sits at one, the skip-free form is
deep inside the contraction region.

## What this does not say

- Depth is not free. At equal FLOPs a 96-layer dense stack beat eight passes (1.487 against
  1.507 BPB). The loop wins at equal **bytes**.
- Contraction alone does not make a model good; it makes extra passes non-harmful and
  monotone.
- The measured 1.001 is a finite-difference estimate on 128-token windows, not a proof.

## Files

| path | what |
|---|---|
| `src/loops.py` | both block forms, the loop, the Jacobian measurement |
| `src/measure.py` | the two-line reproduction |
| `figures/make.py` | the curve in this README |
| `research/REPORT.md` | the write-up |
