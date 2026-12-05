# dormouse-loops

More passes at evaluation improve held-out loss at fixed training computation. The loop is
**not** contractive. An earlier version of this repository claimed a skip-free loop had operator norm
1.001 and that contraction explained the gain. That claim is retracted; the pass curve is what
survives.

Paper: [`paper/main.pdf`](paper/main.pdf).

![pass curve](figures/pass_curve.png)

## Result

A 12k-step skip-free model and a 4k-step residual checkpoint, held-out cross-entropy at
evaluation:

| passes | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| skip-free | 5.2319 | 5.0165 | 4.8815 | **4.8424** |
| relative to 1 pass | - | -4.1% | -6.7% | -7.4% |

The residual form, which writes `h + f(h)`, is best at two passes and worse at four:

| passes | 1 | 2 | 4 |
|---|---|---|---|
| residual | 5.3522 | **5.3001** | 5.3393 |

At equal FLOPs, stacking parameters wins. A 96-layer dense stack reaches 1.487 BPB against
1.507 BPB for an eight-pass loop over 12 layers at 5999 steps. The loop's case is bytes, not
compute: it reuses 12 layers eight times instead of holding 96. This repository does not
report an equal-bytes quality win.

## Retraction: the loop is not contractive

A residual pass `h + f(h)` has Jacobian `I + J_f`, so the identity term is present for any
positive gain. A skip-free pass `f(h)` has Jacobian `J_f` and can contract in principle. On the
trained 106M model it does not.

| measurement | norm of one pass |
|---|---|
| residual baseline, finite differences | 1.135 |
| learned gate 0.7, finite differences | 1.102 |
| per-weight spectral normalisation, finite differences | 1.106 |
| pure outer write, finite differences | 1.099 |
| skip-free, spectral cap 0.9, random probe, finite differences | ~~1.001~~ retracted |
| skip-free block map, power iteration | **2.770** |
| skip-free gated update, power iteration | **1.194** |

Finite differences over random directions under-sampled the top singular direction by about
2.8x here. The 1.001 row records the wrong method; it is not a valid estimate of the
operator norm. The gate lowers the norm from 2.770 to 1.194 but stops above one.

## What this does not show

- Contraction is neither necessary nor sufficient for an extra pass to help. The pass curve is
  measured; its mechanism is open.
- The spectral radius was not measured, because the FLA KDA kernel does not support the
  transform.
- One model size (106M), one training run. No error bars. The two forms are not step-matched:
  the residual checkpoint is 4k steps, the skip-free one 12k. The within-model pass curve is
  the comparison; the cross-form gap is not controlled.
- The 106M checkpoint and the training stack are not in this repository. `src/` is an
  untrained 64-wide toy, not the experiment.

## Prior art

Loop-map geometry and convergence are existing lines of work, not claims of this repository:

- *Rotate the Loop: Blockwise Conformality for Looped Transformers*, Zemtsov et al.,
  [arXiv:2610.14030](https://arxiv.org/abs/2610.14030).
- *Solve the Loop: Attractor Models for Language and Reasoning*, Fein-Ashley and Rashidinejad,
  [arXiv:2605.12466](https://arxiv.org/abs/2605.12466).
- *Loop-Count Schedules in Looped Transformers: An Empirical Study*, Kolokolov,
  [arXiv:2611.29704](https://arxiv.org/abs/2611.29704).

No novelty is claimed for contraction, for loop-map geometry, or for convergence as a
requirement.

## Reproduce

```bash
pip install torch
cd src && python measure.py
```

The script prints the finite-difference norm of an untrained 64-wide block in seconds on CPU.
It is a shape check and does not reproduce the trained-checkpoint numbers above. Those came
from a live 106M checkpoint; power iteration replaced finite differences after the retraction.

## Files

| path | what |
|---|---|
| `src/loops.py` | both block forms, the loop, the Jacobian measurement |
| `src/measure.py` | the toy check |
| `figures/make.py` | the curve in this README |
| `research/REPORT.md` | the write-up, including the retraction |
