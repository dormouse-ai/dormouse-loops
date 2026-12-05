"""The pass curve measured on the real model: held-out CE against pass count."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

passes = [1, 2, 4, 8]
ce_fixed = [5.3522, 5.3001, 5.3393, None]   # residual, 4k-step checkpoint
ce_skipfree = [5.2319, 5.0165, 4.8815, 4.8424]  # skip-free, 12k steps

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(passes[:3], ce_fixed[:3], "o--", color="#c44e52", label="residual loop (||J|| 1.135)")
ax.plot(passes, ce_skipfree, "o-", color="#1f77b4", linewidth=2, label="skip-free loop (not contractive)")
ax.set_xscale("log", base=2)
ax.set_xticks(passes)
ax.set_xticklabels([str(x) for x in passes])
ax.set_xlabel("passes at evaluation")
ax.set_ylabel("held-out cross-entropy")
ax.set_title("More passes help a skip-free loop; the residual form regresses")
ax.legend(frameon=False)
ax.grid(alpha=0.2)
fig.tight_layout()
out = Path(__file__).with_name("pass_curve.png")
fig.savefig(out, dpi=160)
print("wrote", out)
