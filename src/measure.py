"""Measure the Jacobian norm of one pass, for the two loop forms."""

from __future__ import annotations

from loops import jacobian_norm

print("residual  ||J|| =", round(jacobian_norm(False), 3))
print("skip-free ||J|| =", round(jacobian_norm(True), 3))
