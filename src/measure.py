"""Finite-difference norm of one pass on an untrained toy block.

This under-samples the top singular direction. On the trained 106M checkpoint the same
method reported 1.001 where power iteration gives 2.770; see research/REPORT.md.
"""

from __future__ import annotations

from loops import jacobian_norm

print("toy residual   finite-difference ||J|| =", round(jacobian_norm(False), 3))
print("toy skip-free  finite-difference ||J|| =", round(jacobian_norm(True), 3))
print("(toy check only: the trained-checkpoint measurement used power iteration)")
