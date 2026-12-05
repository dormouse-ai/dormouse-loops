"""Two loop forms, one measurement: does an extra pass buy anything?

A residual pass is `h + f(h)`, whose Jacobian is `I + J_f`: its norm cannot fall below one
while the branch has a positive gain. A skip-free pass is `f(h)`, whose Jacobian is the
branch's own and can contract in principle. On the trained checkpoint it does not; the
finite difference here is a toy check and under-samples the top singular direction.

This module trains a tiny model on a task where depth pays (an iterated permutation) and
reports held-out loss against the number of passes for both forms.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["Block", "LoopModel", "jacobian_norm", "make_task", "train"]

#: A task whose answer needs several sequential steps: apply a fixed permutation `depth`
#: times to a one-hot vector. With one pass the model must guess; with enough passes it can
#: unroll the composition.
SYMBOLS = 16
DEPTH = 4


def make_task(batch: int, device: torch.device, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """`x` is a one-hot symbol, `y` the symbol after `DEPTH` applications of a permutation."""
    generator = torch.Generator(device=device).manual_seed(0 if seed is None else seed)
    permutation = torch.randperm(SYMBOLS, generator=generator).to(device)
    for _ in range(DEPTH - 1):
        permutation = permutation[permutation]
    symbols = torch.randint(0, SYMBOLS, (batch,), device=device, generator=generator)
    x = torch.nn.functional.one_hot(symbols, SYMBOLS).float()
    y = permutation[symbols]
    return x, y


class Block(nn.Module):
    """One block, either as a residual write or as a pure map."""

    def __init__(self, width: int, pure: bool) -> None:
        """Two layers and a norm; `pure` drops the identity term."""
        super().__init__()
        self.pure = pure
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, width * 2)
        self.down = nn.Linear(width * 2, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """One traversal."""
        value = self.down(torch.nn.functional.gelu(self.up(self.norm(x))))
        return value if self.pure else x + value


class LoopModel(nn.Module):
    """`passes` traversals of one block, with a loss demanded at every pass."""

    def __init__(self, width: int = 64, pure: bool = True) -> None:
        """Embed the symbol, run the block, decode."""
        super().__init__()
        self.embed = nn.Linear(SYMBOLS, width)
        self.block = Block(width, pure)
        self.norm_out = nn.LayerNorm(width)
        self.head = nn.Linear(width, SYMBOLS)

    def forward(self, x: torch.Tensor, passes: int) -> list[torch.Tensor]:
        """Every pass predicts the answer, so a pass that does not help costs loss."""
        hidden = self.embed(x)
        logits = []
        for _ in range(passes):
            hidden = self.block(hidden)
            logits.append(self.head(self.norm_out(hidden)))
        return logits


def train(pure: bool, passes: int, steps: int, device: torch.device) -> float:
    """Train at one pass count, return held-out loss."""
    torch.manual_seed(0)
    model = LoopModel(pure=pure).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        x, y = make_task(128, device)
        logits = model(x, passes)
        loss = sum(nn.functional.cross_entropy(piece, y) for piece in logits) / passes
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        x, y = make_task(512, device, seed=99)
        logits = model(x, passes)
        return float(nn.functional.cross_entropy(logits[-1], y))


def jacobian_norm(pure: bool, draws: int = 32) -> float:
    """Finite-difference norm of one pass: |f(h + e) - f(h)| / |e|, averaged."""
    torch.manual_seed(0)
    model = LoopModel(pure=pure)
    total = 0.0
    with torch.no_grad():
        for _ in range(draws):
            h = torch.randn(1, 64)
            eps = torch.randn_like(h) * 1e-3
            moved = model.block(h + eps) - model.block(h)
            total += float(moved.norm() / eps.norm())
    return total / draws
