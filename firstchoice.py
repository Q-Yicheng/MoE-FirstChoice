"""Audit and repair top-k MoE assignments at unchanged expert loads.

The API needs one native first-choice ID per row and the expert IDs actually
selected. It has no dependency on a model runtime. See paper/short/repair.py
for the sparse exchange algorithm and the paper for the distance theorem.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from operator import index
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from paper.short.repair import repair_ids

EXAMPLE = Path(__file__).resolve().parent / "paper/short/data/example.npz"


@dataclass(frozen=True)
class Audit:
    """Per-expert counts and token-level totals. A top-k set serves at most one mark."""

    requests: NDArray[np.int64]
    loads: NDArray[np.int64]
    served: NDArray[np.int64]

    @property
    def missed(self) -> int:
        return int((self.requests - self.served).sum())

    @property
    def forced(self) -> int:
        """Smallest miss count among all assignments with the same loads."""
        return int(np.maximum(self.requests - self.loads, 0).sum())

    @property
    def recoverable(self) -> int:
        return self.missed - self.forced


def _inputs(first: ArrayLike, selected: ArrayLike, experts: int):
    f, ids, e = np.asarray(first), np.asarray(selected), index(experts)
    if ids.ndim != 2 or not 0 < ids.shape[1] <= e or ids.shape[0] == 0:
        raise ValueError("selected must have shape [tokens, k] with 1 <= k <= experts")
    if f.shape != (len(ids),):
        raise ValueError("first must contain exactly one ID per token")
    for arr in (f, ids):
        if arr.dtype.kind not in "iu" or arr.min() < 0 or int(arr.max()) >= e:
            raise ValueError("expert IDs must be integers in [0, experts)")
    return f.astype(np.int64, copy=False), ids.astype(np.int64, copy=False), e


def audit(first: ArrayLike, selected: ArrayLike, *, experts: int) -> Audit:
    """Compute the exact recoverable count, allowing arbitrary valid exchanges.

    IDs are zero-based. Each row must select the same number of distinct experts.
    This procedure does not test whether a shared bias induced the assignment.
    """
    f, ids, e = _inputs(first, selected, experts)
    # A timestamp per expert detects duplicate seats without a dense T x E mask.
    marked = np.full(e, -1, dtype=np.int64)
    for row, choices in enumerate(ids):
        for expert in choices:
            if marked[expert] == row:
                raise ValueError(f"duplicate expert in row {row}")
            marked[expert] = row
    hit = (ids == f[:, None]).any(axis=1)
    return Audit(*(np.bincount(x, minlength=e).astype(np.int64, copy=False)
                   for x in (f, ids.ravel(), f[hit])))


def repair(first: ArrayLike, selected: ArrayLike, *, experts: int) -> NDArray[np.int64]:
    """Return new expert IDs at the original loads. Inputs stay unchanged.

    The output slots are unordered. For model use, recompute mixture weights and
    consider the quality and causal-context limitations described in the paper.
    """
    f, ids, e = _inputs(first, selected, experts)
    return repair_ids(ids, f, e)[0]


def example(name: str):
    """Return first-choice IDs, actual IDs and expert count for an included example."""
    if name == "toy":
        # Figure 1, using integer hundredths. An offset of +3 goes to A and B.
        scores = np.array([[30, 29, 31, 10], [10, 14, 36, 40]])
        shifted = scores + [3, 3, 0, 0]
        # Within each unordered pair, put the lower shifted score first so that
        # the first legal exchange is B for C, as drawn in the paper.
        return scores.argmax(1), np.argsort(shifted, axis=1)[:, -2:], 4
    with np.load(EXAMPLE, allow_pickle=False) as record:
        if name == "tiny":
            f = record["first"].astype(np.int64)
            return f, np.nonzero(record["x"])[1].reshape(len(f), 2), 8
        if name == "olmoe":
            return record["deep"].argmax(1), record["ids"].astype(np.int64), 64
    raise ValueError(f"unknown example {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=["tiny", "olmoe", "toy"], default="tiny")
    parser.add_argument("--by-expert", action="store_true", help="include per-expert counts")
    args = parser.parse_args()
    f, ids, e = example(args.example)
    old = audit(f, ids, experts=e)
    new_ids, swaps = repair_ids(ids, f, e)
    new = audit(f, new_ids, experts=e)
    if not np.array_equal(new.loads, old.loads) or new.missed != old.forced:
        raise RuntimeError("load or retention check failed")
    name = {"tiny": "TinyMoE L4", "olmoe": "OLMoE-0924 L1", "toy": "Figure 1"}[args.example]
    print(f"{name} | {len(f):,} tokens | top-{ids.shape[1]} of {e} experts")
    print(f"First choices missed   {old.missed} -> {new.missed}")
    print(f"First choices restored {old.recoverable} in {swaps} swaps")
    print(f"Expert loads unchanged {e}/{e}")
    if args.by_expert:
        print("\nExpert    Requests    Load    Kept before    Kept after    Restored")
        for j in range(e):
            print(f"{j:6d}{old.requests[j]:12d}{old.loads[j]:8d}{old.served[j]:15d}"
                  f"{new.served[j]:14d}{new.served[j]-old.served[j]:12d}")


if __name__ == "__main__":
    main()
