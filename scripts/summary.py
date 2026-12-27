"""Recompute the README counts from the released tables with the Python standard library.

This is a consistency check on the reported tables. For the independent checks
on the original frozen scores, see paper/short/audit.py all.
"""
from collections import Counter
import csv
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "paper" / "short" / "data"


def rows(name, **filters):
    with (DATA / f"{name}.csv").open(newline="", encoding="utf8") as source:
        return [r for r in csv.DictReader(source)
                if all(r[k] == str(v) for k, v in filters.items())]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    matrices = rows("olmoe", model="0924-GPU")
    check(Counter((int(r["book"]), int(r["layer"])) for r in matrices)
          == Counter((b, layer) for b in range(44) for layer in range(1, 17)),
          "Expected 16 distinct layers for each of 44 books")
    for r in matrices:
        check(int(r["lost"]) == int(r["floor"]) + int(r["gap"])
              and int(r["gap"]) == int(r["swaps"]) and r["fixed"] == "1",
              "Miss decomposition, certified retention count or swap discrepancy")
    fits = [r for r in matrices if int(r["floor"]) == 0]
    positive = sum(int(r["gap"]) > 0 for r in matrices)
    conflicts = sum(int(r["gap"]) > 0 for r in fits)
    print("OLMoE-0924   |   44 first batches × 16 layers")
    print(f"Recoverable first choices in {positive}/{len(matrices)} matrices.")
    print(f"All first choices fit in {len(fits)} matrices. Biases fail in {conflicts}/{len(fits)}.")
    check((positive, len(fits), conflicts) == (685, 425, 422), "OLMoE headline changed")
    print("Layer    Missed    Forced    Recoverable")
    for layer in range(1, 17):
        panel = [r for r in matrices if int(r["layer"]) == layer]
        lost, forced, gap = (mean(int(r[k]) for r in panel) for k in ("lost", "floor", "gap"))
        print(f"{layer:5d}{lost:10.2f}{forced:10.2f}{gap:15.2f}")

    print("\nTinyMoE L4   |   44 books × 16 batches")
    print("Cap    Positive lower bound    Mean lower    Mean upper")
    for h, expected in [(728, 704), (756, 685), (792, 613)]:
        panel = rows("brackets", cap=h)
        check(Counter((int(r["book"]), int(r["batch"])) for r in panel)
              == Counter((b, j) for b in range(44) for j in range(16)), "Missing cap rows")
        lo = [int(r["lower"]) for r in panel]
        hi = [int(r["upper"]) for r in panel]
        n = sum(v > 0 for v in lo)
        check(n == expected and all(0 <= x < y for x, y in zip(lo, hi, strict=True)),
              "Changed upper or lower bound")
        print(f"{h:3d}{n:19d}/{len(panel)}{mean(lo):14.2f}{mean(hi):14.2f}")

    print("\nTinyMoE L4   |   Score minus First, nats/token")
    for split, size in [("books", 32), ("match", 44)]:
        panel = rows("quality", split=split)
        check(Counter((int(r["book"]), int(r["batch"])) for r in panel)
              == Counter((b, j) for b in range(size) for j in range(16)), "Missing loss rows")
        delta = mean(float(r["nll_s"]) - float(r["nll_r"]) for r in panel)
        summary, = rows("quality_summary", split=split, metric="diff")
        check(abs(delta - float(summary["point"])) < 1e-12, "Mean paired loss discrepancy")
        lo, hi = float(summary["lo"]), float(summary["hi"])
        print(f"{size} books    {delta:.6f}    reported 95% interval [{lo:.6f}, {hi:.6f}]")


if __name__ == "__main__":
    main()
