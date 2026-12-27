"""Refresh or check the 79 recorded swaps embedded in the offline browser demo."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from firstchoice import EXAMPLE, audit, example
from paper.short.repair import repair_ids


def trace():
    f, ids, e = example("tiny")
    with np.load(EXAMPLE, allow_pickle=False) as z:
        p = z["p"].astype(np.float64)
    old = audit(f, ids, experts=e)
    goal, moves = repair_ids(ids, f, e, trace=True)
    working = ids.copy()
    records = []
    for step, (a, b, i, j) in enumerate(moves, 1):
        left, right = working[a], working[b]
        if (j not in left or i in left or i not in right or j in right
                or f[a] != i or f[b] == i):
            raise RuntimeError("invalid move")
        delta = p[a,i] - p[a,j] + p[b,j] - p[b,i]
        records.append([a, b, i, j, int(left[left != j][0]), int(right[right != i][0]),
                        int(f[b]), float(delta)])
        left[left == j] = i
        right[right == i] = j
        check = audit(f, working, experts=e)
        if not np.array_equal(check.loads, old.loads) or check.missed != old.missed - step:
            raise RuntimeError("a prefix missed the exact repair target")
    if len(records) != 79 or not np.array_equal(working, goal):
        raise RuntimeError("unexpected terminal assignment")
    return dict(requested=old.requests.tolist(), served=old.served.tolist(),
                loads=old.loads.tolist(), moves=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    page = ROOT / "demo.html"
    text = page.read_text(encoding="utf8")
    record = json.dumps(trace(), separators=(",", ":"))
    result, n = re.subn('(<script type="application/json" id="batch">).*?(</script>)',
                        lambda m: m[1]+record+m[2], text, flags=re.DOTALL)
    if n != 1:
        raise RuntimeError("HTML trace container not found")
    if opts.check and result != text:
        raise RuntimeError("stale replay, run python scripts/replay.py")
    if not opts.check:
        page.write_text(result, encoding="utf8")
    print("79 swaps checked against the recorded batch. Every prefix preserves all eight loads.")
