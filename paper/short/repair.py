"""Sparse first-choice repair plus a dense adapter for the saved LP solutions."""
import numpy as np
if __package__:
    from .balance import degrees, require
else:
    from balance import degrees, require


def repair_ids(ids, first, experts, *, trace=False):
    """Repair T x K expert IDs at the same column loads in O(TK + E) work.

    A non-first seat is a donor. Lists are lazy. Each displaced seat can
    append at most one replacement, so invalidated entries are cheap to skip.
    """
    require(np.issubdtype(ids.dtype,np.integer) and np.issubdtype(first.dtype,np.integer),
            'integer IDs')
    slots = ids.astype(np.int64, copy=True)
    f = first.astype(np.int64, copy=False)
    t, k = slots.shape
    e = int(experts)
    require(0 < k <= e and t > 0 and f.shape == (t,) and 0 <= f.min() <= f.max() < e
            and 0 <= slots.min() <= slots.max() < e, 'ID range')
    mark = np.full(e, -1, dtype=np.int64)
    served = (slots == f[:,None]).any(1)
    requests = [[] for _ in range(e)]
    donors = [[] for _ in range(e)]
    for a in np.flatnonzero(~served):
        requests[f[a]].append(int(a))
    for index, value in enumerate(slots.flat):
        row = index // k
        require(mark[value] != row, 'duplicate ID')
        mark[value] = row
        if value != f[row]:
            donors[value].append(index)
    steps, log = 0, []
    for i in range(e):
        while requests[i] and donors[i]:
            a, idx = requests[i][-1], donors[i][-1]
            b, loc = divmod(idx,k)
            if served[a]:
                requests[i].pop()
                continue
            if slots[b,loc] != i or f[b] == i:
                donors[i].pop()
                continue
            requests[i].pop()
            donors[i].pop()
            stamp = t+steps
            mark[slots[b]] = stamp
            j = next(j for j in range(k) if mark[slots[a,j]] != stamp)
            other = int(slots[a,j])
            slots[a,j], slots[b,loc] = i, other
            served[a] = True
            if other == f[b]:
                served[b] = True
            else:
                donors[other].append(idx)
            if trace:
                log.append((a,b,i,other))
            steps += 1
    return slots, log if trace else steps


def repair(x, f, *, trace=False):
    """Dense check for evidence matrices. The adapter also scans all T x E entries."""
    t, e = x.shape
    k = int(x[0].sum())
    require(k > 0 and (x.sum(1) == k).all(), 'row size')
    c, n, u = degrees(x,f)
    ids = np.nonzero(x)[1].reshape(t,k)
    slots, result = repair_ids(ids, f, e, trace=trace)
    y = np.zeros_like(x)
    y[np.arange(t)[:,None],slots] = True
    goal = np.minimum(c,n)
    _, new_n, new_u = degrees(y,f)
    count = len(result) if trace else result
    require(np.array_equal(n,new_n) and (y.sum(1) == k).all()
            and np.array_equal(new_u,goal) and count <= (goal-u).sum(), 'repair')
    return y, result
