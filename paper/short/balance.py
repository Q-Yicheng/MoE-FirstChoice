"""Exact fixed-load diagnostics. NumPy suffices for verification."""
import numpy as np


def require(test, what):
    if not test:
        raise ValueError(what)


def degrees(x, f):
    """Native first requests c, realized loads n, first requests served u."""
    t, e = x.shape
    rows = np.arange(t)
    require(x.dtype == bool and f.shape == (t,) and 0 <= f.min() <= f.max() < e,
            'assignment or first mark')
    return (np.bincount(f, minlength=e), x.sum(0),
            np.bincount(f[x[rows, f]], minlength=e))


def slack(c, h, u, d):
    """Lower bound on losses beyond the unrestricted floor at h+d."""
    require(0 <= d and (u <= np.minimum(c, h)).all(), 'slack domains')
    a = np.sort(np.minimum(c, h+d)-u)
    return int(np.maximum(0, a-np.arange(len(a))*d).sum())


def dyadic(p):
    """Scale *stored* binary32 probabilities to exact integers, with guard bits."""
    require(p.dtype == np.float32 and np.isfinite(p).all() and
            0 <= p.min() < p.max() <= 1 and abs(p.sum(1)-1).max() < 2e-6, 'scores')
    bits = int(24-np.frexp(p[p > 0].min())[1])
    require(bits <= 61 and p.shape[1] * (1 << bits) < 1 << 61, 'scale range')
    scaled = np.ldexp(p.astype(np.float64), bits)
    q = scaled.astype(np.int64)
    require(np.array_equal(q, scaled), 'inexact conversion')
    return q, bits


def dual(q, x):
    """Exact weak support. Longest paths for selected-to-unselected gains."""
    e = x.shape[1]
    neg = -(1 << 62)
    unselected = np.where(x, neg, q)
    g = np.full((e, e), neg, np.int64)
    for i in range(e):
        idx = np.flatnonzero(x[:, i])
        if idx.size:
            g[i] = (unselected[idx]-q[idx, i, None]).max(0)
    price = np.zeros(e, np.int64)
    for _ in range(e):
        step = np.maximum(price, (g+price[:, None]).max(0))
        if np.array_equal(step, price):
            return price
        price = step
    raise ValueError('positive cycle, re-solve')


def certify(q, x, f, price):
    """Return strict realizability and invariance of the entire first mask.

    A different optimum consists of cycles of tied row exchanges. Detect cycles
    in the tight graph and whether a tight arc on a cycle can touch a mark.
    """
    e = x.shape[1]
    require(price.dtype == np.int64 and price.shape == (e,) and
            0 <= price.min() <= price.max() < 1 << 61, 'dual range')
    adjusted = q-price
    low = np.where(x, adjusted, 1 << 62).min(1)
    high = np.where(~x, adjusted, -(1 << 62)).max(1)
    require((low >= high).all(), 'weak support failed')
    ties = np.flatnonzero(low == high)
    tight = np.zeros((e, e), bool)
    touch = np.zeros_like(tight)
    for a in ties:
        boundary = adjusted[a] == low[a]
        src, dst = np.flatnonzero(boundary & x[a]), np.flatnonzero(boundary & ~x[a])
        tight[np.ix_(src, dst)] = True
        if boundary[f[a]]:
            if x[a, f[a]]:
                touch[f[a], dst] = True
            else:
                touch[src, f[a]] = True
    reach = tight.copy()
    for i in range(e):
        reach |= reach[:, i, None] & reach[None, i, :]
    invariant_mask = int(not (touch & reach.T).any())
    invariant_count = invariant_mask or cycle_potentials(adjusted, x, f, ties, low, reach)
    return int(not reach.diagonal().any()), invariant_mask, int(invariant_count)


def cycle_potentials(adjusted, x, f, ties, low, reach):
    """All per-expert first counts fixed iff their vector increments telescope
    on every strongly connected component of the tight exchange graph."""
    e = x.shape[1]
    adj = [[] for _ in range(e)]
    for a in ties:
        boundary = adjusted[a] == low[a]
        for i in np.flatnonzero(boundary & x[a]):
            for j in np.flatnonzero(boundary & ~x[a] & reach[:, i]):
                adj[i].append((j, f[a], int(f[a] == j)-int(f[a] == i)))
    val = {}
    for root in range(e):
        if root in val:
            continue
        val[root] = np.zeros(e, dtype=int)
        todo = [root]
        while todo:
            i = todo.pop()
            for j, mark, change in adj[i]:
                want = val[i].copy()
                want[mark] += change
                if j not in val:
                    val[j] = want
                    todo.append(j)
                elif not np.array_equal(val[j], want):
                    return False
    return True


def flow(q, k, h):
    """Candidate solution only. No correctness decision relies on solver tolerances."""
    from ortools.graph.python.min_cost_flow import SimpleMinCostFlow
    t, e = q.shape
    require(t*k == e*h and 0 < k < e, 'saturation')
    m = SimpleMinCostFlow()
    src = np.repeat(np.arange(t, dtype=np.int32), e)
    dst = np.tile(np.arange(t, t+e, dtype=np.int32), t)
    cost = (q.max(1, keepdims=True)-q).ravel()
    edges = m.add_arcs_with_capacity_and_unit_cost(src, dst, np.ones(t*e, np.int64), cost)
    m.set_nodes_supplies(np.arange(t+e, dtype=np.int32), np.r_[np.full(t, k), np.full(e, -h)])
    status = m.solve()
    require(status == m.OPTIMAL, f'flow status {status}')
    x = m.flows(edges).reshape(t, e).astype(bool)
    require((x.sum(1) == k).all() and (x.sum(0) == h).all(), 'flow feasibility')
    return x


def analyze(p, f, x, k, h):
    t, e = p.shape
    require(x.shape == p.shape and (x.sum(1) == k).all() and
            (x.sum(0) == h).all(), 'primal')
    require((p[np.arange(t), f] == p.max(1)).all(), 'mark')
    q, bits = dyadic(p)
    price = dual(q, x)
    unique, mask_fixed, fixed = certify(q, x, f, price)
    c, n, u = degrees(x, f)
    d = int(np.maximum(0, c-n).sum())
    m = int(t-u.sum())
    ties = int(((p == p.max(1, keepdims=True)).sum(1) > 1).sum())
    return dict(bits=bits, firstties=ties, unique=unique, mask_fixed=mask_fixed, fixed=fixed, floor=d, lost=m,
                gap=m-d, **{f'd{a}':slack(c, h, u, a) for a in (1, 2, 4, 8, 16)}), price
