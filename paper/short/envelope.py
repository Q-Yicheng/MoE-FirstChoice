"""Sharp relative-bias limits and a mark certificate at a relaxed cap.

All integer differences are calculated after exact power-of-two scaling. The
OR-Tools dependency is only used for the optional --solve mode. A verifier
needs only the small E by E bias table and the original probability array.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

from balance import dyadic, require


def optimize(q, k, cap):
    """Maximize unshifted score at each vertex of the feasible load simplex."""
    from ortools.graph.python.min_cost_flow import SimpleMinCostFlow
    t, e = q.shape
    low = t*k-(e-1)*cap
    require(0 < low <= cap < t, 'capacity outside the simplex regime')
    src = np.repeat(np.arange(t,dtype=np.int32), e)
    dst = np.tile(np.arange(t,t+e,dtype=np.int32), t)
    m = SimpleMinCostFlow()
    edges = m.add_arcs_with_capacity_and_unit_cost(
        src, dst, np.ones(t*e,np.int64), (q.max(1,keepdims=True)-q).ravel())
    m.set_nodes_supplies(np.arange(t+e,dtype=np.int32),
                         np.r_[np.full(t,k),np.full(e,-cap)])
    potentials = []
    for j in range(e):
        m.set_node_supply(t+j, -low)
        status = m.solve()
        require(status == m.OPTIMAL, f'flow {status}')
        x = m.flows(edges).reshape(t,e).astype(bool)
        degrees = np.full(e,cap)
        degrees[j] = low
        require((x.sum(1) == k).all() and (x.sum(0) == degrees).all(), 'vertex primal')
        potentials.append(greatest(q, x, j))
        m.set_node_supply(t+j, -cap)
    return np.stack(potentials)


def greatest(q, x, root):
    """Longest paths of score gains from root, negated for additive biases."""
    e = q.shape[1]
    require(int(q.max())*e < 1 << 58, 'distance range')
    neg = -(1 << 60)
    g = np.full((e,e), neg, np.int64)
    alt = np.where(x, neg, q)
    for i in range(e):
        sel = x[:, i]
        g[i] = (alt[sel] - q[sel, i, None]).max(0)
    c = np.full(e, neg, np.int64)
    c[root] = 0
    for _ in range(e):
        nxt = np.maximum(c, (g+c[:,None]).max(0))
        if np.array_equal(nxt, c):
            require(c.min() > -(1 << 58), 'unreachable')
            return -c
        c = nxt
    raise ValueError('positive gain cycle')


def witness(q, k, cap, b):
    """Check extremal prices by integral flow over the cutoff ties alone.

    The second check needs only strict over-demand of every proper set away
    from the anchor when its bias is infinitesimally increased. Reachability
    in the tight graph gives this property.
    """
    t,e = q.shape
    low = t*k-(e-1)*cap
    require(0 < low <= cap < t and b.shape == (e,e) and b.dtype == np.int64
            and (b.diagonal() == 0).all() and b.min() > -(1 << 58)
            and b.max() < 1 << 58, 'bias table')
    for root in range(e):
        s = q+b[root]
        cutoff = np.partition(s, e-k, axis=1)[:, e-k, None]
        x = s > cutoff
        tied = s == cutoff
        no_choice = (x|tied).sum(1) == k
        x[no_choice] |= tied[no_choice]
        target = np.full(e, cap)
        target[root] = low
        seats = target-x.sum(0)
        rows = np.flatnonzero(~no_choice)
        require((seats >= 0).all(), 'too many mandatory seats')
        # Incremental augmenting paths. Only tied seats are movable.
        owners = [set() for _ in range(e)]
        def push(a, seen):
            for i in np.flatnonzero(tied[a] & ~x[a]):
                if i in seen:
                    continue
                seen.add(i)
                if len(owners[i]) == seats[i]:
                    for r in tuple(owners[i]):
                        if push(r, seen):
                            owners[i].remove(r)
                            x[r,i] = False
                            break
                    else:
                        continue
                owners[i].add(a)
                x[a,i] = True
                return True
            return False
        for a in rows:
            while x[a].sum() < k:
                require(push(a, set()), 'infeasible tie completion')
        require((x.sum(0) == target).all() and (x.sum(1) == k).all()
                and (s[x] >= np.repeat(cutoff.ravel(), k)).all(), 'vertex allocation')
        graph = (tied & x).T @ (tied & ~x)
        reach = np.arange(e) == root
        for _ in range(e):
            advance = reach | (reach @ graph)
            if np.array_equal(advance, reach):
                break
            reach = advance
        require(reach.all(), 'non-maximal support')


def bound(q, f, k, cap, b):
    """b[j,i] is the greatest possible b_i-b_j at cap, separately for each j."""
    t,e = q.shape
    c = np.bincount(f, minlength=e)
    blockers = (q-b[:,f].T > q[np.arange(t),f,None]).sum(1)
    impossible = np.bincount(f[blockers >= k], minlength=e)
    secondary = np.zeros(e, dtype=int)
    for i in range(e):
        # Row i of b makes every rival as strong as possible relative to i.
        high = (q+b[i] >= q[:,i,None]).sum(1)-1
        secondary[i] = ((high < k) & (f != i)).sum()
    baseline = np.minimum(c,cap)
    upper = np.minimum(c-impossible, cap-secondary)
    return dict(floor=int(t-baseline.sum()), blocked=int(impossible.sum()),
                direct=int(np.maximum(0,baseline-(c-impossible)).sum()),
                bound=int((baseline-upper).sum()))


def run(folder, offsets, solve, start=0, stop=44):
    folder.mkdir(exist_ok=True, parents=True)
    for d in offsets:
        results, proofs = [], []
        path = folder/f'vertex_{d}_{start}_{stop}.npz'
        if not solve:
            with np.load(path,allow_pickle=False) as z:
                saved = z['b']
            require(saved.shape == (stop-start,16,8,8), 'certificate coverage')
        for j in range(start,stop):
            with np.load(Path('results/past/price_evidence')/f'match-{j:02d}-4.npz') as z:
                ps, fs = z['p'], z['first']
            require(ps.shape == (16,2880,8) and fs.shape == (16,2880), 'gates')
            for a, (p,f) in enumerate(zip(ps,fs,strict=True)):
                q,_ = dyadic(p)
                require((q[np.arange(2880),f] == q.max(1)).all(), 'mark')
                cap = 720+d
                b = optimize(q,2,cap) if solve else saved[j-start,a]
                witness(q,2,cap,b)
                proofs.append(b)
                stats = bound(q,f,2,cap,b)
                results.append(dict(book=j,batch=a,slack=d,**stats))
            if solve and j % 5 == 0:
                print('checked',d,j,flush=True)
        if solve:
            np.savez_compressed(path, b=np.stack(proofs).reshape(stop-start,16,8,8))
        with path.with_suffix('.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, list(results[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(results)
        m = np.array([r['bound'] for r in results])
        print(d, len(m), int((m>0).sum()), int((m.reshape(-1,16)>0).any(1).sum()),
              float(m.mean()), int(m.min()), int(m.max()),flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--folder',type=Path,required=True)
    ap.add_argument('--slack',type=int,nargs='+',default=[8,36,72])
    ap.add_argument('--solve',action='store_true')
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--stop',type=int,default=44)
    opt = ap.parse_args()
    run(opt.folder, opt.slack, opt.solve, opt.start, opt.stop)
