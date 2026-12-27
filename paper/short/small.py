"""Independent finite checks of the paper's mathematical statements."""
from collections import defaultdict, deque
from itertools import combinations, product
import numpy as np

from balance import certify, dual, require, slack
from repair import repair
from envelope import bound, greatest, witness


def all_assignments(t,e,k):
    choices = list(combinations(range(e),k))
    ids = np.array(list(product(choices,repeat=t)))
    x = np.zeros((len(ids), t, e), bool)
    np.put_along_axis(x,ids,True,axis=2)
    return x


def floor_and_distance():
    """Distance to *any* first-maximizer by multi-source breadth-first search."""
    checked = supported = 0
    for t,e,k in [(3,3,1), (3,3,2), (3,4,2)]:
        all_x = all_assignments(t,e,k)
        n = all_x.sum(1)
        group = defaultdict(list)
        for idx,degree in enumerate(n):
            group[tuple(degree)].append(idx)
        edges = [[] for _ in all_x]
        for ids in group.values():
            for i,j in combinations(ids,2):
                z = all_x[i] ^ all_x[j]
                if z.sum() == 4:
                    edges[i].append(j)
                    edges[j].append(i)
        for marks in product(range(e), repeat=t):
            f = np.array(marks)
            c = np.bincount(f,minlength=e)
            loss = t-all_x[:,np.arange(t),f].sum(1)
            distance = {}
            for quotas, ids in group.items():
                best = loss[ids].min()
                require(best == np.maximum(c-quotas,0).sum(), 'unrestricted floor')
                todo = deque(i for i in ids if loss[i] == best)
                distance.update({i:0 for i in todo})
                while todo:
                    i = todo.popleft()
                    for j in edges[i]:
                        if j not in distance:
                            distance[j] = distance[i]+1
                            todo.append(j)
            for h in range((t*k+e-1)//e,t+1):
                require(loss[(n<=h).all(1)].min() == np.maximum(c-h,0).sum(), 'cap floor')
            for index,x in enumerate(all_x):
                y,moves = repair(x, f, trace=True)
                floor = np.maximum(c-n[index],0).sum()
                gap = loss[index]-floor
                require(distance[index] <= len(moves) <= gap and
                        t-y[np.arange(t),f].sum() == floor, 'unrestricted repair')
                # A consistent strict order suffices for the lower bound.
                g = np.zeros((e,e),bool)
                for row,i in enumerate(f):
                    if not x[row,i]:
                        g[i,x[row]] = True
                for i in range(e):
                    g |= g[:, i, None] & g[None, i, :]
                if not g.diagonal().any():
                    require(distance[index] == gap, 'swap lower bound')
                    supported += 1
                checked += 1
    print('BFS checks',checked,'with strict order',supported)


def brute_prices():
    """Enumerate every allocation and all optima in each feasible load fiber.
    Compare vertex limits to the extrema of all the fibers, including ties.
    """
    rng = np.random.default_rng(111974)
    tested = tied = 0
    for t,e,k,h,reps in [(5,3,2,4,42),(5,4,2,3,24),(6,3,2,4,24),
                          (6,3,1,2,18),(4,4,3,3,18)]:
        cand = all_assignments(t,e,k)
        cand = cand[(cand.sum(1)<=h).all(1)]
        deg = cand.sum(1)
        groups = defaultdict(list)
        for r, loads in enumerate(deg):
            groups[tuple(loads)].append(r)
        for rep in range(reps):
            q = rng.integers(0,2+rep%6,(t,e))
            f = q.argmax(1)
            score = (q*cand).sum((1,2))
            lost = t-cand[:, np.arange(t), f].sum(1)
            vertices = np.zeros((e,e), np.int64)
            global_max = np.full((e,e), -(1<<60), np.int64)
            best = t
            for loads, idx in groups.items():
                idx = np.array(idx)
                opt = idx[score[idx] == score[idx].max()]
                y = cand[opt[0]]
                price = dual(q,y)
                unique, mask, count = certify(q,y,f,price)
                marks = cand[opt][:,np.arange(t),f]
                u = marks.astype(int) @ np.eye(e,dtype=int)[f]
                require(unique == (len(opt)==1) and mask == (marks == marks[0]).all()
                        and count == (u == u[0]).all(), 'tie certificate')
                for j in range(e):
                    # Independent Floyd-Warshall on all row inequalities.
                    w = np.full((e,e), 1<<56, np.int64)
                    np.fill_diagonal(w,0)
                    for row in range(t):
                        for i in np.flatnonzero(y[row]):
                            for l in np.flatnonzero(~y[row]):
                                w[i,l] = min(w[i,l],q[row,i]-q[row,l])
                    for i in range(e):
                        w = np.minimum(w,w[:,i,None]+w[None,i,:])
                    global_max[j] = np.maximum(global_max[j],w[j])
                    if loads[j] == t*k-(e-1)*h:
                        vertices[j] = greatest(q,y,j)
                best = min(best,lost[opt].min())
                tied += int(len(opt)>1)
                tested += 1
            require(np.array_equal(vertices,global_max), 'relative bias extrema')
            witness(q,k,h,vertices)
            report = bound(q,f,k,h,vertices)
            require(best >= report['floor']+report['bound'], 'slack lower bound')
    print('Load fibers checked',tested,'with ties',tied)


def sharp():
    for k,m in product([2,3,4],[2,3,5]):
        e = k*m
        h = 5
        raw = np.zeros((m*h,e),dtype=int)
        bias = -2*(np.arange(e)//k)
        for g in range(m):
            z = slice(g*h,(g+1)*h)
            raw[z,g*k:(g+1)*k] = 2*m
            raw[z,(g+1)*k if g+1<m else e-1] = 2*m+1
        f = raw.argmax(1)
        x = np.zeros_like(raw,dtype=bool)
        np.put_along_axis(x,np.argsort(raw+bias,axis=1)[:,-k:],True,axis=1)
        c = np.bincount(f,minlength=e)
        u = np.bincount(f[x[np.arange(m*h),f]],minlength=e)
        require((x.sum(0)==h).all() and (c<=h).all() and u.sum()==h
                and slack(c,h,u,0)==(m-1)*h, 'sharpness')
        require(repair(x,f)[1] == m*h-h, 'sharpness repair')
    print('Extremal examples checked')


if __name__=='__main__':
    floor_and_distance()
    brute_prices()
    sharp()
