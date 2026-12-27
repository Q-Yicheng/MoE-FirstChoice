"""Recompute paper statistics from frozen TinyMoE arrays. No model or solver."""
import argparse
import csv
import hashlib
import numpy as np
from pathlib import Path

from balance import analyze, degrees, dual, dyadic, require
from repair import repair

N = 2880
ROW = np.arange(N)
DATA = Path('results/past')
SEED = 27122308


def put(path, records):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def dense(ids):
    x = np.zeros((N, 8), dtype=bool)
    x[ROW[:, None], ids] = True
    require((x.sum(1) == 2).all(), 'two distinct experts')
    return x


def quality(path, p, f, x, gap):
    with np.load(path, allow_pickle=False) as z:
        native, score, retain = map(dense, z['ids'])
        loss0, ls, lr = z['loss'].astype(np.float64).reshape(3, N)
        acc = z['correct'].reshape(3, N).astype(np.float64).mean(1)
        load = z['counts']
    require(np.isfinite([loss0, ls, lr]).all() and (retain.sum(0) == 720).all() and
            np.array_equal(score, x) and (native[ROW,f]).all() and
            np.array_equal(load[:,3], [a.sum(0) for a in (native,score,retain)]), 'quality link')
    require((np.where(native, p, 2).min(1) >= np.where(~native, p, -1).max(1)).all(), 'native gate')
    q, _ = dyadic(p)
    b = int(q.sum())+1
    require(b*16 < 1 << 61, 'lexicographic range')
    q[ROW,f] += b
    dual(q, retain)
    c, n, u = degrees(retain, f)
    require(np.array_equal(u, np.minimum(c,n)), 'retention optimality')
    diff = ls-lr
    same = (score == retain).all(1)
    a, b = score[ROW,f], retain[ROW,f]
    groups = {'only_r':b & ~a, 'only_s':a & ~b, 'other':~same & (a == b), 'same':same}
    require((sum(groups.values()) == 1).all() and b.sum()-a.sum() == gap, 'partition')
    p = p.astype(np.float64)
    parts = dict(nll_n=loss0.mean(), nll_s=ls.mean(), nll_r=lr.mean(), diff=diff.mean(),
                 last=diff[95::96].mean(), early=diff.reshape(30,96)[:,:48].mean(),
                 late=diff.reshape(30,96)[:,48:].mean(), acc_s_r=acc[1]-acc[2],
                 changed_s=(score != native).any(1).mean(), changed_r=(retain != native).any(1).mean(),
                 mass_s=(p[native].sum()-p[score].sum())/N, mass_r=(p[native].sum()-p[retain].sum())/N,
                 peak_n=load[0].max(), peak_s=load[1].max(), peak_r=load[2].max())
    for key, mask in groups.items():
        parts['n_'+key] = int(mask.sum())
        parts['diff_'+key] = diff[mask].sum()/N
    require(abs(sum(parts['diff_'+k] for k in groups)-diff.mean()) < 1e-13, 'conservation')
    return dict(**parts, source_quality=hashlib.sha256(path.read_bytes()).hexdigest())


def summarize(quality_rows, folder):
    stats = []
    for split, count in [('books',32), ('match',44)]:
        p = [r for r in quality_rows if r['split'] == split]
        require(len(p) == count*16, 'books')
        use = np.array([r['unique'] for r in p], bool).reshape(count,16)
        idx = np.random.Generator(np.random.PCG64(SEED)).integers(0,count,(20000,count))
        for k in ('nll_n','nll_s','nll_r','penalty_s','penalty_r','diff','restricted',
                  'last','early','late','acc_s_r','changed_s','changed_r','mass_s','mass_r',
                  'peak_n','peak_s','peak_r','n_only_r','n_only_s','n_other','n_same',
                  'diff_only_r','diff_only_s','diff_other','diff_same'):
            def value(r):
                if k.startswith('penalty_'):
                    return r['nll_'+k[-1]]-r['nll_n']
                return r['diff' if k == 'restricted' else k]
            a = np.array([value(r) for r in p], dtype=float).reshape(count,16)
            means = a.mean(1, where=use) if k == 'restricted' else a.mean(1)
            lo, lower, hi = np.quantile(means[idx].mean(1), [.025,.05,.975])
            stats.append(dict(split=split, metric=k, point=means.mean(), lo=lo, lower=lower, hi=hi,
                              positive=int((means > 0).sum())))
            if split == 'match' and k in ('diff','last','diff_only_r','diff_only_s','diff_other','diff_same'):
                print(k, np.round(np.array([means.mean(),lo,hi])*1e6,3))
    put(folder/'quality_summary.csv', stats)


def run(folder):
    folder.mkdir(exist_ok=True, parents=True)
    rows, readouts = [], []
    for split, layer, count in [('books',1,32), ('books',4,32), ('match',4,44)]:
        panel = []
        for j in range(count):
            path = DATA/'price_evidence'/f'{split}-{j:02d}-{layer}.npz'
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as z:
                ps, fs, masks = z['p'], z['first'], z['masks'][:,0]
            require(ps.shape == (16,N,8) and fs.shape == (16,N), 'batch shape')
            for t, (p, f, x) in enumerate(zip(ps,fs,masks,strict=True)):
                r, _ = analyze(p, f, x, 2, 720)
                _, steps = repair(x, f)
                require(steps == r['gap'], 'minimum swaps')
                key = dict(split=split, book=j, batch=t, layer=layer)
                panel.append(dict(**key, **r, swaps=steps, source=digest))
                if layer == 4:
                    src = DATA/'anchor_quality'/split/f'{j:02d}'/f'{t:02d}'/'result.npz'
                    parts = quality(src,p,f,x,r['gap'])
                    readouts.append(dict(**key, unique=r['unique'], **parts))
        rows.extend(panel)
        print(split, layer, len(panel), {k:sum(r[k] for r in panel) for k in
              ('firstties','unique','fixed','floor','lost','gap')}, flush=True)
    put(folder/'tiny.csv', rows)
    put(folder/'quality.csv', readouts)
    summarize(readouts, folder)


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('--folder', type=Path, required=True)
    run(pa.parse_args().folder)
