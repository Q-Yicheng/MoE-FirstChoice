"""Balance each recorded matrix separately. Run from the project root."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from balance import analyze, flow, require, degrees, dyadic
from repair import repair

ROOT = Path('results/past')
ENDPOINTS = Path('tables/past_depth.csv')


def read(base, filename):
    meta = json.loads((base/'done.json').read_text())
    path = base/filename
    require(hashlib.sha256(path.read_bytes()).hexdigest() == meta['sha'], 'input digest')
    with np.load(path, allow_pickle=False) as z:
        p = z['p']
    return p, meta['config'], meta['sha']


def inputs():
    for j in range(44):
        p, m, digest = read(ROOT/'depth'/f'{j:02d}', 'native.npz')
        require(m['j'] == j and m['checkpoint'] == '0924' and m['policy'] == 'native'
                and p.shape == (16, 2880, 64), 'native record')
        for l, a in enumerate(p, 1):
            yield '0924-GPU', j, m['doc'], l, a, digest
        for kind in ('0924','0125'):
            a, cfg, digest = read(ROOT/'extra'/kind/f'{j:02d}', 'scores.npz')
            st = cfg['stream']
            require(st['j'] == j and st['doc'] == m['doc'] and cfg['version'] == kind
                    and st['digest'] == m['rows'] and a.shape == (2880, 64), 'CPU record')
            yield kind+'-CPU', j, m['doc'], 1, a, digest


def check_repairs(x, f, qgap):
    y, count = repair(x, f)
    require(count == qgap and (y.sum(0) == x.sum(0)).all(), 'minimum swap distance')
    return count


def replay(p, first, rec, digest):
    """Exactly replay the pre-existing 24-bit grid offsets, cap 400, small ID first."""
    require(rec['matrix_bundle'] == digest and rec['verified'] == '1', 'matrix link')
    q, bits = dyadic(p)
    w = np.array(list(map(int, rec['end'].split())), np.int64)
    require(w.shape == (64,) and 24 <= bits <= 55 and
            int(abs(w).max()) * (1 << (bits-24)) < (1 << 60), 'offset range')
    z = q + (w << (bits-24))
    ids = np.argsort(-z, axis=1, kind='stable')[:, :8]
    x = np.zeros_like(p, dtype=bool)
    x[np.arange(len(p))[:,None], ids] = True
    c,n,u = degrees(x,first)
    require(n.max() == int(rec['peak_end']) <= 400, 'grid endpoint')
    # At a fixed point no overfilled expert needs a downward step.
    gap = int((np.minimum(c,n)-u).sum())
    return dict(peak=int(n.max()), floor=int(np.maximum(0, c-n).sum()),
                lost=int(len(p)-u.sum()), gap=gap, swaps=check_repairs(x,first,gap))


def run(solve, folder, limit=None):
    folder.mkdir(exist_ok=True, parents=True)
    rows, ids, grid = [], [], []
    with ENDPOINTS.open(newline='') as src:
        lookup = {(int(a['j']),int(a['layer'])): a for a in csv.DictReader(src) if a['bits'] == '24'}
    require(len(lookup) == 704, 'offset coverage')
    path = folder/'olmoe.npz'
    if not solve:
        with np.load(path, allow_pickle=False) as z:
            stored = z['ids']
        require(stored.shape == (44*18, 2880, 8) and stored.dtype == np.uint8 and
                (stored[:, :, 1:] > stored[:, :, :-1]).all() and stored.max() < 64, 'ID array')
    for i, (name, j, doc, l, p, digest) in enumerate(inputs()):
        if limit and j >= limit:
            break
        first = p.argmax(1)
        if solve:
            q = np.rint(np.ldexp(p.astype(np.float64), 40)).astype(np.int64)
            x = flow(q, 8, 360)
            ids.append(np.nonzero(x)[1].reshape(2880, 8).astype(np.uint8))
        else:
            x = np.zeros_like(p, dtype=bool)
            x[np.arange(2880)[:, None], stored[i]] = True
        r, _ = analyze(p, first, x, 8, 360)
        count = check_repairs(x,first,r['gap'])
        rows.append(dict(model=name, book=j, doc=doc, layer=l, **r, swaps=count, source=digest))
        if name == '0924-GPU':
            rec = lookup[j,l]
            require(int(rec['doc']) == doc, 'offset doc')
            grid.append(dict(book=j, doc=doc, layer=l, **replay(p,first,rec,digest)))
        if not r['fixed'] or (i+1) % 90 == 0:
            print(i+1, name, j, l, r['unique'], r['fixed'], r['gap'], flush=True)
    if solve:
        np.savez_compressed(path, ids=np.stack(ids))
    with (folder/'olmoe.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    with (folder/'grid.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, list(grid[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(grid)
    g = np.array([r['gap'] for r in grid])
    print('cap 400 at matched loads',len(g),int((g>0).sum()),g.mean(),g.min(),g.max())
    for name in ('0924-GPU','0924-CPU','0125-CPU'):
        part = [r for r in rows if r['model'] == name]
        print(name, len(part), {key:sum(r[key] for r in part)
              for key in ('firstties','unique','fixed','floor','lost','gap')},
              min(r['gap'] for r in part), max(r['gap'] for r in part), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--solve', action='store_true')
    ap.add_argument('--folder', type=Path, required=True)
    ap.add_argument('--limit', type=int)
    opt = ap.parse_args()
    run(opt.solve, opt.folder, opt.limit)
