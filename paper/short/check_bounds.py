"""Replay every claimed exclusion without C++, a flow solver, or floating tolerances."""
import csv
from pathlib import Path
import numpy as np

from balance import dyadic, require
from envelope import witness
from pressure import reference

HERE = Path(__file__).resolve().parent
PROOFS = Path('results/short')
SCORES = Path('results/past/price_evidence')


def confirm(q, f, cap, offsets, blocked, report):
    witness(q,2,cap,offsets)
    # An independent calculation of both terms in the bound, expert by expert.
    must = np.zeros(8, dtype=int)
    direct = np.zeros(len(f), dtype=bool)
    for i in range(8):
        competitors = [j for j in range(8) if j != i]
        other_hi = q[:,competitors] + offsets[i,competitors]
        other_lo = q[:,competitors] - offsets[competitors,i]
        must[i] = np.count_nonzero((f != i) & ((other_hi >= q[:,i,None]).sum(1)<2))
        direct |= (f == i) & ((other_lo > q[:,i,None]).sum(1)>=2)
    require((~direct | blocked).all(), 'direct rejection missing')
    require(int(report['rounds'])==24, 'iteration budget')
    new = np.flatnonzero(blocked & ~direct)
    require(len(new) == int(report['newly']), 'additional exclusions')
    for a in new:
        require(reference(q,f,cap,offsets,a,24), f'failed check at row {a}')
    c = np.bincount(f,minlength=8)
    d = int((c-cap).clip(min=0).sum())
    require(int(report['floor']) == d and int(report['blocked']) == int(direct.sum()), 'floor')
    for mask,key in [(direct,'bound'),(blocked,'tightened')]:
        unable = np.bincount(f[mask],minlength=8)
        # At each expert, loss >= max(denied outright, denied due to required secondary seats).
        raw = int(np.maximum(unable,c+must-cap).sum())
        require(raw-d == int(report[key]), 'reported lower bound')
    return len(new)


def check(offset):
    with np.load(PROOFS/f'vertex_{offset}_0_44.npz',allow_pickle=False) as z:
        b = z['b']
    with np.load(PROOFS/f'trials_{offset}_44.npz',allow_pickle=False) as z:
        excluded = z['blocked']
    require(excluded.shape==(704,2880) and excluded.dtype==bool and b.shape==(44,16,8,8), 'size')
    with (HERE/'data'/f'trials_{offset}.csv').open(newline='') as src:
        report = list(csv.DictReader(src))
    require(len(report)==704,'coverage')
    total=0
    for j in range(44):
        with np.load(SCORES/f'match-{j:02d}-4.npz',allow_pickle=False) as z:
            ps, fs = z['p'], z['first']
        for t in range(16):
            r=report[16*j+t]
            require((int(r['book']),int(r['batch']),int(r['slack']))==(j,t,offset), 'unaligned')
            q,_=dyadic(ps[t])
            f=fs[t]
            require((q[np.arange(len(f)), f]==q.max(1)).all(), 'marks')
            total+=confirm(q,f,720+offset,b[j,t],excluded[16*j+t],r)
        if j % 8 == 7:
            print(offset, 'books', j+1, 'replayed',total,flush=True)
    print('Verified',offset,'positive',sum(int(r['tightened'])>0 for r in report),
          'additional exclusions',total,flush=True)


if __name__=='__main__':
    for d in [8,36,72]:
        check(d)
