"""Token-specific tightening of the vertex bounds. Uses only stored inputs."""
import argparse
import ctypes as ct
import csv
from pathlib import Path

import numpy as np

from balance import dyadic, require
from envelope import bound, witness


def kernel(path):
    func = ct.CDLL(str(path.resolve())).pressure
    ptr = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags='C_CONTIGUOUS')
    func.argtypes = [ct.c_int]*3 + [ptr(np.int64)]*2 + [ptr(np.uint8)]*3
    func.restype = ct.c_int
    return func


def reference(q, f, cap, b, a, rounds):
    """Independent full-array implementation for a row, including all ties."""
    i = f[a]
    for other in range(8):
        if i == other:
            continue
        init = q[a,i]-q[a]
        init[other] = b[i,other]
        u = (init[:,None]+b).min(0)
        for _ in range(rounds):
            if u[i] < 0:
                break
            s = q+u
            r = np.sort(s,axis=1)
            # Rival cutoff is third when already in the top two, second otherwise.
            threshold = np.where(s >= r[:,6,None], r[:,5,None], r[:,6,None])-q
            step = np.minimum(u, np.partition(threshold,cap,axis=0)[cap])
            nex = (step[:,None]+b).min(0)
            if np.array_equal(nex,u):
                break
            u = nex
        if u[i] >= 0:
            return False
    return True


def check(func, q, f, cap, b, x, rounds):
    t,e = q.shape
    require(t==2880 and e==8 and 0 < rounds <= 128 and np.abs(b).max() < 1 << 48
            and q.max() < 1 << 48 and 0 <= f.min() <= f.max() < e, 'kernel range')
    f = np.ascontiguousarray(f, dtype=np.uint8)
    require((q[np.arange(t), f] == q.max(1)).all(), 'marks')
    already = (q-b[:,f].T > q[np.arange(t),f,None]).sum(1) >= 2
    # A row served in an actual feasible assignment cannot be impossible.
    skip = x[np.arange(t),f].copy()
    for z in b:
        s = q+z
        skip |= (s >= s[np.arange(t),f,None]).sum(1) <= 2
    require(not (already & skip).any(), 'vertex contradiction')
    ask = np.ascontiguousarray(~(already|skip),dtype=np.uint8)
    failed = np.zeros(t,np.uint8)
    trials = func(t,cap,rounds,np.ascontiguousarray(q),np.ascontiguousarray(b),f,ask,failed)
    require(((failed<=1) & (failed<=ask)).all(), 'output flags')
    impossible = already | failed.astype(bool)
    c = np.bincount(f,minlength=e)
    missing = np.bincount(f[impossible],minlength=e)
    must = np.array([((f != j) & ((q+b[j] >= q[:,j,None]).sum(1) <= 2)).sum()
                     for j in range(e)])
    gain = np.minimum(c,cap)-np.minimum(c-missing,cap-must)
    require((gain>=0).all(), 'negative certificate')
    base = bound(q,f,2,cap,b)
    require(gain.sum()>=base['bound'], 'bound weakened')
    return dict(**base, tested=int(ask.sum()), trials=trials, newly=int(failed.sum()),
                tightened=int(gain.sum())), impossible, ask


def run(folder, lib, d, nbooks, rounds, extra):
    func = kernel(lib)
    book = Path('results/past/price_evidence')
    with np.load(folder/f'vertex_{d}_0_44.npz') as data:
        proof = data['b']
    results, rejected = [], []
    for j in range(nbooks):
        with np.load(book/f'match-{j:02}-4.npz') as data:
            ps, fs, xs = data['p'], data['first'], data['masks'][:,0]
        for a, (p,f,x,b) in enumerate(zip(ps,fs,xs,proof[j],strict=True)):
            q,_ = dyadic(p)
            if extra:
                witness(q,2,720+d,b)
            z, mask, ask = check(func,q,f,720+d,b,x,rounds)
            if extra and ask.any():
                take = np.flatnonzero(ask)
                for r in take[[0,len(take)//2,-1]]:
                    require(reference(q,f,720+d,b,r,rounds) == mask[r], 'independent trial')
            results.append(dict(book=j,batch=a,slack=d,rounds=rounds,**z))
            rejected.append(mask)
        if j % 4 == 0:
            print('book',j,d, 'positive',sum(a['tightened']>0 for a in results),'of',len(results),
                  'trials',sum(a['trials'] for a in results),flush=True)
    name = f'trials_{d}_{nbooks}'
    np.savez_compressed(folder/(name+'.npz'), blocked=np.stack(rejected))
    with (folder/(name+'.csv')).open('w',newline='') as out:
        writer = csv.DictWriter(out,list(results[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    v = np.array([a['tightened'] for a in results])
    print('done',d,len(v),int((v>0).sum()),int((v.reshape(-1,16)>0).any(1).sum()),
          float(v.mean()),int(v.min()),int(v.max()),flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib',type=Path,required=True)
    ap.add_argument('--folder',type=Path,required=True)
    ap.add_argument('--books',type=int,default=44)
    ap.add_argument('--slack',type=int,nargs='+',default=[72,36,8])
    ap.add_argument('--rounds',type=int,default=24)
    ap.add_argument('--extra',action='store_true')
    a = ap.parse_args()
    for d in a.slack:
        run(a.folder,a.lib,d,a.books,a.rounds,a.extra)
