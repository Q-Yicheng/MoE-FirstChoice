"""Bracket the best retention over shared biases by a feasible cap-score optimum.

Input scores are the same frozen matrices as in the lower-bound checks. The solver
proposes an assignment. Verification needs only that assignment, the scores and
the saved first-choice marks. A nonnegative optimal price is recovered by exact
integer relaxation, independently of the flow solver.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np

from balance import dual, dyadic, require
from check_bounds import SCORES, PROOFS
from tiny import put

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'
CAPS = (728,756,792)


def table(name):
    with (DATA/f'{name}.csv').open(newline='') as src:
        return list(csv.DictReader(src))


def solve(q,k,cap):
    from ortools.graph.python.min_cost_flow import SimpleMinCostFlow
    t,e = q.shape
    solver=SimpleMinCostFlow()
    a=np.repeat(np.arange(t,dtype=np.int32),e)
    i=np.arange(t,t+e,dtype=np.int32)
    gain=(q.max(1,keepdims=True)-q).ravel()
    edges=solver.add_arcs_with_capacity_and_unit_cost(
        a,np.tile(i,t),np.ones(t*e,np.int64),gain)
    solver.add_arcs_with_capacity_and_unit_cost(
        i,np.full(e,t+e,np.int32),np.full(e,cap,np.int64),np.zeros(e,np.int64))
    solver.set_nodes_supplies(np.arange(t,dtype=np.int32),np.full(t,k,np.int64))
    solver.set_node_supply(t+e,-t*k)
    status=solver.solve()
    require(status==solver.OPTIMAL, f'flow solver status {status}')
    return solver.flows(edges).reshape(t,e).astype(bool)


def certify(q,f,x,k,cap):
    t,e=q.shape
    n=x.sum(0)
    require(q.dtype==np.int64 and x.dtype==bool and q.shape==x.shape and
            (x.sum(1)==k).all() and (n<=cap).all(),'cap feasibility')
    require(f.shape==(t,) and ((0<=f)&(f<e)).all() and
            (q.max(1)==q[np.arange(t),f]).all(),'native maximum')
    price=dual(q,x)
    require(price.min()>=0 and (price[n<cap]==0).all(),'cap complementarity')
    w=q-price
    low=np.where(x,w,1<<62).min(1)
    high=np.where(~x,w,-(1<<62)).max(1)
    require((low>=high).all(),'row optimality')
    # Python integer reduction avoids an overflow in the aggregate dual value.
    primal=sum(map(int,q[x]))
    upper=sum(map(int,np.sort(w,axis=1)[:,-k:].ravel()))+cap*sum(map(int,price))
    require(primal==upper,'cap duality')
    floor=int(np.maximum(0,np.bincount(f,minlength=e)-cap).sum())
    missed=int((~x[np.arange(t),f]).sum())
    require(missed>=floor,'floor')
    return dict(floor=floor,missed=missed,upper=missed-floor,saturated=int((n==cap).sum()))


def read_masks(folder):
    with np.load(folder/'cap_score.npz',allow_pickle=False) as z:
        masks=z['masks']
        require(np.array_equal(z['caps'],CAPS) and masks.shape==(704,3,2880)
                and masks.dtype==np.uint8,'cap witness shape')
    return masks


def unpack(row):
    return np.unpackbits(row[:,None],axis=1,bitorder='little').astype(bool)


def run(folder,create):
    if create:
        folder.mkdir(exist_ok=True,parents=True)
        require(not any((folder/n).exists() for n in ('cap_score.npz','brackets.csv')),
                'please use a fresh output directory')
        masks=np.zeros((704,3,2880),np.uint8)
    else:
        masks=read_masks(folder)
    anchor=[r for r in table('tiny') if r['split']=='match']
    lower={h:table(f'trials_{h-720}') for h in CAPS}
    require(len(anchor)==704 and all(len(rows)==704 for rows in lower.values()),'paired panels')
    output=[]
    for j in range(44):
        path=SCORES/f'match-{j:02d}-4.npz'
        digest=sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as z:
            ps,fs=z['p'],z['first']
        require(ps.shape==(16,2880,8) and fs.shape==(16,2880),'shape')
        for t,(p,f) in enumerate(zip(ps,fs,strict=True)):
            q,bits=dyadic(p)
            idx=16*j+t
            a=anchor[idx]
            require((a['source'],int(a['book']),int(a['batch']),int(a['bits']))==
                    (digest,j,t,bits),'source digest')
            for pos,h in enumerate(CAPS):
                row=lower[h][idx]
                if create:
                    x=solve(q,2,h)
                    masks[idx,pos]=np.packbits(x,axis=1,bitorder='little')[:,0]
                x=unpack(masks[idx,pos])
                report=certify(q,f,x,2,h)
                bound=int(row['tightened'])
                require((int(row['book']),int(row['batch']),int(row['slack']),int(row['floor']))==
                        (j,t,h-720,report['floor']),'unaligned lower bound')
                require(report['upper']>=bound>=0,'crossed bounds')
                output.append(dict(book=j,batch=t,cap=h,lower=bound,**report))
        if j%10==9:
            print('Verified cap witnesses',j+1,'books',flush=True)
    if create:
        np.savez_compressed(folder/'cap_score.npz',caps=CAPS,masks=masks)
        put(folder/'brackets.csv',output)
    else:
        expected=table('brackets')
        require([{k:str(v) for k,v in r.items()} for r in output]==expected,'bracket table')
    for h in CAPS:
        pairs=[(r['lower'],r['upper']) for r in output if r['cap']==h]
        lo,hi=np.array(pairs).T
        print(h,'mean bounds',lo.mean(),hi.mean(),'median width',np.median(hi-lo),
              'equal',int((lo==hi).sum()),'upper zero',int((hi==0).sum()),
              'batch 0',pairs[0],flush=True)


if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--solve',action='store_true')
    pa.add_argument('--folder',type=Path,default=PROOFS)
    args=pa.parse_args()
    run(args.folder,args.solve)
