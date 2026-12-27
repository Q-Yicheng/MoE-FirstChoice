"""Offline paper checks. Run from the project root with Python 3.11 and NumPy."""
import argparse
import csv
from pathlib import Path
import shutil
import tempfile
import numpy as np

from balance import analyze, dyadic, require
from check_bounds import check, confirm
from repair import repair_ids
import small
import tiny
import olmoe
import bracket

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'


def table(name):
    with (DATA/f'{name}.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def example():
    with np.load(DATA/'example.npz',allow_pickle=False) as z:
        p,f,x,b,denied = z['p'],z['first'],z['x'],z['b'],z['denied']
        deep,ids = z['deep'],z['ids']
    tiny_report,_ = analyze(p,f,x,2,720)
    original = np.nonzero(x)[1].reshape(len(f),2)
    y,moves = repair_ids(original,f,8,trace=True)
    require((tiny_report['floor'],tiny_report['lost'],tiny_report['gap'])==(131,210,79),
            'TinyMoE example')
    require(tiny_report['unique']==1 and len(moves)==79 and
            np.all(np.bincount(y.ravel(),minlength=8)==720)
            and (y[:,0]!=y[:,1]).all() and (~(y==f[:,None]).any(1)).sum()==131, 'swaps')
    require(moves[0]==(2714,2858,0,2),'first swap')
    z=original.copy()
    for rank,(a,r,i,j) in enumerate(moves,1):
        z[a,z[a]==j]=i
        z[r,z[r]==i]=j
        require((~(z==f[:,None]).any(1)).sum()==210-rank,'prefix budget')
    require(np.array_equal(z,y),'swap replay')
    change=float(p[2714,0])-float(p[2714,2])+float(p[2858,2])-float(p[2858,0])
    require(round(change,5)==-.10148,'swap cost')
    print('TinyMoE L4, batch 0. Shared bias 210 misses, minimum 131, exactly 79 swaps.')
    row = table('trials_72')[0]
    require(int(row['tightened'])==5,'expected cap certificate')
    confirm(dyadic(p)[0],f,792,b,denied,row)
    masks=bracket.read_masks(bracket.PROOFS)
    q=dyadic(p)[0]
    for position,h in enumerate(bracket.CAPS):
        report=bracket.certify(q,f,bracket.unpack(masks[0,position]),2,h)
        entry=table('brackets')[position]
        require(int(entry['cap'])==h and all(int(entry[key])==v for key,v in report.items()),
                'example upper bound')
    require(report['upper']==81 and report['floor']==59,'example bracket')
    print('At cap 792 the best excess lies in [5, 81] beyond the floor of 59.')
    x = np.zeros_like(deep,dtype=bool)
    x[np.arange(len(deep))[:,None],ids] = True
    report,_ = analyze(deep,deep.argmax(1),x,8,360)
    require(report['fixed'] and report['floor']==0 and report['gap']==53,'OLMoE example')
    require(olmoe.check_repairs(x,deep.argmax(1),53)==53,'OLMoE recovery')
    print('OLMoE L1, batch 0. All first choices fit, exact balance via a bias misses 53.')


def compare(folder,name):
    expected = table(name)
    with (folder/f'{name}.csv').open(newline='') as f:
        actual = list(csv.DictReader(f))
    require(len(actual)==len(expected),name+' row count')
    for x,y in zip(actual,expected,strict=True):
        require(x.keys()==y.keys(),name+' fields')
        for col,val in x.items():
            if val!=y[col]:
                require(abs(float(val)-float(y[col]))<1e-12,f'{name} mismatch {col}')
    print('Matched',name,len(expected),'rows')


def portable_tables():
    """Recompute every paired book interval and check the three bound panels."""
    rows=table('quality')
    require(len(rows)==1216,'NLL table size')
    for r in rows:
        for col in r:
            if col not in ('split','source_quality'):
                r[col]=float(r[col])
        require(abs(r['diff']-(r['nll_s']-r['nll_r']))<1e-10,'paired objective')
        parts=('only_r','only_s','other','same')
        require(sum(r['n_'+k] for k in parts)==2880 and
                abs(sum(r['diff_'+k] for k in parts)-r['diff'])<1e-10,'decomposition')
    with tempfile.TemporaryDirectory(prefix='moe-table-') as tmp:
        folder=Path(tmp)
        tiny.summarize(rows,folder)
        compare(folder,'quality_summary')
    intervals=table('brackets')
    require(len(intervals)==2112,'bracket size')
    for pos,h in enumerate(bracket.CAPS):
        trial=table(f'trials_{h-720}')
        for a,b in zip(intervals[pos::3],trial,strict=True):
            require((a['book'],a['batch'],a['lower'],a['floor'])==
                    (b['book'],b['batch'],b['tightened'],b['floor']) and
                    int(a['cap'])==h and int(a['upper'])==int(a['missed'])-int(a['floor'])
                    and 0<=int(a['lower'])<=int(a['upper']),'interval')
    print('Matched all 2,112 pairs of lower and upper bounds in the portable tables.')


def counts():
    # Use a private workspace so the verification never changes a saved solution.
    with tempfile.TemporaryDirectory(prefix='moe-counts-') as tmp:
        folder=Path(tmp)
        shutil.copyfile('results/short/olmoe.npz', folder/'olmoe.npz')
        tiny.run(folder)
        olmoe.run(False,folder)
        for name in ('tiny','quality','quality_summary','olmoe','grid'):
            compare(folder,name)


def run(mode):
    if mode in ('quick','all'):
        example()
        portable_tables()
        small.floor_and_distance()
        small.brute_prices()
        small.sharp()
    if mode in ('counts','all'):
        counts()
    if mode in ('bounds','all'):
        for d in (8,36,72):
            check(d)
        bracket.run(bracket.PROOFS,False)


if __name__=='__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('mode',nargs='?',default='quick',choices=['quick','counts','bounds','all'])
    run(pa.parse_args().mode)
