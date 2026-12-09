"""Blind fit and holdout stages. Run in a clean directory with just these research sources."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.optimize import minimize_scalar
import flint
from flint import arb,ctx
from maass_experiment import Collocation
import fourier_precision_kernel as direct

WINDOW=('404.01','407.54')
SOURCES=['eighth_fourier_precision.py','fourier_precision_kernel.py','maass_experiment.py','eighth_fourier_precision_protocol.txt']


def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def read(path):return json.loads(path.read_bytes())


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def num(v):return str(Decimal.from_float(float(v)))


def fp_point(model,r):
    f=model.fit(r); c=f['coefficients']; assert f['rank']==len(c)-1
    row=dict(r=num(r),level=num(.25+r*r),a2=num(c[1]),score=num(f['score']),coefficients=list(map(num,c)),
             scaled_condition=float(f['condition']),rank=f['rank'])
    return row,f['residual']*(f['score']/np.linalg.norm(f['residual']))


def refine(model,r,base):
    steps=[];history=[];h=1e-6
    for i in range(4):
        row,res=fp_point(model,r);history.append(row)
        if i==3:break
        deriv=(fp_point(model,r+h)[1]-fp_point(model,r-h)[1])/(2*h)
        delta=-np.dot(res,deriv)/np.dot(deriv,deriv);steps.append(num(delta));r=float(r+delta)
        assert float(WINDOW[0])<.25+r*r<float(WINDOW[1])
    return dict(**base,estimate=history[-1],fixed_seed=history[0],step_delta_r=steps,
                iterations=[{k:v for k,v in s.items() if k!='coefficients'} for s in history])


def double_runs():
    rows=[];model=Collocation(n=32,q=55,heights=(.23,.30),order=192,offset=.39)
    lo,hi=[float(np.sqrt(float(v)-.25)) for v in WINDOW]
    for tol in (1e-8,1e-11,1e-14):
        r=(lo+hi)/2;passes=[]
        for width in ((hi-lo)/2,1e-5):
            opt=minimize_scalar(lambda off:model.fit(r+off)['score'],bounds=(-width,width),method='bounded',options={'xatol':tol})
            assert opt.success;r+=float(opt.x); assert lo<r<hi
            p=fp_point(model,r)[0];passes.append(dict(evaluations=int(opt.nfev),r=p['r'],level=p['level'],a2=p['a2'],score=p['score']))
        rows.append(dict(id=f'bounded_{tol:.0e}',path='bounded',bits=53,n=32,order=192,heights=['0.23','0.30'],
                         tolerance=tol,passes=passes,estimate=fp_point(model,r)[0]))
    seed=r
    for n in (24,32,40,48):
        settings=[(192,(.23,.30))]
        if n in (32,48):settings+=[(96,(.23,.30)),(320,(.23,.30)),(192,(.19,.26)),(192,(.27,.34))]
        for order,heights in settings:
            cfg=Collocation(n=n,q=55,heights=heights,order=order,offset=.39)
            label=f'contour_{n}_{order}_{int(round(100*heights[0]))}'
            rows.append(refine(cfg,seed,dict(id=label,path='contour',bits=53,n=n,order=order,heights=list(map(str,heights)))))
    return rows


def held_points():
    rng=np.random.default_rng(202612010803);u=rng.integers(1,10**6,(48,2))
    return [(F('.015')+F(47,100)*F(int(a),10**6),F('.27')+F(1,2)*F(int(b),10**6)) for a,b in u]


def held_group(rows):
    ctx.prec=160;pts=held_points();n=rows[0]['n'];base=direct.Basis(pts,n,160);image=direct.Basis(list(map(direct.reduced,pts)),n,160)
    measures={}
    for row in rows:
        label=row['id'];est=row['estimate'];measures[label]=dict(relative_error=direct.score_saved(base,image,est))
        if label=='direct_160_48':
            measures[label].update(r_plus_1e_3=direct.score_saved(base,image,est,shift_r='.001'),
                                   a2_plus_1e_6=direct.score_saved(base,image,est,shift_a2='.000001'))
    return measures


def high(args):return direct.high_case(*args)


def run(out,workers):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'seal.json').exists():raise FileExistsError('Use a fresh output directory for a blind rerun')
    sources={p:digest(p) for p in SOURCES}
    rows=double_runs();save(out/'contour.json',rows);print('Frozen bounded searches and contour fits',len(rows),flush=True)
    seed=next(r['estimate']['r'] for r in rows if r['id']=='bounded_1e-14')
    cases=[(n,bits,seed) for n in (24,32,40,48) for bits in ((53,96,160) if n in (32,48) else (160,))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rich=list(pool.map(high,cases))
    save(out/'direct.json',rich);print('Frozen direct Bessel fits',len(rich),flush=True)
    rows+=rich;ctx.prec=160;cross={}
    for n,other in [(32,48),(48,32)]:
        model=direct.Fit(n,160)
        remote=next(x['estimate']['r'] for x in rich if x['id']==f'direct_160_{other}')
        r=arb(next(x['estimate']['r'] for x in rich if x['id']==f'direct_160_{n}')).mid()
        h=arb('1e-6').mid();left=direct.point(model,(r-h).mid())[0];right=direct.point(model,(r+h).mid())[0]
        slope=(arb(right['a2'])-arb(left['a2']))/(2*h)
        cross[str(n)]=dict(at_other_optimized_r=direct.point(model,arb(remote).mid())[0],da2_dr=direct.dec(slope),
                           derivative_inputs=[{'r':v['r'],'a2':v['a2']} for v in (left,right)])
    save(out/'crossfits.json',cross)
    pts=held_points();train=set(direct.training());assert not train.intersection(pts) and len(set(pts))==48
    with ProcessPoolExecutor(max_workers=workers) as pool:
        groups=pool.map(held_group,([r for r in rows if r['n']==n] for n in (24,32,40,48)))
        scores={k:v for g in groups for k,v in g.items()}
    assert scores.keys()=={r['id'] for r in rows}
    save(out/'holdouts.json',dict(seed=202612010803,points=[[str(x),str(y)] for x,y in pts],scores=scores))
    files=['contour.json','direct.json','crossfits.json','holdouts.json']
    save(out/'seal.json',dict(window=WINDOW,sources=sources,files={p:digest(out/p) for p in files},
         numerical_versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,flint=flint.__version__),
         primary='direct_160_48',number_of_fits=len(rows)))
    print('Blind holdouts and predictions sealed',digest(out/'seal.json'),flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args();run(args.output,args.workers)
