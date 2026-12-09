"""Preselected state-seven spectral cutoff comparison. All timings use monotonic wall time."""
import argparse
import os
import platform
import sys
from time import perf_counter
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import scipy
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legval2d,legder
from certify_odd_prime import digest,save
from certify_quasimode import ctx,arb,polynomial,Moments,qtext,outward_decimal,flint
from check_odd_prime import read
from polynomial_quasimode import components,quadrature,solve
from eighth_richer_trial import endpoints,METHODS
from check_eighth_richer import coordinate
from check_eighth_height8 import hull

NX,NY=26,72
PROTOCOL=Path('seventh_cutoff_protocol.txt')
PIN='c233548b681a8ab301597bee007d3a8b0b13f84c4745957f9c1e55960e386465'
TABLE=Path('results_eighth_height8/prime5/eight_state_summary.json')
TABLE_PIN='928923b7ca6b8ccae328bd284633e8a0950930e80d393fe8082ed7ab6567d8e9'
OUT=Path('results_seventh_cutoffs')
def construct(output,height):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    data = solve(NX,NY,float(height),8,'svd',1e-11)
    state = data['states'][6]
    
    x,y,w = quadrature(64,160,float(height))
    u,ux,uy,A = components(x,y,NX,NY,float(height))
    del ux,uy
    scale = np.sqrt(w)/y
    u *= scale[:,None]
    A *= scale[:,None]
    A -= state['mu']*u
    values = np.dot(u,np.array(state['coefficients']))
    constraint = np.dot(u.T,values)/np.dot(values,values)
    scales = np.linalg.norm(A,axis=0)
    assert np.min(scales)>0
    A /= scales
    left,s,vt = np.linalg.svd(A,full_matrices=False)
    del left
    keep = s > s[0]*1e-13
    v = vt[keep]
    g = np.dot(v,constraint/scales)/s[keep]
    coeff = np.dot(v.T,g/(np.dot(g,g)*s[keep]))/scales
    attained = float(np.dot(constraint,coeff))
    assert np.isfinite(coeff).all() and abs(attained-1)<1e-8
    sampled = np.linalg.norm(np.dot(A,scales*coeff))/np.linalg.norm(np.dot(u,coeff))
    data['residual_fit'] = dict(protocol_sha256=digest(PROTOCOL),grid=[64,160],
                                 constructor_sha256=digest(__file__),basis_source_sha256=digest('polynomial_quasimode.py'),
                                 seed_ordinal=7,seed_raw_residual=state['floating_residual_bound'],
                                 relative_cutoff=1e-13,retained=int(keep.sum()),constraint=attained,
                                 smallest_relative_singular=float(s[-1]/s[0]))
    data['states'][6] = dict(mu=state['mu'],mu_rational=state['mu_rational'],coefficients=coeff.tolist(),
                              coefficient_rationals=[list(map(str,float(c).as_integer_ratio())) for c in coeff],
                              floating_residual_bound=float(sampled))
    save(output,data)
    print('Frozen',digest(output),'sampled residual',sampled,flush=True)



def holdout(path):
    data=read(path); state=data['states'][6]; cap=float(data['Y'])
    half=(cap-.75)/2; middle=(cap+.75)/2
    raw=np.asarray(state['coefficients']).reshape(data['nx'],data['ny'])
    assert all(F(c)==F(*map(int,r)) for c,r in zip(raw.flat,state['coefficient_rationals']))
    assert F(state['mu'])==F(*map(int,state['mu_rational']))
    c=np.pad(raw,((0,5),(0,5)))
    def x(a):return coordinate(a,0,.25,.25)
    def y(a):return coordinate(a,1,middle,half)
    w=x(.5*c-x(c)); w=x(x(w))+y(y(w))-w; w=cap*w-y(w); w=cap*w-y(w)
    dx2=legder(w,2,scl=4,axis=0);dy2=legder(w,2,scl=1/half,axis=1)
    hx,wx=roots_legendre(79); ht,wt=roots_legendre(167)
    xx=(1+hx[:,None])/4; bottom=np.sqrt(1-xx**2); yy=bottom+(cap-bottom)*(1+ht[None,:])/2
    weight=wx[:,None]*wt[None,:]*(cap-bottom)/(8*yy**2)
    X,Y=np.broadcast_arrays(4*xx-1,(yy-middle)/half)
    U=legval2d(X,Y,w); lap=-yy**2*(legval2d(X,Y,dx2)+legval2d(X,Y,dy2)); residual=lap-state['mu']*U
    norm=np.sum(weight*U**2); squared=np.sum(weight*residual**2)/norm
    bias=np.sum(weight*residual*U)/norm
    return dict(norm=float(norm),raw_residual=float(np.sqrt(squared)),rho=float(state['mu']+bias),
                centered_variance=float(np.sum(weight*(residual-bias*U)**2)/norm))


def moment_run(data,height,method,bits):
    ctx.prec=bits
    u,r,mu,cap=polynomial(data,6)
    assert cap==height
    products=[u*u,u*r,r*r]
    maxi,maxj=map(max,zip(*(p.degrees() for p in products)))
    cuts=['2','3','4','5','6','13/2','27/4','7']
    if height==8:cuts+=['15/2','31/4','8']
    cumulative=[]
    for cut in cuts:
        moments=Moments(qtext(cut),int(maxi),int(maxj),method)
        cumulative.append([moments.integrate(p) for p in products])
    n,c,e=cumulative[-1]
    assert n>0 and e>0
    bias=c/n
    var=e/n-bias*bias
    assert var>0
    vals=dict(norm=n,cross=c,energy=e,rho=arb(mu)+bias,variance=var,raw=(e/n).sqrt())
    prev=[arb(0)]*3
    bands={}
    start='arc'
    for cut,now in zip(cuts,cumulative):
        bn,bc,be=[a-b for a,b in zip(now,prev)]
        absolute=(be-2*bias*bc+bias*bias*bn)/n
        assert absolute>0
        bands[start+' to '+cut]=dict(share=list(map(str,endpoints(absolute/var))),absolute=list(map(str,endpoints(absolute))))
        start,prev=cut,now
    return dict(bits=bits,values={k:list(map(str,endpoints(v))) for k,v in vals.items()},bands=bands)


def upper(values,lower_neighbour,upper_neighbour):
    nlo=F(values['norm'][0])
    ehi=F(values['energy'][1])
    # Independent division of the raw moment bounds, including the centering term.
    cb=[F(c)/F(n) for c in values['cross'] for n in values['norm']]
    bias_sq=0 if min(cb)<=0<=max(cb) else min(x*x for x in cb)
    var=max(ehi/nlo-bias_sq,F(values['variance'][1]))
    gap=min(F(values['rho'][0])-lower_neighbour,upper_neighbour-F(values['rho'][1]))
    assert var>0 and gap>0 and nlo>0
    ctx.prec=1280
    raw=max(endpoints(arb(qtext(ehi/nlo)).sqrt())[1],F(values['raw'][1]))
    return dict(raw=str(raw),variance=str(var),gap=str(gap),leakage=str(var/gap**2))


def verify(path,height):
    assert digest(TABLE)==TABLE_PIN and digest(PROTOCOL)==PIN
    levels=read(TABLE)['eigenvalue_intervals']
    low,high=F(levels[5][1]),F(levels[7][0])
    assert low==F('330.795773306371861') and high==F('404.52917105737745300986')
    data=read(path);meta=data['residual_fit']
    assert meta['constructor_sha256']==digest(__file__) and meta['protocol_sha256']==PIN and meta['seed_ordinal']==7
    assert (data['nx'],data['ny'],F(data['Y']),F(data['y_basis_bottom']))==(NX,NY,height,F(3,4))
    methods={}
    for method,bits in METHODS:
        m=moment_run(data,height,method,bits)
        m['bounds']=upper(m['values'],low,high)
        methods[method]=m
    values={k:hull(m['values'][k] for m in methods.values()) for k in m['values']}
    bounds=upper(values,low,high)
    t=max(F(v['leakage']) for v in [bounds,*[m['bounds'] for m in methods.values()]])
    raw=max(F(v['raw']) for v in [bounds,*[m['bounds'] for m in methods.values()]])
    mu=F(*map(int,data['states'][6]['mu_rational']))
    assert low<mu-raw<=mu+raw<high and t<1
    err=F(bounds['variance'])/(F(bounds['gap'])*(1-t))
    eig=[outward_decimal(F(values['rho'][0])-err,20),outward_decimal(F(values['rho'][1])+err,20,True)]
    hull([eig,levels[6]])
    bands={k:{s:hull(m['bands'][k][s] for m in methods.values()) for s in ('absolute','share')} for k in m['bands']}
    assert sum(F(b['share'][0]) for b in bands.values())<=1<=sum(F(b['share'][1]) for b in bands.values())
    grid=holdout(path)
    grid['relative_raw_difference']=abs(grid['raw_residual']/float(raw)-1)
    assert grid['relative_raw_difference']<.02 and abs(grid['norm']-float(F(values['norm'][0])))<1e-8
    return dict(state=7,height=height,protocol_hash=PIN,candidate_hash=digest(path),source_hash=digest(__file__),
                neighbour_source=TABLE_PIN,lower_neighbour_upper=str(low),upper_neighbour_lower=str(high),
                methods=methods,values=values,bounds=bounds,raw_upper=str(raw),squared_leakage_upper=str(t),
                meets_state8_screen=t<=F('1.02e-14'),bands=bands,holdout=grid,eigenvalue_interval=eig)


def run(out):
    assert digest(PROTOCOL)==PIN and all(os.environ.get(n)=='8' for n in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'))
    for height in (7,8):
        p=out/f'Y{height}'
        start=perf_counter()
        construct(p/'candidate.json',height)
        fitted=perf_counter()
        row=verify(p/'candidate.json',height)
        save(p/'verification.json',row)
        end=perf_counter()
        save(p/'timing.json',dict(height=height,construction_seconds=fitted-start,
             verification_and_bands_seconds=end-fitted,total_seconds=end-start,serial_order=[7,8],
             platform=platform.platform(),python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
             python_flint=flint.__version__,blas_thread_cap=8))
        print('Verified',height,'residual',float(F(row['raw_upper'])),'leakage',float(F(row['squared_leakage_upper'])),flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=OUT)
    args=ap.parse_args()
    run(args.output)
