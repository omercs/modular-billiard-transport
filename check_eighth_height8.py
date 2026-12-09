"""Verify height-eight moments, the original spectral gap, the gate and residual bands."""
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legval2d,legder
from certify_odd_prime import digest,save
from certify_quasimode import outward_decimal
from check_odd_prime import read
from check_eighth_precision_trial import method_bound,TARGET
from check_eighth_richer import coordinate
from eighth_richer_trial import METHODS,PRED,measure,predict
from eighth_height8_trial import OUT,FIT,PROTOCOL
from eighth_precision_residual_bands import as_ball
from certify_quasimode import ctx,arb,polynomial,Moments,qtext
from eighth_richer_trial import endpoints

OLD = Path('results_eighth_precision_trial')
SCREEN = OUT/'screen.json'

def holdout(path):
    data=read(path); state=data['states'][7]
    raw=np.asarray(state['coefficients']).reshape(data['nx'],data['ny'])
    assert all(F(c)==F(*map(int,r)) for c,r in zip(raw.flat,state['coefficient_rationals']))
    assert F(state['mu'])==F(*map(int,state['mu_rational']))
    c=np.pad(raw,((0,5),(0,5)))
    def x(a):return coordinate(a,0,.25,.25)
    def y(a):return coordinate(a,1,35/8,29/8)
    w=x(.5*c-x(c)); w=x(x(w))+y(y(w))-w; w=8*w-y(w); w=8*w-y(w)
    dx2=legder(w,2,scl=4,axis=0);dy2=legder(w,2,scl=8/29,axis=1)
    hx,wx=roots_legendre(79); ht,wt=roots_legendre(167)
    xx=(1+hx[:,None])/4; bottom=np.sqrt(1-xx**2); yy=bottom+(8-bottom)*(1+ht[None,:])/2
    weight=wx[:,None]*wt[None,:]*(8-bottom)/(8*yy**2)
    X,Y=np.broadcast_arrays(4*xx-1,(8*yy-35)/29)
    U=legval2d(X,Y,w); lap=-yy**2*(legval2d(X,Y,dx2)+legval2d(X,Y,dy2)); residual=lap-state['mu']*U
    norm=np.sum(weight*U**2); squared=np.sum(weight*residual**2)/norm
    bias=np.sum(weight*residual*U)/norm
    return dict(norm=float(norm),raw_residual=float(np.sqrt(squared)),rho=float(state['mu']+bias),
                centered_variance=float(np.sum(weight*(residual-bias*U)**2)/norm))


def bands(method,bits,row):
    ctx.prec = bits
    u,residual,_,_ = polynomial(read(FIT),7)
    products = [u*u,u*residual,residual*residual]
    max_i,max_j = (max(v) for v in zip(*(p.degrees() for p in products)))
    recorded = row['checks'][method]['intervals']
    norm = as_ball(recorded['norm'])
    bias = as_ball(recorded['cross'])/norm
    total = as_ball(recorded['variance'])*norm
    previous = [arb(0)]*3
    fractions = {}
    cumulative = arb(0)
    lower = 'arc'
    for upper in ('2','3','4','5','6','13/2','27/4','7','15/2','31/4','8'):
        moments = Moments(qtext(upper),int(max_i),int(max_j),method)
        current = [moments.integrate(p) for p in products]
        n,c,e = [a-b for a,b in zip(current,previous)]
        energy = e-2*bias*c+bias*bias*n
        assert n>0 and energy>0
        cumulative += energy
        fractions[f'{lower} to {upper}'] = list(map(str,endpoints(energy/total)))
        lower,previous = upper,current
    assert cumulative.overlaps(total)
    return fractions


def hull(intervals):
    vals=[tuple(map(F,v)) for v in intervals]
    assert max(v[0] for v in vals)<=min(v[1] for v in vals)
    return list(map(str,(min(v[0] for v in vals),max(v[1] for v in vals))))


def certify():
    data=read(FIT)
    old=read(OLD/'screen.json')
    assert (F(data['Y']),F(data['y_basis_bottom']),data['nx'],data['ny'],len(data['states']))==(8,F(3,4),26,72,8)
    assert digest(PROTOCOL)==data['residual_fit']['protocol_sha256'] and digest('eighth_height8_trial.py')==data['residual_fit']['constructor_sha256']
    forecast=read(PRED)
    assert forecast==predict() and digest(PRED)==old['forecast_sha256']
    checks={}
    for method,bits in METHODS:
        values,mu=measure(data,method,bits)
        checks[method]=dict(bits=bits,intervals=values,bounds=method_bound(values,mu,forecast))
    shared={k:hull(v['intervals'][k] for v in checks.values()) for k in values}
    merged=method_bound(shared,mu,forecast)
    t=max(F(v['squared_leakage_upper']) for v in [merged,*[r['bounds'] for r in checks.values()]])
    raw=max(F(v['residual_upper']) for v in [merged,*[r['bounds'] for r in checks.values()]])
    lo,hi=map(F,merged['rho'])
    gap=F(merged['gap_lower'])
    assert gap>0 and F(forecast['strict_eighth_interval'][0])<mu-raw<=mu+raw<F(forecast['strict_eighth_interval'][1])
    e=F(merged['centered_variance_upper'])/(gap*(1-t))
    eig=[outward_decimal(lo-e,20),outward_decimal(hi+e,20,True)]
    hull([eig,old['eigenvalue_interval']])
    grid=holdout(FIT)
    grid['raw_relative_difference']=abs(grid['raw_residual']/float(raw)-1)
    grid['centered_variance_relative_difference']=abs(grid['centered_variance']/float(F(merged['centered_variance_upper']))-1)
    assert abs(grid['norm']-float(F(shared['norm'][0])))<1e-8 and grid['raw_relative_difference']<.01
    row=dict(state=8,height=8,trial_hash=digest(FIT),protocol_hash=digest(PROTOCOL),source_hash=digest(__file__),
             baseline_screen_hash=digest(OLD/'screen.json'),forecast_hash=digest(PRED),checks=checks,hull=shared,
             combined=merged,squared_leakage_upper=str(t),raw_residual_upper=str(raw),gate=str(TARGET),
             passed=t<=TARGET,eigenvalue_interval=eig,holdout=grid,
             old_over_new_residual=str(F(old['raw_residual_upper'])/raw),
             old_over_new_leakage=str(F(old['squared_leakage_upper'])/t))
    save(SCREEN,row)
    print('Gate',row['passed'],'residual',float(raw),'leakage',float(t),'eigenvalue',eig,flush=True)
    bymethod={m:bands(m,b,row) for m,b in METHODS}
    fractions={k:hull(v[k] for v in bymethod.values()) for k in next(iter(bymethod.values()))}
    assert sum(F(v[0]) for v in fractions.values())<=1<=sum(F(v[1]) for v in fractions.values())
    oldbands=read(OLD/'residual_by_height.json')
    assert oldbands['screen_sha256']==digest(OLD/'screen.json')
    oldvar=read(OLD/'spectral_witness.json')['hull']['variance']
    groups=[('top_quarter',['27/4 to 7'],['31/4 to 8']),
            ('top_half',['13/2 to 27/4','27/4 to 7'],['15/2 to 31/4','31/4 to 8']),
            ('old_top_quarter',['27/4 to 7'],['27/4 to 7']),
            ('old_top_half',['13/2 to 27/4','27/4 to 7'],['13/2 to 27/4','27/4 to 7'])]
    def summarize(data,keys,variance):
        frac=[sum(F(data[k][i]) for k in keys) for i in (0,1)]
        return dict(bands=keys,fraction=list(map(str,frac)),normalized_energy=[str(v*F(w)) for v,w in zip(frac,variance)])
    compared={label:{'Y7':summarize(oldbands['hulls'],a,oldvar),'Y8':summarize(fractions,b,shared['variance'])} for label,a,b in groups}
    save(OUT/'bands.json',dict(screen_hash=digest(SCREEN),base_bands_hash=digest(OLD/'residual_by_height.json'),
         methods=bymethod,hulls=fractions,comparisons=compared))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    certify()
