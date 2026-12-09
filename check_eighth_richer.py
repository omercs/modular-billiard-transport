"""Independent scalar replay and real-grid holdout for three eighth-state trials."""
from fractions import Fraction as F
from math import sqrt

import numpy as np
from numpy.polynomial.legendre import legder, legval2d
from scipy.special import roots_legendre

from check_odd_prime import read
from certify_odd_prime import digest, save
from eighth_richer_trial import OUT, PRED


def coordinate(c, axis, offset, scale):
    """Apply offset+scale*X using X P_n=((n+1)P_(n+1)+n P_(n-1))/(2n+1)."""
    a=np.moveaxis(c,axis,0)
    # Callers reserve enough high zero rows for all these products.
    assert not np.any(a[-1])
    n=np.arange(len(a)-1)[:,None]
    result=offset*a
    result[1:]+=scale*a[:-1]*(n+1)/(2*n+1)
    result[:-1]+=scale*a[1:]*(n+1)/(2*n+3)
    return np.moveaxis(result,0,axis)


def holdout(path):
    data=read(path); state=data['states'][7]
    raw=np.asarray(state['coefficients']).reshape(data['nx'],data['ny'])
    assert all(F(c)==F(*map(int,r)) for c,r in zip(raw.flat,state['coefficient_rationals']))
    assert F(state['mu'])==F(*map(int,state['mu_rational']))
    c=np.pad(raw,((0,5),(0,5)))
    def x(a):return coordinate(a,0,.25,.25)
    def y(a):return coordinate(a,1,31/8,25/8)
    w=x(.5*c-x(c)); w=x(x(w))+y(y(w))-w; w=7*w-y(w); w=7*w-y(w)
    dx2=legder(w,2,scl=4,axis=0);dy2=legder(w,2,scl=8/25,axis=1)
    hx,wx=roots_legendre(79); ht,wt=roots_legendre(167)
    xx=(1+hx[:,None])/4; bottom=np.sqrt(1-xx**2); yy=bottom+(7-bottom)*(1+ht[None,:])/2
    weight=wx[:,None]*wt[None,:]*(7-bottom)/(8*yy**2)
    X,Y=np.broadcast_arrays(4*xx-1,(8*yy-31)/25)
    U=legval2d(X,Y,w); lap=-yy**2*(legval2d(X,Y,dx2)+legval2d(X,Y,dy2)); residual=lap-state['mu']*U
    norm=np.sum(weight*U**2); squared=np.sum(weight*residual**2)/norm
    bias=np.sum(weight*residual*U)/norm
    return dict(norm=float(norm),raw_residual=float(np.sqrt(squared)),rho=float(state['mu']+bias),
                centered_variance=float(np.sum(weight*(residual-bias*U)**2)/norm))


def check(row,forecast):
    assert row['sha256']==digest(row['candidate'])
    vals={k:tuple(map(F,v)) for k,v in row['hull'].items()}
    (nl,nh),(cl,ch),(el,eh)=[vals[k] for k in ('norm','cross','energy')]
    assert 0<nl<=nh and 0<el<=eh
    ratios=[c/n for c in (cl,ch) for n in (nl,nh)]; a,b=min(ratios),max(ratios)
    mu=F(row['mu']); rho_lo,rho_hi=mu+a,mu+b
    smallest_square=0 if a<=0<=b else min(a*a,b*b)
    variance=eh/nl-smallest_square
    gap=min(rho_lo-F(forecast['seventh'][1]),F(forecast['ninth_strict_lower'])-rho_hi)
    t=variance/gap**2; assert 0<t<1
    upper=F(row['residual_upper']); assert upper**2>=eh/nl
    assert F(row['outside_norm_upper'])**2>=F(row['squared_leakage_upper'])
    # Compare separately rounded Fraction-only transfer with saved outward decimals.
    l,h=map(F,row['eigenvalue_interval']);err=variance/(gap*(1-t)); assert l<=rho_lo-err<=rho_hi+err<=h
    recorded=F(row['squared_leakage_upper']); assert abs(t-recorded)<F('1e-35')*t
    grid=holdout(row['candidate']); err=abs(grid['raw_residual']/float(upper)-1)
    assert abs(grid['norm']-float(nl))<1e-9 and err<1e-4
    assert abs(grid['rho']-float(rho_lo))<1e-9 and abs(grid['centered_variance']/float(variance)-1)<2e-4
    return dict(candidate_sha256=row['sha256'],raw_fraction_squared_upper=str(eh/nl),
                fraction_gap_lower=str(gap),fraction_leakage_upper=str(t),grid_orders=[79,167],
                grid=grid,relative_raw_grid_discrepancy=err)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run with assertions enabled')
    ritz=read(OUT/'ritz_comparison.json');fit=read(OUT/'residual_fit_comparison.json');forecast=read(PRED)
    assert ritz['frozen']==fit['frozen'] and ritz['forecast_hash']==fit['forecast_hash']==digest(PRED)
    ans={k:check(v,forecast) for k,v in [('original',ritz['frozen']),('richer_ritz',ritz['richer']),('richer_fit',fit['richer'])]}
    save(OUT/'independent_residual_checks.json',ans)
    for k,v in ans.items(): print(k,v['grid']['raw_residual'],v['relative_raw_grid_discrepancy'])
