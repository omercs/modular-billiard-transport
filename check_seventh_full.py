"""Check the two seventh-state integrations and certify the prime-2 coefficient."""
import copy
from fractions import Fraction as F
import numpy as np
from numpy.polynomial.legendre import legval2d
from scipy.special import roots_legendre

from certify_quasimode import ctx,arb,qtext,outward_decimal
from certify_isolation import dyadic
from certify_odd_prime import save,digest
from check_odd_prime import coordinates,rational,read,audit_interfaces
from certify_second_state import rayleigh
from maass_experiment import pullback
from seventh_full_prime import geometry,check_cover,CANDIDATE,OUT,SRC
from eighth_trace_witness import OUT as EIGHTH


def independent(patches,records):
    data=read(CANDIDATE)
    state=data['states'][6]
    cf=np.array(state['coefficients']).reshape(data['nx'],data['ny'])
    assert all(F(float(c))==rational(r) for c,r in zip(cf.flat,state['coefficient_rationals']))
    Y=float(data['Y'])
    bot=float(F(data['y_basis_bottom']))
    def trial(z):
        x,y=z.real,z.imag
        return np.where(y<=Y,x*(.5-x)*(x*x+y*y-1)*(Y-y)**2*
                        legval2d(4*x-1,(2*y-Y-bot)/(Y-bot),cf),0.)
    def image(term,z):
        w=2*z if term=='up' else (z+term)/2
        return pullback(w.ravel()).reshape(z.shape)
    rng=np.random.default_rng(20261201072)
    samples={}
    max_map=0.
    for i,t in enumerate(patches):
        l,r=map(lambda s:float(F(s)),t['x'])
        x=rng.uniform(l,r,320)
        y,_=coordinates(t,x,rng.random(len(x)))
        z=x+1j*y
        a,b,c,d=t['matrix']
        fixed=(a*z+b)/(c*z+d)
        w=image(t['term'],z)
        max_map=max(max_map,float(np.max(abs(fixed-w))))
        assert np.all(np.sign(w.real)==t['sign'])
        samples[str(i)]=z
    assert max_map<1e-12
    np.savez(OUT/'holdouts.npz',**samples)
    grids=[]
    for nx,ny in [(59,85),(83,131)]:
        xs,wx=roots_legendre(nx)
        ts,wt=roots_legendre(ny)
        values=[]
        for t in patches:
            l,r=map(lambda s:float(F(s)),t['x'])
            x=l+(xs[:,None]+1)*(r-l)/2
            y,J=coordinates(t,x,(ts[None,:]+1)/2)
            z=x+1j*y
            w=image(t['term'],z)
            val=trial(z)*np.sign(w.real)*trial(abs(w.real)+1j*w.imag)
            values.append(float(np.sum(wx[:,None]*wt[None,:]*(r-l)/4*J/y**2*val)))
        x=(xs[:,None]+1)/4
        g=np.sqrt(1-x*x)
        y=g+(ts[None,:]+1)*(Y-g)/2
        norm=float(np.sum(wx[:,None]*wt[None,:]*(Y-g)/8/y**2*trial(x+1j*y)**2))
        error=max(abs(v-float(sum(iv)/2)) for v,iv in zip(values,records))
        assert error<1e-10 and abs(norm-1)<1e-10
        grids.append(dict(orders=[nx,ny],mass=norm,patches=values,max_patch_discrepancy=error,
                          Q=sum(values)/(np.sqrt(2)*norm)))
    return dict(seed=20261201072,points=sum(len(v) for v in samples.values()),max_map_error=max_map,grids=grids)


def band(ql,qh,t):
    M=F('2.121320343559643')
    assert M*M>F(9,2) and 0<t<1 and -M<ql<=qh<M
    return [outward_decimal((ql-M*t)/(1-t),15),outward_decimal((qh+M*t)/(1-t),15,True)]


def main():
    patches=geometry()
    rejected=0
    def reject(bad):
        nonlocal rejected
        try:
            check_cover(bad)
        except ValueError:
            rejected+=1
        else:
            raise AssertionError('Accepted invalid cover')
    for i in range(len(patches)):
        reject(patches[:i]+patches[i+1:])
    reject(patches+[patches[0]])
    for key,v in [('sign',-1),('high',['1','0','49']),('matrix',[2,1,0,1])]:
        bad=copy.deepcopy(patches)
        bad[0][key]=v
        reject(bad)
    exps=[]
    intervals=[]
    ts=[]
    ts_new=[]
    methods=[]
    eighth=read(EIGHTH/'witness.json')
    assert eighth['counted_from']==digest(EIGHTH/'prediction.json')
    for order in ('x','t'):
        folder=OUT/order
        result=read(folder/'expectation.json')
        config=read(folder/'config.json')
        assert digest(folder/'config.json')==result['config'] and config['patches']==patches
        assert config['candidate']==digest(CANDIDATE) and all(digest(s)==h for s,h in config['sources'].items())
        exps.append(tuple(map(rational,result['expectation'])))
        ts.append(rational(result['projection_upper']))
        iv=[]
        for i,h in enumerate(result['patch_hashes']):
            path=folder/f'patch_{i}.json'
            assert digest(path)==h
            rec=read(path)
            assert rec['patch']==patches[i] and rec['order']==order
            iv.append((rational(rec['lower']),rational(rec['upper'])))
        assert len(iv)==9
        intervals.append(iv)
        for i,j in [(0,5),(1,8),(3,7)]:
            assert max(iv[k][0] for k in [i,j])<=min(iv[k][1] for k in [i,j])
        ctx.prec=1024
        method=result['moment_method']
        rho,variance=rayleigh(CANDIDATE,6,method)
        gap=min((rho-arb(qtext(read(SRC/'state_6.json')['lambda_interval'][1]))).lower(),
                (arb(qtext(eighth['lambda_interval'][0]))-rho).lower())
        assert gap>0 and variance>0
        t=variance/gap**2
        ts_new.append(rational(dyadic(t.upper())))
        methods.append(dict(method=method,variance=variance.str(42),rho=rho.str(42),gap=gap.str(42),
                            projection_upper=dyadic(t.upper())))
    for a,b in zip(*intervals):
        assert max(a[0],b[0])<=min(a[1],b[1])
    assert max(e[0] for e in exps)<=min(e[1] for e in exps)
    ql=min(e[0] for e in exps)
    qh=max(e[1] for e in exps)
    corroboration=independent(patches,intervals[0])
    assert all(abs(g['Q']-float((ql+qh)/2))<1e-10 for g in corroboration['grids'])
    conservative=band(ql,qh,max(ts))
    final=band(ql,qh,max(ts_new))
    prior=read(SRC/'state_7.json')['signature'][0]
    l,h=map(F,final)
    cl,ch=map(F,conservative)
    pl,ph=map(F,prior)
    assert pl<cl<l<h<ch<ph
    old_fourier=read(SRC/'signature_holdout.json')['seventh_fourier']['coefficient_estimates'][0]
    # This prior floating result is a holdout, read only after the bounds are set.
    report=dict(state=7,prime=2,prior_local=prior,original_gap_whole_domain=conservative,
                coefficient_interval=final,width=str(h-l),improvement=float((ph-pl)/(h-l)),
                Q_exact=list(map(str,(ql,qh))),Q_width=float(qh-ql),Q_mid_display=float((ql+qh)/2),
                old_projection_squared=float(max(ts)),new_projection_squared=float(max(ts_new)),
                recomputed_moments=methods,eighth_witness_hash=digest(EIGHTH/'witness.json'),
                reciprocal_patch_checks=3,interface_segments=audit_interfaces(patches),invalid_covers_rejected=rejected,
                cross_order_patch_overlaps=9,holdout=corroboration,old_fourier=old_fourier,
                old_fourier_inside=l<=F(old_fourier)<=h)
    save(OUT/'certificate.json',report)
    print({k:report[k] for k in ['coefficient_interval','improvement','Q_width','original_gap_whole_domain','Q_mid_display','old_fourier_inside']})


if __name__=='__main__':
    main()
