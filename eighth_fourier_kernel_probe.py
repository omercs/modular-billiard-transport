"""Post-unblinding mechanism test. Replace one component at a time in the original solver."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/'.cert-deps'))
from flint import acb,arb,ctx
import mpmath as mp
import numpy as np
import maass_experiment as original
from eighth_fourier_precision import digest, num, read, refine, save
import fourier_precision_kernel as direct

OUT=Path('results_eighth_fourier_precision')


@lru_cache(None)
def accurate_rule(order):
    with ctx.workprec(160):
        rows=[arb.legendre_p_root(order,i,weight=True) for i in reversed(range(order))]
    return tuple(np.array([float(v.mid()) for v in col]) for col in zip(*rows))


def direct_array(xs,r):
    unique,ix=np.unique(xs,return_inverse=True); vals=[]
    for x in unique:
        for bits in (160,288,480):
            with ctx.workprec(bits):
                z=acb(float(x)).bessel_k(acb(0,float(r))); v=z.real*(arb.pi()*float(r)/2).exp()
                if z.imag.contains(0) and v.rel_accuracy_bits()>60: break
        else:raise ArithmeticError('Unresolved K evaluation')
        vals.append(float(v.mid()))
    return np.array(vals)[ix].reshape(xs.shape)


class DirectK:
    def __init__(self,x,order):self.x=x
    def __call__(self,r):return direct_array(self.x,r)


def mpmath_wave_check(nominal,points):
    # Independent special function, summation and modular reduction on eight
    # unseen points. This checks the magnitude of the very small residual.
    pts=[tuple(map(F,p)) for p in points[:8]]
    with mp.workdps(65):
        def q(x):return mp.mpf(x.numerator)/x.denominator
        r=mp.mpf(nominal['r']);coef=list(map(mp.mpf,nominal['coefficients']))
        def value(z):
            return mp.sqrt(z.imag)*mp.fsum(a*mp.sinpi(2*k*z.real)*mp.besselk(mp.j*r,2*mp.pi*k*z.imag).real
                                           for k,a in enumerate(coef,1))
        left=[];right=[]
        for x,y in pts:
            z=mp.mpc(q(x),q(y));w=z
            for _ in range(80):
                w-=mp.floor(w.real+mp.mpf('0.5'))
                if abs(w)>=1:break
                w=-1/w
            else:raise ArithmeticError('Independent holdout reduction failed')
            left.append(value(z));right.append(value(w))
        check=mp.sqrt(2*sum((a-b)**2 for a,b in zip(left,right))/sum(a*a+b*b for a,b in zip(left,right)))
        with ctx.workprec(160):
            flint_score=direct.score_saved(direct.Basis(pts,48,160),direct.Basis(list(map(direct.reduced,pts)),48,160),nominal)
        error=abs(check-mp.mpf(flint_score)); assert error<mp.mpf('1e-38')
        return dict(points='first eight of the frozen 48',mpmath_digits=65,mpmath_score=mp.nstr(check,50),
                    flint_score=flint_score,absolute_difference=mp.nstr(error,12))


def probe():
    seal=read(OUT/'seal.json'); assert all(digest(OUT/name)==h for name,h in seal['files'].items())
    data=read(OUT/'contour.json');seed=float(next(x['estimate']['r'] for x in data if x['id']=='bounded_1e-14'))
    original_rule=original.roots_legendre
    standard=original_rule(192);accurate=accurate_rule(192)
    def test_rule(component):
        return lambda n: (accurate[0] if component in ('nodes','both') else standard[0],
                          accurate[1] if component in ('weights','both') else standard[1])
    args=np.array([2*np.pi*h*k for h in (.23,.30,1.0) for k in (1,2,3,8,16,32,48)])
    expected=direct_array(args,seed)
    with mp.workdps(55):
        independent=np.array([float(mp.re(mp.besselk(mp.j*mp.mpf(seed),mp.mpf(float(x))))*mp.exp(mp.pi*mp.mpf(seed)/2)) for x in args])
    assert np.array_equal(expected,independent)
    measurements={}
    for change in ['unchanged','nodes','weights','both','direct_K']:
        create_rule=original_rule if change in ('unchanged','direct_K') else test_rule(change)
        kclass=DirectK if change=='direct_K' else original.KQuadrature
        with patch.object(original,'KQuadrature',kclass),patch.object(original,'roots_legendre',create_rule):
            probe_vals=kclass(args,192)(seed); fits={}
            for n in [32,48]:
                model=original.Collocation(n=n,q=55,heights=(.23,.30),order=192,offset=.39)
                fits[str(n)]=refine(model,seed,dict(component=change))
                if change=='unchanged':
                    sealed=next(v for v in data if v['id']==f'contour_{n}_192_23');assert fits[str(n)]['estimate']==sealed['estimate']
        measurements[change]=dict(kernel_outputs=list(map(num,probe_vals)),max_abs_kernel_difference=float(np.max(abs(probe_vals-expected))),fits=fits)
    record=dict(stage='prescribed mechanism tests after scoring the blind fits',blind_seal=digest(OUT/'seal.json'),
                probe_source=digest(__file__),seed=num(seed),points=list(map(num,args)),kernel_reference=list(map(num,expected)),
                mpmath_digits=55,mpmath_matched_21_rounded_values=True,order=192,
                max_node_change=float(np.max(abs(standard[0]-accurate[0]))),max_weight_change=float(np.max(abs(standard[1]-accurate[1]))),
                outcomes=measurements)
    scores=read(OUT/'comparison.json');target=scores['target_intervals']
    record['comparison_source']=digest(OUT/'comparison.json')
    for outcome in measurements.values():
        for row in outcome['fits'].values():
            row['distance_to_interval']={key:str(max(F(0),F(l)-F(row['estimate'][key]),F(row['estimate'][key])-F(h)))
                                         for key,(l,h) in target.items()}
    nominal=next(v['estimate'] for v in read(OUT/'direct.json') if v['id']==seal['primary'])
    record['independent_wave_holdout']=mpmath_wave_check(nominal,read(OUT/'holdouts.json')['points'])
    save(OUT/'kernel_probe.json',record)
    for k,m in measurements.items():
        print(k,'max sample K error',m['max_abs_kernel_difference'], 'N48 level',m['fits']['48']['estimate']['level'][:24], 'a2',m['fits']['48']['estimate']['a2'][:21],flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    probe()
