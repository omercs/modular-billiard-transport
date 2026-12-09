"""Use the certified six-state count to control trial and observable errors."""
import json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from numpy.polynomial.legendre import legval2d
from scipy.special import roots_legendre

from certify_quasimode import arb,ctx,polynomial,Moments,qtext
from certify_isolation import dyadic,rounded_interval
from certify_second_state import rayleigh
from certify_inversion import BOXES,Evaluator,center_word,prove_word,integrate_branch
from certify_hecke import rectangle
from certify_odd_prime import save,digest
from maass_experiment import pullback
from check_selberg_geometry import ROOT,read


def verify_local(p,box,evaluator,Y,square,norm,angle2,order):
    ctx.prec=256 if order=='x' else 384
    parts=[]
    contributions=[]
    for matrix in [(p,0,0,1)]+[(1,j,0,p) for j in range(p)]:
        M,s,steps=center_word(matrix,box)
        proof=prove_word(matrix,box,M,s,steps,arb(Y),subdivisions=16)
        value,_=integrate_branch(evaluator,proof,box,'1e-18',order)
        assert value.is_finite() and value.imag.contains(0)
        contributions.append(value.real)
        parts.append(dict(proof=proof,interval=[dyadic(value.real.lower()),dyadic(value.real.upper())]))
    ctx.prec=1024
    mass=rectangle(square,*map(qtext,box))
    assert norm>0 and mass>0
    Q=sum(contributions)/(mass*arb(p).sqrt())
    radius=2*(p+1)/arb(p).sqrt()*(angle2*norm/mass).sqrt()
    return dict(prime=p,box=box,parts=parts,quotient=Q.str(30),radius=radius.str(25),
                interval=rounded_interval(Q-radius,Q+radius,12))


def grid(p,box,data,index):
    cx=np.array(data['states'][index]['coefficients']).reshape(data['nx'],data['ny'])
    assert all(F(float(v))==F(*map(int,r)) for v,r in zip(cx.flat,data['states'][index]['coefficient_rationals']))
    Y=float(data['Y'])
    bot=float(F(data['y_basis_bottom']))
    def trial(z):
        x,y=z.real,z.imag
        return np.where(y<=Y,x*(.5-x)*(x*x+y*y-1)*(Y-y)**2*
                        legval2d(4*x-1,(2*y-Y-bot)/(Y-bot),cx),0.)
    l,r,b,t=[float(F(v)) for v in box]
    xs,wx=roots_legendre(47)
    ys,wy=roots_legendre(73)
    x=l+(r-l)*(xs[:,None]+1)/2
    y=b+(t-b)*(ys[None,:]+1)/2
    z=(x+1j*y).ravel()
    weight=(wx[:,None]*wy[None,:]/y**2).ravel()
    images=[]
    for w in [p*z]+[(z+j)/p for j in range(p)]:
        reduced=pullback(w)
        images.append(np.sign(reduced.real)*trial(abs(reduced.real)+1j*reduced.imag))
    f=trial(z)
    return float(np.sum(weight*f*sum(images))/(np.sqrt(p)*np.sum(weight*f*f)))


def state(j):
    census=read(ROOT/'count_and_validation.json')
    levels=census['six_ordered_simple_intervals']
    if j==7:
        witness=read(ROOT/'seventh_witness.json')
        prediction=read(ROOT/'seventh_prediction.json')
        path=ROOT/'candidate_seven_Y7_18x48.json'
        assert digest(path)==witness['candidate_sha256'] and prediction['known_levels'][-1]==read(ROOT/'state_6.json')['lambda_interval']
        levels=prediction['known_levels']+[witness['lambda_interval']]
        upper_neighbor=prediction['eighth_strict_lower']
        count_file=ROOT/'seventh_prediction.json'
        i=witness['index']
    else:
        entry=read('results_certification/certified_intervals.json')[j-1]
        path=Path('results_certification')/entry['candidate']
        i=entry['index']
        assert entry['label']==j
        upper_neighbor=census['strict_seventh_interval'][0]
        count_file=ROOT/'count_and_validation.json'
    data=read(path)
    trial=Evaluator({**data,'states':[data['states'][i]]})
    u,_,_,Y=polynomial(data,i)
    square=u*u
    assert Y==trial.Y
    below=levels[j-2][1]
    above=levels[j][0] if j<len(levels) else upper_neighbor
    boxes={**BOXES,5:['41/200','6/25','121/100','61/50']}
    runs=[]
    for mode,bits,order in [('recurrence',768,'x'),('hypergeometric',1024,'y')]:
        ctx.prec=bits
        rho,variance=rayleigh(path,i,mode)
        gap=min((rho-arb(qtext(below))).lower(),(arb(qtext(above))-rho).lower())
        angle2=variance/gap**2
        assert gap>0 and 0<angle2<1
        err=variance/(gap*(1-angle2))
        interval=rounded_interval(rho-err,rho+err,15)
        assert F(levels[j-1][0])<=F(interval[0])<F(interval[1])<=F(levels[j-1][1])
        norm=Moments(Y,*map(int,square.degrees()),mode).integrate(square)
        primes=[verify_local(p,box,trial,Y,square,norm,angle2,order) for p,box in boxes.items()]
        runs.append(dict(method=mode,order=order,gap_lower=dyadic(gap),angle_squared_upper=dyadic(angle2.upper()),
                         lambda_interval=interval,primes=primes))
    assert runs[0]['lambda_interval']==runs[1]['lambda_interval']
    for a,b in zip(runs[0]['primes'],runs[1]['primes']):
        assert a['interval']==b['interval']
        q=grid(a['prime'],a['box'],data,i)
        assert abs(q-float(arb(a['quotient'].strip('[]'))))<2e-10
        a['real_grid_quotient']=q
    result=dict(state=j,candidate_sha256=digest(path),count_sha256=digest(count_file),
                lambda_interval=runs[0]['lambda_interval'],signature=[a['interval'] for a in runs[0]['primes']],
                prime_order=[2,3,5],runs=runs)
    save(ROOT/f'state_{j}.json',result)
    print(j,result['lambda_interval'],result['signature'],flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('state',choices=[2,3,4,5,6,7],type=int)
    state(parser.parse_args().state)
