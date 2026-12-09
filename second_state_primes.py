"""Local Hecke certificates for the newly isolated second odd eigenfunction."""
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legval2d
from scipy.special import roots_legendre
from certify_quasimode import arb, ctx, Moments, polynomial, qpair, qtext
from certify_hecke import rectangle
from certify_isolation import dyadic, rounded_interval
from certify_inversion import BOXES, Evaluator, center_word, prove_word, integrate_branch
from certify_odd_prime import save,digest
from certify_second_state import SECOND
from maass_experiment import pullback


def main():
    out=Path('results_second_state')
    data=json.loads(SECOND.read_text())
    boxes={**BOXES,5:['41/200','6/25','121/100','61/50']}
    evaluator=Evaluator({**data,'states':[data['states'][1]]})
    u,_,_,Y=polynomial(data,1)
    assert Y==evaluator.Y==6
    square=u*u
    degrees=square.degrees()
    cf=np.array(data['states'][1]['coefficients']).reshape(data['nx'],data['ny'])
    assert all(F(float(x))==F(*map(int,r)) for x,r in zip(cf.ravel(),data['states'][1]['coefficient_rationals']))
    def trial(z):
        x,y=z.real,z.imag
        pp=legval2d(4*x-1,(2*y-6.75)/5.25,cf)
        return np.where(y<=6,x*(.5-x)*(x*x+y*y-1)*(6-y)**2*pp,0.)
    assert F(data['y_basis_bottom'])==F(3,4)
    for p,box in boxes.items():
        runs=[]
        for order,bits,method in [('x',256,'recurrence'),('y',384,'hypergeometric')]:
            ctx.prec=bits
            terms=[]
            values=[]
            for mat in [(p,0,0,1),*[(1,b,0,p) for b in range(p)]]:
                M,s,steps=center_word(mat,box)
                branch=prove_word(mat,box,M,s,steps,arb(Y),subdivisions=12)
                value,_=integrate_branch(evaluator,branch,box,'1e-16',order)
                assert value.is_finite() and value.imag.contains(0)
                values.append(value.real)
                terms.append(dict(proof=branch,lower=dyadic(value.real.lower()),upper=dyadic(value.real.upper())))
            ctx.prec=1024
            specpath=out/(method+'.json')
            spec=json.loads(specpath.read_text())
            assert spec['second_candidate_sha256']==digest(SECOND)
            t=arb(qpair(spec['second_projection_squared_upper']))
            N=Moments(Y,*map(int,degrees),method).integrate(square)
            mass=rectangle(square,*map(qtext,box))
            assert N>0 and mass>0
            Q=sum(values)/(mass*arb(p).sqrt())
            err=2*(p+1)/arb(p).sqrt()*(t*N/mass).sqrt()
            assert Q.is_finite() and err>=0
            runs.append(dict(order=order,bits=bits,method=method,terms=terms,projection_source=digest(specpath),
                       box=box,mass=mass.str(34),norm=N.str(34),quotient=Q.str(34),radius=err.str(34),
                       interval=rounded_interval(Q-err,Q+err,12)))
        assert runs[0]['interval']==runs[1]['interval']
        l,r,b,t=map(lambda x:float(F(x)),box)
        xs,wx=roots_legendre(47)
        ys,wy=roots_legendre(71)
        x=l+(xs[:,None]+1)*(r-l)/2
        y=b+(ys[None,:]+1)*(t-b)/2
        z=(x+1j*y).ravel()
        weights=(wx[:,None]*wy[None,:]*(r-l)*(t-b)/4/y**2).ravel()
        vals=[]
        for arg in [p*z,*[(z+k)/p for k in range(p)]]:
            w=pullback(arg)
            vals.append(np.sign(w.real)*trial(abs(w.real)+1j*w.imag))
        f=trial(z)
        q=float(np.sum(weights*f*sum(vals))/(np.sqrt(p)*np.sum(weights*f*f)))
        assert abs(q-float(arb(runs[0]['quotient'].strip('[]'))))<1e-10
        outdata=dict(state=2,prime=p,candidate_sha256=digest(SECOND),interval=runs[0]['interval'],
                     local_runs=runs,independent_real_quotient=q,grid_orders=[47,71])
        save(out/f'local_prime_{p}.json',outdata)
        print(p,outdata['interval'],flush=True)


if __name__=='__main__':
    main()
