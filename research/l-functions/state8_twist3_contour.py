"""Post-holdout central-derivative check from a contour on the Dirichlet-series side."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, ctx
from height_current_spectrum import write_or_check
from phase_published_modes import RECORDS, around, nodes, real
from state8_reflection_prime import degree_bound, smooth_coeff
from state8_twist3 import OUT, FORECAST, box, chi


SHIFT, STOP, ORDER, STEP, NMAX = 12, 64, 40, F(1,2), 160


def contour_nodes(r, *, shift=SHIFT, analytic_r=False):
    c, alpha, stop, order, step = shift, real(F(1,32)), STOP, ORDER, STEP
    logscale=(3/arb.pi()).log()
    order_r = r.mid() if analytic_r else r
    if analytic_r:
        # Bound variation of the gamma product for real r at each real Gauss node.
        x = (c+real(F(1,2)))/2
        log_derivative_bound = abs(r).upper()*(1/x**2+1/x)/2
        relative_error = (abs(r-order_r)*log_derivative_bound).expm1()
    for i in range(int(stop/step)):
        for t,w in nodes(i*step,(i+1)*step,order):
            z=acb(c,t)
            s=z+real(F(1,2))
            gamma=((s+acb(0,order_r))/2).gamma()*((s-acb(0,order_r))/2).gamma()
            weight=(s*logscale+alpha*z*z).exp()*gamma/(z*z)
            if analytic_r:
                radius = arb(0,(abs(weight)*relative_error).upper())
                weight += acb(radius,radius)
            yield t,w,weight


def error_terms(r, *, shift=SHIFT):
    if shift < 4:
        raise ValueError("The radius-one quadrature estimate here assumes a shift of at least four.")
    c, alpha, stop, order, step = shift, real(F(1,32)), STOP, ORDER, STEP
    sigma=real(F(1,2))+c
    # Analytic discs in the integration variable t, radius 1.
    M=2*((sigma+1)/2).gamma()**2*(alpha*(c+1)**2).exp()/(c-1)**2
    ratio=real(step/2)
    quad=2*stop*M*ratio**(2*order)/(1-ratio)
    tail=(2*(sigma/2).gamma()**2*(alpha*(c*c-stop*stop)).exp()/
          (c*c*2*alpha*stop))
    gamma0=(3/arb.pi()).sqrt()*abs(acb(real(F(1,4)),r/2).gamma())**2
    scale=2/(arb.pi()*gamma0)
    return quad,tail,scale


def dirichlet_tail(*, shift=SHIFT):
    sigma=real(F(1,2))+shift
    return real(NMAX)**(real(F(5,2))-sigma)/(sigma-real(F(5,2)))


def enclose(r, primes):
    """Evaluate the ordinary derivative using only the supplied spectral and prime balls."""
    assert ctx.prec == 320
    sigma=real(F(1,2))+SHIFT
    terms=[]
    radius=arb(0)
    for n in range(1,NMAX+1):
        if not chi(n):
            continue
        an=smooth_coeff(n,primes)
        inv=real(n)**(-sigma)
        if an is None:
            radius+=degree_bound(n)*inv
        else:
            terms.append((chi(n)*an*inv, real(n).log()))
    radius+=dirichlet_tail()
    main,unknown=arb(0),arb(0)
    for t,w,weight in contour_nodes(r):
        ds=sum(amp*acb(0,-t*logn).exp() for amp,logn in terms)
        main+=w*(weight*ds).real
        unknown+=w*abs(weight)*radius
    quad,tail,scale=error_terms(r)
    result=scale*(main+arb(0,(unknown+quad+tail).upper()))
    bounds=box(result)
    return dict(method="Gaussian vertical contour and absolutely convergent Dirichlet series",
                c=SHIFT,alpha="1/32",stop=STOP,step=str(STEP),order=ORDER,nmax=NMAX,bits=ctx.prec,
                slope=bounds,dirichlet_radius_in_slope=box(scale*unknown)[1],
                contour_tail_in_slope=box(scale*tail)[1],quadrature_radius_in_slope=box(scale*quad)[1])


def reference_inputs(row):
    assert row["symmetry"]==1
    cs=row["coeffs"].strip("{}").split(",")
    es=row["errs"].strip("{}").split(",")
    primes={p:around(cs[p-1],es[p-1]) for p in (2,5,7,11,13,17,19,23)}
    return around(row["r"],row["dr"]), primes


def calculate():
    ctx.prec=320
    row=next(v for v in base.load(RECORDS)["rows"] if v["maass_label"]=="1.0.1.11.1")
    result=enclose(*reference_inputs(row))
    frozen=base.load(FORECAST)["intersection"]["with_predicted_7_11"]["ordinary_slope"]
    bounds=result["slope"]
    result.update(overlap=max(F(bounds[0]),F(frozen[0]))<=min(F(bounds[1]),F(frozen[1])),
                  reference_sha256=base.digest(RECORDS),forecast_sha256=base.digest(FORECAST))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=calculate()
    write_or_check(OUT/"twist3_contour_check.json",result,args.check)
    print(result)
