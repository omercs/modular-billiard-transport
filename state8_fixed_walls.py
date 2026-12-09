"""Interval contraction of the state-eight wall system with independent row and mode counts."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

from flint import acb, arb, arb_mat, arb_poly, ctx
from state8_fourier_interval import HIGH, LOW, bounds, dot, exact, horner, real, theoretical_bound

ROWS, NODES, BITS = 22, 52, 384


def endpoints(value):
    return list(map(str, bounds(value)))


def left_transform(jacobian, method):
    rows, modes = jacobian.nrows(), jacobian.ncols()
    if method == "direct":
        assert rows == modes
        return jacobian.inv().mid()
    # Power-of-two scalings prevent small high-mode columns from squaring
    # the dynamic range of the least-squares system. No coefficient data enter.
    scales = []
    for j in range(modes):
        peak = max(abs(jacobian[i,j]) for i in range(rows))
        if not peak.is_finite() or not peak > 0:
            raise ArithmeticError("Vanishing midpoint column")
        m,e = peak.man_exp()
        scales.append(arb(2)**(1-int(m).bit_length()-int(e)))
    scaled = arb_mat([[jacobian[i,j]*scales[j] for j in range(modes)] for i in range(rows)])
    transposed = scaled.transpose()
    inverse = (transposed*scaled).solve(transposed)
    return arb_mat([[scales[j]*inverse[j,i] for i in range(rows)] for j in range(modes)]).mid()


class FixedWallEquations:
    def __init__(self, modes):
        self.modes = modes
        self.x = [Fraction(2*j+1,4*ROWS) for j in range(ROWS)]
        self.priors = [theoretical_bound(n) for n in range(1,modes+1)]
        lo,hi = [(real(v)-arb(1)/4).sqrt() for v in (LOW,HIGH)]
        self.origin, self.scale = ((lo+hi)/2).mid(), arb(1)/16
        self.initial = ((lo-self.origin)/self.scale).union((hi-self.origin)/self.scale)
        assert self.initial.abs_upper() < 1
        nodes = [real(Fraction(2*j,NODES-1)-1) for j in range(NODES)]
        orders = [acb(0,self.origin+self.scale*t) for t in nodes]
        columns = [[] for _ in nodes]
        self.tail, self.interp = [], []
        k = modes+1
        product = self.scale**(NODES//2)*(2*self.scale)**(NODES//2)
        for wall_x in self.x:
            x = real(wall_x)
            u = 2*arb.pi()*(1-x*x).sqrt()
            q = (-u).exp()
            assert u > 5 and 0 < q and q < 1
            s = 1/(1-q)
            trunc = (arb.pi()/(2*k*u)).sqrt()*q**k*(k*k*s+2*k*q*s*s+q*(1+q)*s**3)
            gaussian = (arb.pi()/(2*u)).sqrt()*(1/(2*u)).exp()
            interp = gaussian*product*sum(b*q**n for n,b in enumerate(self.priors,1))
            self.tail.append(trunc.upper())
            self.interp.append(interp.upper())
            for n in range(1,modes+1):
                argument = u*n
                sine = (2*n*x).sin_pi()
                values = []
                for order in orders:
                    with ctx.workprec(BITS+128):
                        kernel = acb(argument).bessel_k(order)
                    if not kernel.is_finite() or not kernel.imag.contains(0):
                        raise ArithmeticError("Invalid Bessel ball")
                    values.append(sine*kernel.real)
                poly = arb_poly.interpolate(nodes,values,algorithm="newton")
                for degree in range(NODES):
                    columns[degree].append(poly[degree])
        self.matrices = [arb_mat(ROWS,modes,data) for data in columns]
        self.error = arb_mat([[arb(0,a+b)] for a,b in zip(self.tail,self.interp)])
        for i in range(ROWS):
            radius = self.tail[i]+self.interp[i]
            assert self.error[i,0].contains(radius) and self.error[i,0].contains(-radius)

    def level(self,t):
        return (self.origin+self.scale*t)**2+arb(1)/4

    def contract(self,t,a,method):
        mid = t.mid()
        n = self.modes
        value = horner(self.matrices,mid)
        derivative = horner([k*m for k,m in enumerate(self.matrices) if k],mid)
        slope = derivative*arb_mat([[v.mid()] for v in a])
        jac = arb_mat([[slope[i,0] if j==0 else value[i,j] for j in range(n)]
                       for i in range(ROWS)]).mid()
        p = left_transform(jac,method)
        assert (p.nrows(),p.ncols()) == (n,ROWS) and all(v.is_finite() for v in p.entries())
        used = [any(not p[j,i].contains(0) for j in range(n)) for i in range(ROWS)]
        assert all(used)
        ident = p*jac
        defect = max(sum(abs(ident[i,j]-int(i==j)) for j in range(n)).upper() for i in range(n))
        if not defect < arb(1)/2:
            raise ArithmeticError("Midpoint left-inverse check failed")
        base = p*value
        slopes = horner([k*(p*m) for k,m in enumerate(self.matrices) if k],t)
        remainder = (p*self.error).entries()
        for _ in range(3):
            for j in range(n):
                row = [base[j,k] for k in range(n)]
                drift = dot([slopes[j,k] for k in range(n)],a)
                if j==0:
                    if drift.contains(0):
                        continue
                    proposal = mid-(dot(row,a)+remainder[j])/drift
                    if not t.overlaps(proposal):
                        raise ArithmeticError("Excluded the full-window state")
                    t = t.intersection(proposal)
                elif not row[j].contains(0):
                    other = sum((row[k]*a[k] for k in range(n) if k!=j),arb(0))
                    proposal = -(other+(t-mid)*drift+remainder[j])/row[j]
                    if not a[j].overlaps(proposal):
                        raise ArithmeticError("Excluded a true coefficient")
                    a[j] = a[j].intersection(proposal)
        allowances = {}
        for name,j in (("spectral_t",0),("a5",4)):
            denom = dot([slopes[j,k] for k in range(n)],a) if j==0 else base[j,j]
            if not denom.contains(0):
                allowances[name] = {
                    key:float((sum(abs(p[j,i])*v[i] for i in range(ROWS))/abs(denom)).upper())
                    for key,v in (("omitted_modes",self.tail),("spectral_interpolation",self.interp))}
        return t,a,dict(defect_upper=str(exact(defect)),wall_columns_used=sum(used),
                        halfwidth_allowances_approx=allowances)


def run(modes,method):
    ctx.prec,ctx.threads = BITS,1
    start = perf_counter()
    eq = FixedWallEquations(modes)
    setup = perf_counter()-start
    t = eq.initial
    assert eq.level(t).contains(real(LOW)) and eq.level(t).contains(real(HIGH))
    a = [arb(1)]+[arb(0,v) for v in eq.priors[1:]]
    history = []
    for iteration in range(1,9):
        t,a,diag = eq.contract(t,a,method)
        level,coefficient = bounds(eq.level(t)),bounds(a[4])
        history.append(dict(iteration=iteration,seconds=perf_counter()-start,
                    lambda_exact=list(map(str,level)),a5_exact=list(map(str,coefficient)),
                    lambda_width=str(level[1]-level[0]),a5_width=str(coefficient[1]-coefficient[0]),**diag))
    # Check the uncombined wall equations to retain a test on every physical row.
    residuals = horner(eq.matrices,t)*arb_mat([[v] for v in a])+eq.error
    assert all(v.contains(0) for v in residuals.entries())
    return dict(modes=modes,nodes=NODES,bits=BITS,bessel_bits=BITS+128,method=method,wall_count=ROWS,
                wall_x=list(map(str,eq.x)),coarse_lambda=list(map(str,(LOW,HIGH))),
                t_initial=endpoints(eq.initial),r_origin=str(exact(eq.origin)),history=history,
                tail_upper=[str(exact(v)) for v in eq.tail],interpolation_upper=[str(exact(v)) for v in eq.interp],
                final_coefficients=[endpoints(v) for v in a],final_r=endpoints(eq.origin+eq.scale*t),
                physical_residuals=[endpoints(v) for v in residuals.entries()],
                monotonic_start=start,setup_seconds=setup)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes",type=int,choices=(20,22))
    parser.add_argument("method",choices=("gram","direct"))
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.modes,args.method),indent=2)+"\n")
