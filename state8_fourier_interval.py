"""Enclose a known isolated odd Maaß form using sine–Bessel boundary equations."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

from flint import acb, arb, arb_mat, arb_poly, ctx, fmpq

LAMBDA_TARGET = Fraction('8.701e-17')
A5_TARGET = Fraction('8.91e-17')
LOW, HIGH = Fraction('404.01'), Fraction('407.54')


def real(q):
    q = Fraction(q)
    return arb(fmpq(q.numerator, q.denominator))


def exact(value):
    m, e = value.man_exp()
    return Fraction(int(m)) * Fraction(2)**int(e)


def bounds(value):
    return [exact(value.lower()), exact(value.upper())]


def width(value):
    lo, hi = bounds(value)
    return hi-lo


def dot(row, vec):
    return sum((x*y for x,y in zip(row,vec)), arb(0))


def theoretical_bound(n):
    sigma = sum(d for d in range(1,n+1) if n%d==0)
    return (arb(sigma)/arb(n).sqrt()).upper()


def horner(matrices, point):
    result = matrices[-1]
    for coefficient in reversed(matrices[:-1]):
        result = result*point + coefficient
    return result


class ArcEquations:
    def __init__(self, modes, nodes, bits):
        self.modes = modes
        self.priors = [theoretical_bound(n) for n in range(1,modes+1)]
        left = (real(LOW)-arb(1)/4).sqrt()
        right = (real(HIGH)-arb(1)/4).sqrt()
        self.origin = ((left+right)/2).mid()
        self.scale = arb(1)/16
        self.initial = ((left-self.origin)/self.scale).union((right-self.origin)/self.scale)
        assert self.initial.abs_upper() < 1
        sample = [real(Fraction(2*j,nodes-1)-1) for j in range(nodes)]
        orders = [acb(0,self.origin+self.scale*t) for t in sample]
        coeffs = [[] for _ in sample]
        self.tail = []
        self.interp = []
        for j in range(modes):
            x = real(Fraction(2*j+1,4*modes))
            y = (1-x*x).sqrt()
            u1 = 2*arb.pi()*y
            q = (-u1).exp()
            assert u1>5 and 4*q<1
            self.tail.append(((modes+1)**2*q**(modes+1)/(1-4*q)).upper())
            error = arb(0)
            for n, an in enumerate(self.priors,1):
                u = u1*n
                sine = (2*n*x).sin_pi()
                vals = []
                for order in orders:
                    with ctx.workprec(bits+128):
                        k = acb(u).bessel_k(order)
                    if not k.is_finite() or not k.imag.contains(0):
                        raise ArithmeticError('Bessel enclosure failed')
                    vals.append(sine*k.real)
                polynomial = arb_poly.interpolate(sample,vals,algorithm='newton')
                for idx in range(nodes):
                    coeffs[idx].append(polynomial[idx])
                # Cauchy's estimate on the circle of radius 1 in spectral r.
                # The product of differences in r is <= (2*scale)^nodes.
                error += an*2*q**n*(2*self.scale)**nodes
            self.interp.append(error.upper())
        self.coefficients = [arb_mat(modes,modes,c) for c in coeffs]
        self.total_err = arb_mat([[arb(0,t+p)] for t,p in zip(self.tail,self.interp)])

    def contract(self, t, coefficients):
        n = self.modes
        mid = t.mid()
        matrix = horner(self.coefficients,mid)
        deriv = horner([k*m for k,m in enumerate(self.coefficients) if k],mid)
        nominal = arb_mat([[v.mid()] for v in coefficients])
        slope = deriv*nominal
        jac = arb_mat([[slope[i,0] if j==0 else matrix[i,j] for j in range(n)] for i in range(n)])
        # A proposed real preconditioner suffices: every later product is a ball.
        transform = jac.mid().inv().mid()
        if not all(v.is_finite() for v in transform.entries()):
            raise ArithmeticError('Nonfinite preconditioner')
        base = transform*matrix
        slopes = horner([k*(transform*m) for k,m in enumerate(self.coefficients) if k],t)
        remainder = (transform*self.total_err).entries()
        for _ in range(3):
            for j in range(n):
                stationary = [base[j,k] for k in range(n)]
                drift = dot([slopes[j,k] for k in range(n)],coefficients)
                if j == 0:
                    if drift.contains(0):
                        continue
                    proposal = mid-(dot(stationary,coefficients)+remainder[j])/drift
                    if not t.overlaps(proposal):
                        return None
                    t = t.intersection(proposal)
                else:
                    if stationary[j].contains(0):
                        continue
                    other = sum((stationary[k]*coefficients[k] for k in range(n) if k!=j),arb(0))
                    proposal = -(other+(t-mid)*drift+remainder[j])/stationary[j]
                    if not coefficients[j].overlaps(proposal):
                        return None
                    coefficients[j] = coefficients[j].intersection(proposal)
        # Absolute half-width allowances in these particular transformed rows.
        # They are diagnostic contributions, not lower bounds on achievable error.
        allowances = {}
        for name,j in [('spectral_t',0),('a5',4)]:
            denominator = (dot([slopes[j,k] for k in range(n)],coefficients) if j==0 else base[j,j])
            if denominator.contains(0):
                continue
            allowances[name] = {
                key:float((sum(abs(transform[j,k])*error[k] for k in range(n))/abs(denominator)).upper())
                for key,error in [('omitted_modes',self.tail),('spectral_interpolation',self.interp)]}
        self.last_allowances=allowances
        return t,coefficients

    def level(self, t):
        return (self.origin+self.scale*t)**2+arb(1)/4


def run(modes,nodes,bits,trace):
    ctx.prec = bits
    start = perf_counter()
    equations = ArcEquations(modes,nodes,bits)
    setup = perf_counter()-start
    initial = [arb(1)] + [arb(0,b) for b in equations.priors[1:]]
    todo = [(equations.initial,initial,0)]
    accepted = []
    error_diagnostics = []
    history = []
    discarded = 0
    lambda_seconds = None
    while todo:
        t,a,depth = todo.pop()
        for iteration in range(35):
            oldwidth = width(t)
            result = equations.contract(t,a)
            if result is None:
                discarded += 1
                break
            t,a = result
            level = equations.level(t)
            w, v = width(level), width(a[4])
            history.append(dict(depth=depth, iteration=iteration,lambda_width=float(w),a5_width=float(v)))
            if trace:
                print(history[-1],flush=True)
            if not todo and not accepted and w<=LAMBDA_TARGET and lambda_seconds is None:
                lambda_seconds=perf_counter()-start
            if w<=LAMBDA_TARGET and v<=A5_TARGET:
                accepted.append((level,a[4]))
                error_diagnostics.append(equations.last_allowances)
                break
            if iteration>=2 and width(t)>oldwidth*Fraction(95,100):
                if depth>=16 or oldwidth<Fraction(1,10**26):
                    raise ArithmeticError(f'Contraction stalled: {history[-1]}')
                # Split with outward balls covering the exact parent endpoints.
                todo.extend([(t.lower().union(t.mid()),a[:],depth+1),
                             (t.mid().union(t.upper()),a[:],depth+1)])
                break
        else:
            raise ArithmeticError('Iteration budget reached')
    if not accepted:
        raise ArithmeticError('Whole isolation window incorrectly excluded')
    level,a5 = accepted[0]
    for l,c in accepted[1:]:
        level,a5=level.union(l),a5.union(c)
    assert width(level)<=LAMBDA_TARGET and width(a5)<=A5_TARGET
    joint = perf_counter()-start
    return dict(modes=modes,interpolation_nodes=nodes,bits=bits,
                coarse_lambda=[str(LOW),str(HIGH)],lambda_exact=list(map(str,bounds(level))),
                a5_exact=list(map(str,bounds(a5))),lambda_width=str(width(level)),a5_width=str(width(a5)),
                monotonic_start=start,setup_seconds=setup,lambda_seconds=lambda_seconds if lambda_seconds is not None else joint,
                joint_seconds=joint,discarded_boxes=discarded,accepted_boxes=len(accepted),history=history,
                last_row_halfwidth_allowances_approx=error_diagnostics, max_arc_tail=float(max(equations.tail)),max_arc_interpolation_error=float(max(equations.interp)))


if __name__ == '__main__':
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modes',type=int,default=20)
    p.add_argument('--nodes',type=int,default=48)
    p.add_argument('--bits',type=int,default=384)
    p.add_argument('--trace',action='store_true')
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    result=run(args.modes,args.nodes,args.bits,args.trace)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('Certified joint widths',float(Fraction(result['lambda_width'])),float(Fraction(result['a5_width'])),flush=True)
