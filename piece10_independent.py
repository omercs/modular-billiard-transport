"""Independent real-interval tensor integration for one prime-5 chart."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

import mpmath
from mpmath import iv, mp

TRIAL = Path('results_eighth_richer/candidate_eight_Y7_22x60_residual_fit.json')
PIN = '05cf15785568cfd6228b118f06ee57df11c40ae1363f8ef2a17a9ad48144181e'
OUT = Path('results_eighth_richer/prime5_piece10_independent')
NOTE = Path('piece10_independent_protocol.txt')
AREA = F(3,2)  # width in x times width in s


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)


def exact(mpf_tuple):
    sign, mantissa, exponent, bits = mpf_tuple
    assert bits >= 0
    return F((-1 if sign else 1)*mantissa)*F(2)**exponent


def bounds(value):
    return tuple(map(exact,value._mpi_))


def ball(q):
    q = F(q)
    return iv.mpf(q.numerator)/q.denominator


def interval(lo,hi):
    return iv.mpf([ball(lo).a,ball(hi).b])


def legendre_pair(x,n):
    previous, current = 0, 1
    for k in range(1,n+1):
        previous,current = current, ((2*k-1)*x*current-(k-1)*previous)/k
    return current,previous


def gauss_rule(n):
    # Newton only locates candidates. Opposite interval-certified signs
    # isolate all n roots by degree; the derivative formula gives weights.
    mp.prec,iv.prec = 864,1024
    scale = 1 << 760
    positive = []
    for j in range(1,n//2+1):
        x = mp.cos(mp.pi*(j-mp.mpf(1)/4)/(n+mp.mpf(1)/2))
        for _ in range(12):
            p,prev = legendre_pair(x,n)
            step = p*(1-x*x)/(n*(prev-x*p))
            x -= step
            if abs(step) < mp.mpf(2)**-810:
                break
        base = int(mp.floor(x*scale))
        lo,hi = F(base-1,scale),F(base+2,scale)
        a,b = (bounds(legendre_pair(ball(v),n)[0]) for v in (lo,hi))
        assert (a[1]<0<b[0]) or (b[1]<0<a[0])
        assert 0 < lo < hi < 1
        root = interval(lo,hi)
        _,prev = legendre_pair(root,n)
        # At a root r of P_n, (1-r^2)P'_n(r)=n P_(n-1)(r).
        weight = 2*(1-root**2)/(n*prev)**2
        wl,wh = bounds(weight)
        assert 0 < wl <= wh
        positive.append((lo,hi,wl,wh))
    rule = [(-hi,-lo,wl,wh) for lo,hi,wl,wh in positive] + list(reversed(positive))
    assert len(rule)==n and all(a[1]<b[0] for a,b in zip(rule,rule[1:]))
    for k in (0,1,2,4,2*n-2,2*n-1):
        moment = sum(interval(wl,wh)*interval(lo,hi)**k for lo,hi,wl,wh in rule)
        low,high = bounds(moment)
        assert low <= (F(0) if k%2 else F(2,k+1)) <= high
    return rule


def coefficients():
    assert sha(TRIAL) == PIN
    d = json.loads(TRIAL.read_text())
    assert (d['nx'],d['ny'],F(d['Y']),F(d['y_basis_bottom'])) == (22,60,7,F(3,4))
    vals = [F(int(a),int(b)) for a,b in d['states'][7]['coefficient_rationals']]
    assert len(vals) == 22*60
    return [vals[k:k+60] for k in range(0,len(vals),60)]


def uniform_bound(coeff):
    def poly_bound(a,b):
        return sum(abs(c)*a**i*b**j for i,row in enumerate(coeff) for j,c in enumerate(row))
    return 10**10*poly_bound(5,7)*poly_bound(19,15)


def transverse_polynomials(coeff):
    # Independent exact conversion in the vertical variable only. Keep the
    # horizontal Legendre expansion for evaluation at each distinct abscissa.
    polys = [[F(1)],[F(0),F(1)]]
    for j in range(2,60):
        p = [F(0)] + [v*F(2*j-1,j) for v in polys[-1]]
        for k,c in enumerate(polys[-2]):
            p[k] -= F(j-1,j)*c
        polys.append(p)
    return [[ball(sum(row[j]*polys[j][k] for j in range(k,60)))
             for k in range(60)] for row in coeff]


def at_abscissa(x,coeff):
    z = 4*x-1
    basis = [1,z]
    for i in range(2,22):
        basis.append(((2*i-1)*z*basis[-1]-(i-1)*basis[-2])/i)
    return [sum(w*row[k] for w,row in zip(basis,coeff)) for k in range(60)]


def horner(row,z):
    v = row[-1]
    for c in reversed(row[:-1]):
        v = v*z+c
    return v


def prepare_tables(rule,coeff):
    xs,ss = [],[]
    for lo,hi,wl,wh in rule:
        node,weight = interval(lo,hi),interval(wl,wh)
        x = (7+3*node)/20
        s = (15+5*node)/2
        X = 1-5/s
        for table,k,horizontal in ((xs,x,x),(ss,s,X)):
            row = at_abscissa(horizontal,coeff)
            table.append((k._mpi_,weight._mpi_,[c._mpi_ for c in row]))
    return xs,ss


def init_worker(ss,bits):
    global SAMPLES
    iv.prec = bits
    SAMPLES = []
    for raw_s,raw_w,raw_poly in ss:
        s,w = iv.make_mpf(raw_s),iv.make_mpf(raw_w)
        X = 1-5/s
        SAMPLES.append((s,w,X,X*(iv.mpf(1)/2-X),[iv.make_mpf(c) for c in raw_poly]))


def integrate_row(item):
    raw_x,raw_w,raw_poly = item
    x,wx = iv.make_mpf(raw_x),iv.make_mpf(raw_w)
    poly = [iv.make_mpf(c) for c in raw_poly]
    factor = x*(iv.mpf(1)/2-x)
    total,area = iv.mpf(0),iv.mpf(0)
    for s,ws,X,image_factor,image_poly in SAMPLES:
        q = x*s
        y = iv.sqrt(x*(s-x))
        Y = 5*y/q
        mass_weight = ws*x/(2*y**3)
        source = factor*(q-1)*(7-y)**2*horner(poly,(8*y-31)/25)
        target = image_factor*(X**2+Y**2-1)*(7-Y)**2*horner(image_poly,(8*Y-31)/25)
        area += mass_weight
        total += mass_weight*source*target
    scale = 3*wx/8  # dx ds=(3/20)*(5/2) d(node_x) d(node_s)
    return bounds(scale*total),bounds(scale*area)


def run(workers,bits):
    assert bits >= 192 and workers >= 1
    coeff = coefficients()
    M = uniform_bound(coeff)
    n = 2
    def radius(order,bound):
        return 4*AREA*bound*F(3,3**(2*order))
    while radius(n,M) > F('1e-25'):
        n += 2
    rule = gauss_rule(n)
    iv.prec = bits
    xs,ss = prepare_tables(rule,transverse_polynomials(coeff))
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker,initargs=(ss,bits)) as pool:
        rows = list(pool.map(integrate_row,xs))
    def enclosure(index,remainder):
        low,high = [sum(row[index][j] for row in rows) for j in (0,1)]
        return (low,high),(low-remainder,high+remainder)
    raw,result = enclosure(0,radius(n,M))
    _,area = enclosure(1,radius(n,5))
    # Integral dx/sqrt(x*(k-x)) equals 2 atan(sqrt(x/(k-x))).
    def primitive(k,x):
        return 2*iv.atan2(iv.sqrt(x),iv.sqrt(k-x))
    left,right = ball(F(1,5)),ball(F(1,2))
    analytic_area = bounds((primitive(5,right)-primitive(5,left))-(primitive(10,right)-primitive(10,left)))
    assert max(area[0],analytic_area[0]) <= min(area[1],analytic_area[1])
    assert result[1]-result[0]<F('1e-22')
    strings = lambda v:list(map(str,v))
    record = dict(state=8,prime=5,piece='p5_10',quantity='raw signed integral',trial_sha256=PIN,
                  protocol_sha256=sha(NOTE),program_sha256=sha(__file__),library='mpmath.iv',
                  version=mpmath.__version__,backend=mpmath.libmp.BACKEND,bits=bits,
                  coordinate='s=(x^2+y^2)/x',rectangle=[['1/5','1/2'],['5','10']],
                  order=n,node_pairs=n*n,root_work_bits=1024,root_grid_bits=760,
                  quadrature_moments=[0,1,2,4,2*n-2,2*n-1],ellipse_radius=3,
                  uniform_modulus_upper=str(M),error_radius=str(radius(n,M)),gauss_sum=strings(raw),
                  enclosure=strings(result),width=str(result[1]-result[0]),
                  area_enclosure=strings(area),area_analytic=strings(analytic_area))
    OUT.mkdir(exist_ok=True)
    save(OUT/f'enclosure_{bits}.json',record)
    print('Gauss order',n,'raw integral',float(sum(result)/2),'certified width',float(result[1]-result[0]),flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions for the verified quadrature.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--bits',type=int,default=256)
    args = parser.parse_args()
    run(args.workers,args.bits)
