"""Rebuild wave textures, certificate readouts and three finite geodesic rays."""
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path
import sys

import numpy as np
from flint import acb, arb, ctx
from PIL import Image

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1] / "research"
sys.path.insert(0, str(RESEARCH / "spectral-geometry"))
from maass_experiment import KQuadrature, pullback

CERT = RESEARCH / "spectral-geometry/results_eighth_height8/prime5/eight_state_summary.json"
RECORDS = [RESEARCH / "wavepackets" / path for path in
           ("results_height_current/published_low_records.json", "results_phase_packet/published_records.json")]
Y_MIN, Y_MAX = 0.85, 4.35
N = 24


def advance(x, y, u, v, distance):
    """Upper half-plane geodesic, parameterized by hyperbolic arclength."""
    ch, sh = math.cosh(distance), math.sinh(distance)
    denominator = ch - v*sh
    return (x+y*u*sh/denominator, y/denominator, u/denominator, (v*ch-sh)/denominator)


def trace(angle, name):
    x, y = 0.23, 1.2
    u, v = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    segments = []
    total = 0.
    for _ in range(24):
        # Each oriented wall coordinate f evolves as f cosh(s) + f' sinh(s).
        circle = (x*x+y*y-1)/(2*y)
        walls = [(x/y, u-v*x/y), ((.5-x)/y, -u-v*(.5-x)/y),
                 (circle, x*u+y*v-circle*v)]
        hits = sorted((math.atanh(-f/df), k) for k,(f,df) in enumerate(walls)
                      if df < -abs(f) and -f/df > 1e-10)
        distance, wall = hits[0]
        assert len(hits) == 1 or hits[1][0]-distance > 1e-8  # exclude a corner
        segments.append(dict(t=total, length=distance, x=x, y=y, u=u, v=v, wall=wall))
        X,Y,U,V = advance(x,y,u,v,distance)
        assert abs((X, X-.5, X*X+Y*Y-1)[wall]) < 1e-10
        back = advance(X,Y,-U,-V,distance)
        assert max(abs(a-b) for a,b in zip(back,(x,y,-u,-v))) < 1e-10
        for s in np.linspace(0, distance, 33):
            px,py,pu,pv = advance(x,y,u,v,s)
            assert -1e-10 <= px <= .5+1e-10 and px*px+py*py >= 1-1e-10
            assert abs(pu/py-u/y) < 1e-10 and abs(pu*pu+pv*pv-1) < 1e-10
        # The only possible interior maximum of y is the apex of the semicircle.
        peak = y/abs(u) if 0 < v < math.tanh(distance) else max(y,Y)
        assert peak < Y_MAX
        x, y = X, Y
        if wall < 2:
            x = wall/2
            nx, ny = 1., 0.
        else:
            radius = math.hypot(x,y)
            x, y = x/radius, y/radius
            nx, ny = x,y
        inc = U*nx+V*ny
        u,v = U-2*inc*nx,V-2*inc*ny
        assert abs(u*nx+v*ny+inc) < 1e-10 and abs((-u*ny+v*nx)-(-U*ny+V*nx)) < 1e-10
        norm = math.hypot(u,v)
        u,v = u/norm,v/norm
        total += distance
    assert {s["wall"] for s in segments} == {0,1,2}
    return dict(name=name, angle=angle, duration=total, segments=segments)


def numbers(row, key):
    return row[key].strip("{}").split(",")


def field(x, y, r, coeff):
    """Independent point sampling for the wall and Hecke residual checks."""
    harmonics = np.arange(1,len(coeff)+1)
    return np.sqrt(y)*np.sum(np.sin(2*np.pi*x[:,None]*harmonics) * coeff *
                             KQuadrature(2*np.pi*y[:,None]*harmonics,order=272)(r), axis=1)


def wave_assets():
    ctx.prec = 160
    certificate = json.loads(CERT.read_text())
    raw = [m for path in RECORDS for m in json.loads(path.read_text())["rows"]]
    assert [m["nspec"] for m in raw] == list(range(1,len(raw)+1))
    rows = [m for m in raw if m["symmetry"] == 1][:8]
    primes = certificate["prime_order"]
    assert len(rows) == certificate["count"] == 8 and primes == [2, 3, 5]
    r = [float(m["r"]) for m in rows]
    coeffs = np.array([numbers(m,"coeffs")[:N] for m in rows],dtype=float)
    assert np.all(coeffs[:,0] == 1)
    width, height = 720, 320
    y = np.exp(math.log(Y_MIN)+(np.arange(width)+.5)/width*math.log(Y_MAX/Y_MIN))
    x = .5*(1-(np.arange(height)+.5)/height)
    harmonics = np.arange(1,N+1)
    basis_x = np.sin(2*np.pi*x[:,None]*harmonics)
    basis_y = np.empty((8,N,width))
    for j,n in enumerate(harmonics):
        kernel = KQuadrature(2*np.pi*n*y)
        for i,freq in enumerate(r):
            basis_y[i,j] = np.sqrt(y)*coeffs[i,j]*kernel(freq)
    inside = x[:,None]**2+y**2 >= 1
    modes = []
    for i,row in enumerate(rows):
        level = certificate["eigenvalue_intervals"][i]
        hecke = dict(zip(primes, certificate["coefficient_intervals"][i], strict=True))
        with localcontext() as decimal_context:
            decimal_context.prec = 85
            center, radius = Decimal(row["r"]), Decimal(row["dr"])
            assert Decimal(level[0]) <= (center-radius)**2+Decimal(".25")
            assert (center+radius)**2+Decimal(".25") <= Decimal(level[1])
            for prime, bounds in hecke.items():
                lo, hi = map(Decimal, bounds)
                ref = Decimal(numbers(row, "coeffs")[prime-1])
                error = Decimal(numbers(row, "errs")[prime-1])
                assert lo <= ref-error <= ref+error <= hi, (i+1, prime)
                assert lo > 0 or hi < 0, (i+1, prime, "unresolved sign")
        grid = np.einsum("hn,nw->hw", basis_x, basis_y[i])
        assert np.isfinite(grid).all()
        peak = np.max(np.abs(grid[inside]))
        # Test all three Dirichlet walls and every T_p at off-grid interior points.
        arc_x = np.linspace(0,.5,23)
        wall_x = np.concatenate((arc_x,np.zeros(8),np.full(8,.5)))
        wall_y = np.concatenate((np.sqrt(1-arc_x**2),np.linspace(1,3,8),np.linspace(1,3,8)))
        assert max(abs(field(wall_x,wall_y,r[i],coeffs[i]))) < 1e-9*peak
        xx,yy = np.array([.11,.23,.39]),np.array([1.31,1.55,2.13])
        vals = field(xx,yy,r[i],coeffs[i])
        z = xx + 1j*yy
        for prime in primes:
            # Modular reduction keeps the 24-term expansion away from small y.
            # Negative real parts retain the odd wave's sign in the sine series.
            points = pullback([prime*z] + [(z+k)/prime for k in range(prime)])
            values = field(points.real.ravel(), points.imag.ravel(), r[i], coeffs[i])
            transformed = values.reshape(points.shape).sum(axis=0)/math.sqrt(prime)
            assert np.max(np.abs(transformed-coeffs[i,prime-1]*vals)) < 1e-9*peak, (i+1, prime)
        # Independent Arb Bessel evaluations at three actual raster pixel centers.
        pixels = [(52,100),(145,255),(260,370)]
        freq = arb(row["r"])
        for iy,ix in pixels:
            X,Y = arb(float(x[iy])),arb(float(y[ix]))
            value = arb(0)
            for n,word in enumerate(numbers(row,"coeffs")[:N],1):
                k = acb(2*arb.pi()*n*Y).bessel_k(acb(0,freq)).real
                value += arb(word)*(2*n*X).sin_pi()*k
            value *= Y.sqrt()*(arb.pi()*freq/2).exp()
            assert abs(grid[iy,ix]-float(value)) < 1e-10*peak
        amplitude = np.clip(grid/peak,-1,1)
        zero = np.array([17,31,48])
        ends = np.where(amplitude[:,:,None]<0, [70,190,228], [243,132,126])
        rgb = np.rint(zero + np.abs(amplitude[:,:,None])*(ends-zero)).astype("uint8")
        image = Image.fromarray(rgb)
        image.putalpha(Image.fromarray((255*inside).astype("uint8")))
        image.save(HERE/f"wave-{i+1}.png",optimize=True)
        modes.append(dict(number=i+1, label=row["maass_label"], level=level, hecke=hecke))
    return modes


if __name__ == "__main__":
    data = dict(yMin=Y_MIN, yMax=Y_MAX, modes=wave_assets(),
                rays=[trace(32,"Across the billiard"), trace(72,"Toward the cusp"), trace(-35,"Toward the curved wall")])
    (HERE/"data.js").write_text("// Generated by build.py. Interval endpoints are decimal strings.\n"
                                "const chaosData = " + json.dumps(data,indent=2) + ";\n")
    print("Verified eight waves, 24 Hecke intervals and signs, and 72 specular reflections.")
