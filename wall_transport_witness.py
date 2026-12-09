"""Outward quadrature on compact polynomial trial functions for a shifted wall."""
import argparse
import json
from fractions import Fraction as F

import numpy as np
import initial_packet_weights as base
from flint import arb, arb_mat, ctx
from height_current_spectrum import out, write_or_check
from phase_published_modes import nodes
from wall_transport import OUT, N


def basis(s,n,vertical=False,derivatives=False):
    L = [arb(1),2*s-1]
    for j in range(1,n+1):
        L.append(((2*j+1)*(2*s-1)*L[-1]-j*L[-2])/(j+1))
    val = [L[j]-L[j+2] for j in range(n)]
    if derivatives:
        dv = [-2*(2*j+3)*L[j+1] for j in range(n)]
        # d P_(j+1)(2s-1)/ds in the same orthogonal basis.
        pd = [arb(0),arb(2)]
        for j in range(1,n):
            pd.append(2*(2*j+1)*L[j]+pd[j-1])
        dd = [-2*(2*j+3)*pd[j+1] for j in range(n)]
        if vertical:
            return ([(1-s)*u for u in val],[(1-s)*v-u for u,v in zip(val,dv)],
                    [(1-s)*v-2*u for u,v in zip(dv,dd)])
        return val,dv,dd
    return [(1-s)*u for u in val] if vertical else val


def shape(z,sign):
    d = 2-arb(3).sqrt()
    v = d*z
    den = 1+v*v
    x = 2*v/den
    a = 2*d*(1-v*v)/den**2
    az = 4*d*d*v*(v*v-3)/den**3
    g = (1-v*v)/den+sign*z*z*(1-z)**2/32
    b = -4*d*v/den**2+sign*z*(1-z)*(1-2*z)/16
    bz = -4*d*d*(1-3*v*v)/den**3+sign*(1-6*z+6*z*z)/16
    return x,a,az,g,b,bz


def certify(candidate):
    ctx.prec = 160
    trial = np.load(candidate)
    C = trial["coeff"]
    nx,nt,n = C.shape
    H,sign = int(trial["H"]),int(trial["sign"])
    assert (nx,nt,H) in ((26,74,8),(34,94,8),(34,104,11)) and n==N and sign in (-1,0,1)
    def stored(x):
        return arb(float(x))
    r = [stored(x) for x in trial["r"]]
    eigen = [v*v+arb(1)/4 for v in r]
    coef = arb_mat(C.reshape(nx,-1).tolist())
    assert max(sum(abs(coef[i,j*n+k]) for i in range(nx) for j in range(nt))
               for k in range(n))<1000 and max(r)<50
    qz,qt = {74:(248,104),94:(280,116),104:(300,126)}[nt]
    xrule = nodes(F(0),F(1),qz)
    trule = nodes(F(0),F(1),qt)
    # Store both rules once; nodes() may return an iterator.
    xrule,trule = list(xrule),list(trule)
    X = [basis(z,nx,derivatives=True) for z,w in xrule]
    Z,Z1,Z2 = [arb_mat([q[k] for q in X])*coef for k in range(3)]
    T = [basis(t,nt,True,True) for t,v in trule]
    V,V1,V2 = [arb_mat([q[k] for q in T]) for k in range(3)]
    cap = arb_mat(n,n)
    overlaps = arb_mat(3,n)
    norms = [arb(0) for _ in r]
    residuals = [arb(0) for _ in r]
    packet_rows = [[],[],[]]
    for t,w in trule:
        env = w*arb(604800).sqrt()*t**2*(1-t)**2
        sn,cs = (-4*((1+t)*2/3).log()).sin_cos()
        for row,v in zip(packet_rows,(env,env*cs,env*sn)):
            row.append(v)
    packet = arb_mat(packet_rows)
    for i,(z,w) in enumerate(xrule):
        x,a,az,g,b,bz = shape(z,sign)
        q,qz,qzz = [arb_mat(nt,n,[m[i,j] for j in range(nt*n)]) for m in (Z,Z1,Z2)]
        f,ft = V*q,V1*q
        lap = (V*(qzz-qz*(az/a)))/ (a*a) - (V1*qz)*(2*b/(H*a*a))
        lap += (V2*q)*((1+(b/a)**2)/H**2) + ft*((az*b/a**3-bz/a**2)/H)
        for j,(t,vw) in enumerate(trule):
            y = g+H*t
            weight = w*vw*a*H
            for k,lam in enumerate(eigen):
                u = f[j,k]
                err = -y*y*lap[j,k]-2*y*ft[j,k]/H-lam*u
                norms[k] += weight*u*u
                residuals[k] += weight*err*err
        edge = (arb(7)/4-g)/H
        values = arb_mat([basis(edge+(1-edge)*t,nt,True) for t,_ in trule])*q
        weighted = arb_mat([[v*values[j,k] for k in range(n)] for j,(_,v) in enumerate(trule)])
        cap += (values.transpose()*weighted)*(w*a*H*(1-edge))
        evaluated = arb_mat([basis((1+t-g)/H,nt,True) for t,_ in trule])*q
        overlaps += (packet*evaluated)*(w*a*x*(arb(1)/2-x))
    # Cauchy remainder for z and a degree-120 phase polynomial in packet y.
    # Explicit bounds and exactness degrees are recorded in wall_transport_log.txt.
    error = arb(0,arb("1e-24"))
    return dict(candidate_sha256=base.digest(candidate),r=[out(v) for v in r],
                norm2=[out(v+error) for v in norms],residual2=[out(v+error) for v in residuals],
                cap=[[out(cap[i,j]+error) for j in range(i+1)] for i in range(n)],
                overlaps=[[out(overlaps[j,k]+error) for k in range(n)] for j in range(3)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sign",type=int,choices=(-1,0,1))
    p.add_argument("--grid",choices=("fine","refined","deep"),default="fine")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=certify(OUT/f"{args.grid}_{args.sign:+d}.npz")
    prefix="witness" if args.grid=="fine" else "witness_"+args.grid
    write_or_check(OUT/f"{prefix}_{args.sign:+d}.json",result,args.check)
    print("Certified quadrature",args.sign,flush=True)
