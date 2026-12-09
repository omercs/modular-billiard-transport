"""Geometry-only Ritz construction and finite-window cap transport."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.linalg import eigh
from scipy.special import roots_legendre

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results_wall_transport"
WINDOWS = ((32,160),(32,96),(96,160))
PACKETS = {"original":0,"toward":-4,"away":4}
GRIDS = {"coarse":(16,42,6),"control":(21,58,7),"fine":(26,74,8),
         "refined":(34,94,8),"deep":(34,104,11)}
N = 40


def nodes(n):
    x,w = roots_legendre(n)
    return (x+1)/2,w/2


def shape(z,sign):
    d = 2-np.sqrt(3)
    v = d*z
    den = 1+v*v
    x = 2*v/den
    a = 2*d*(1-v*v)/den**2
    g = (1-v*v)/den+sign/512*16*z*z*(1-z)**2
    b = -4*d*v/den**2+sign/512*32*z*(1-z)*(1-2*z)
    return x,a,g,b


def basis(z,n,vertical=False):
    p = legvander(2*z-1,n+1)
    k = np.arange(n)
    v = p[...,:n]-p[...,2:n+2]
    dv = -2*(2*k+3)*p[...,1:n+1]
    if vertical:
        dv = (1-z[...,None])*dv-v
        v = (1-z[...,None])*v
    return v,dv


def gram(l,r,w):
    # Accelerate can leave floating-point flags set on return from GEMM.
    with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
        result = l.T@(w[:,None]*r)
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite Gram matrix")
    return result


def solve(nx,nt,H,sign,modes=N):
    z,w = nodes(2*nx+10)
    t,v = nodes(nt+8)
    _,a,g,b = shape(z,sign)
    X,Xz = basis(z,nx)
    T,Tt = basis(t,nt,True)
    mass = np.kron(gram(X,X,w*a*H),gram(T,T,v))
    stiffness = np.zeros_like(mass)
    # In u=y f coordinates the Dirichlet energy is integral y² |grad f|².
    for q,s in ((g*g,np.ones_like(t)),(2*H*g,t),(H*H*np.ones_like(g),t*t)):
        stiffness += np.kron(gram(Xz,Xz,w*q*H/a),gram(T,T,v*s))
        cross = np.kron(gram(Xz,X,w*q*b/a),gram(T,Tt,v*s))
        stiffness -= cross+cross.T
        stiffness += np.kron(gram(X,X,w*q*(a+b*b/a)/H),gram(Tt,Tt,v*s))
    scale = np.sqrt(mass.diagonal())
    A = stiffness/scale[:,None]/scale
    B = mass/scale[:,None]/scale
    vals,vec = eigh((A+A.T)/2,(B+B.T)/2,subset_by_index=(0,modes-1),driver="gvx")
    return vals,(vec/scale[:,None]).reshape(nx,nt,modes)


def cap_and_packet(C,H,sign):
    nx,nt,n = C.shape
    z,w = nodes(2*nx+18)
    t,v = nodes(nt+14)
    X,_ = basis(z,nx)
    x,a,g,_ = shape(z,sign)
    expansion = (X@C.reshape(nx,-1)).reshape(len(z),nt,n)
    cap = np.zeros((n,n))
    c = {k:np.zeros(n,complex) for k in PACKETS}
    for i,coeff in enumerate(expansion):
        edge = (1.75-g[i])/H
        V,_ = basis(edge+(1-edge)*t,nt,True)
        values = V@coeff
        cap += gram(values,values,w[i]*a[i]*H*(1-edge)*v)
        y = 1+t
        V,_ = basis((y-g[i])/H,nt,True)
        values = V@coeff
        envelope = np.sqrt(604800)*x[i]*(.5-x[i])*t**2*(1-t)**2
        weight = w[i]*a[i]*v*envelope
        for name,k in PACKETS.items():
            c[name] += (weight*np.exp(1j*k*np.log(y/1.5)))@values
    return cap,c


def averages(r,B,c):
    norm = sum(r*abs(c)**2)
    delta = r[None,:]-r[:,None]
    form = (c.conj()[:,None]*c[None,:])*((r[:,None]+r[None,:])/2)*B/norm
    return [float(np.sum(form*np.exp(1j*delta*(a+b)/2)*np.sinc(delta*(b-a)/(2*np.pi))).real)
            for a,b in WINDOWS]


def run(grid,sign):
    nx,nt,H = GRIDS[grid]
    eig,C = solve(nx,nt,H,sign)
    r = np.sqrt(eig-.25)
    with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
        B,c = cap_and_packet(C,H,sign)
    if not np.isfinite(B).all() or not all(np.isfinite(v).all() for v in c.values()):
        raise ArithmeticError("Nonfinite projected detector or amplitudes")
    s = {k:{str(n):averages(r[:n],B[:n,:n],v[:n]) for n in (16,24,32,40)} for k,v in c.items()}
    tag = f"{grid}_{sign:+d}"
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/(tag+".npz"),coeff=C,r=r,H=H,sign=sign)
    (OUT/(tag+".json")).write_text(json.dumps(s,indent=2)+"\n")
    print(tag,{k:round(100*v["40"][0],6) for k,v in s.items()},flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grid",choices=GRIDS)
    args = p.parse_args()
    for sig in (0,-1,1):
        run(args.grid,sig)
