"""Independent polynomial Rayleigh-Ritz Dirichlet billiard eigenproblem.

This file does not import the earlier experiment, special functions for
imaginary-order K, or any known eigenvalues/Fourier/Hecke coefficients.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import eigh
from scipy.special import roots_legendre, eval_legendre
from numpy.polynomial.legendre import legvander


def basis(z,n,derivative_scale=1.):
    v=legvander(z,n+1)
    k=np.arange(n)
    norms=np.sqrt(2*(2*k+3))
    b=(v[:,:n]-v[:,2:n+2])/norms
    d=-v[:,1:n+1]*(2*k+3)/norms*derivative_scale
    return b,d


def gram(a,b,w):
    return np.einsum('ia,ib,i->ab',a,b,w,optimize=False)


def assemble(nx,nt,ceiling,qx=None,qt=None):
    qx=qx or max(2*nx+12,48); qt=qt or max(2*nt+24,80)
    u,wu=roots_legendre(qx);v,wv=roots_legendre(qt)
    x=(u+1)/4; t=(v+1)/2; wx=wu/4; wt=wv/2
    g=np.sqrt(1-x*x); gp=-x/g; h=ceiling-g
    if np.min(h)<=0: raise ValueError('ceiling must exceed one')
    px,dx=basis(u,nx,4.);pt,dt=basis(v,nt,2.)
    stiffness=np.kron(gram(dx,dx,wx*h),gram(pt,pt,wt))
    cross=np.kron(gram(dx,px,wx*gp),gram(pt,dt,wt*(1-t)))
    stiffness-=cross+cross.T
    stiffness+=np.kron(gram(px,px,wx/h),gram(dt,dt,wt))
    stiffness+=np.kron(gram(px,px,wx*gp*gp/h),gram(dt,dt,wt*(1-t)**2))
    y=g[:,None]+h[:,None]*t[None,:]
    weight=wx[:,None]*wt[None,:]*h[:,None]/y**2
    # Tensor contraction avoids storing a dense basis evaluation matrix.
    partial=np.einsum('ia,ib,ij->abj',px,px,weight,optimize=True)
    mass=np.einsum('abj,jc,jd->acbd',partial,pt,pt,optimize=True).reshape(nx*nt,nx*nt)
    stiffness=(stiffness+stiffness.T)/2;mass=(mass+mass.T)/2
    if not np.isfinite(stiffness).all() or not np.isfinite(mass).all():
        raise FloatingPointError('nonfinite assembled matrices')
    return stiffness,mass,dict(nx=nx,nt=nt,ceiling=ceiling,qx=qx,qt=qt)


def solve(nx,nt,ceiling,qx=None,qt=None,count=6):
    start=time.monotonic()
    a,b,config=assemble(nx,nt,ceiling,qx,qt)
    eigenvalues,vectors=eigh(a,b,subset_by_index=(0,count-1),driver='gvx')
    residuals=[]
    for j,e in enumerate(eigenvalues):
        av=np.einsum('ij,j->i',a,vectors[:,j],optimize=False)
        bv=np.einsum('ij,j->i',b,vectors[:,j],optimize=False)
        residuals.append(float(np.linalg.norm(av-e*bv)/(np.linalg.norm(av)+abs(e)*np.linalg.norm(bv))))
    result=dict(config=config,eigenvalues=eigenvalues.tolist(),
                spectral_parameters=np.sqrt(eigenvalues-.25).tolist(),
                algebraic_relative_residuals=residuals,seconds=time.monotonic()-start)
    return result,vectors


def evaluate(points,vector,config):
    points=np.asarray(points,dtype=complex)
    x=points.real;y=points.imag;g=np.sqrt(1-x*x)
    t=(y-g)/(config['ceiling']-g)
    if np.any(x<0) or np.any(x>.5) or np.any(t< -1e-12) or np.any(t>1+1e-12):
        raise ValueError('evaluation point is outside truncated half-domain')
    px,_=basis(4*x-1,config['nx']);pt,_=basis(2*t-1,config['nt'])
    coeff=np.asarray(vector).reshape(config['nx'],config['nt'])
    return np.einsum('ia,ab,ib->i',px,coeff,pt,optimize=True)


def laplacian(points,vector,config):
    """Strong hyperbolic Laplacian via analytic polynomial/map derivatives."""
    from numpy.polynomial.legendre import legder,legval
    x=np.asarray(points).real;y=np.asarray(points).imag
    g=np.sqrt(1-x*x);gp=-x/g;gpp=-1/g**3;h=config['ceiling']-g
    t=(y-g)/h;u=4*x-1;v=2*t-1
    def second(z,n,scale):
        ans=[]
        for k in range(n):
            coeff=np.zeros(k+3);coeff[k]=1;coeff[k+2]=-1
            ans.append(legval(z,legder(coeff,2))/np.sqrt(2*(2*k+3))*scale**2)
        return np.array(ans).T
    px,dx=basis(u,config['nx'],4.);pt,dt=basis(v,config['nt'],2.)
    ddx=second(u,config['nx'],4.);ddt=second(v,config['nt'],2.)
    c=np.asarray(vector).reshape(config['nx'],config['nt'])
    def contract(a,b): return np.einsum('ia,ab,ib->i',a,c,b,optimize=True)
    a=gp*(1-t)/h
    dtcoef=-(1-t)*(gpp/h+2*gp*gp/h**2)
    return -y*y*(contract(ddx,pt)-2*a*contract(dx,dt)+(a*a+1/h**2)*contract(px,ddt)+dtcoef*contract(px,dt))


def main(output):
    out=Path(output);out.mkdir(exist_ok=True,parents=True)
    records=[]
    for nx,nt in [(8,16),(12,24),(16,32),(20,40),(24,48),(28,56)]:
        record,vec=solve(nx,nt,6.)
        records.append(record)
        print(f'{nx}x{nt}: '+', '.join(f'{r:.11f}' for r in record['spectral_parameters'])+f' ({record["seconds"]:.2f}s)',flush=True)
        np.savez(out/f'eigenvectors_{nx}_{nt}.npz',vectors=vec,config=json.dumps(record['config']))
        (out/'convergence.json').write_text(json.dumps(dict(records=records,
             python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results_galerkin')
    main(ap.parse_args().output)
