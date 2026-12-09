"""Numerical Dirichlet/Neumann ceiling comparison. NOT certified bounds.

Exact operators bracket the infinite-cusp spectrum below 4*pi^2*Y^2.
Both computed Ritz spectra are upper approximations to their respective
exact operators; the computed Neumann numbers are NOT proven lower bounds.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from scipy.linalg import eigh
from galerkin_experiment import basis,gram,solve


def solve_neumann(nx,nt,Y):
    u,wu=roots_legendre(max(2*nx+12,48))
    v,wv=roots_legendre(max(2*nt+24,80))
    x=(u+1)/4;t=(v+1)/2;wx=wu/4;wt=wv/2
    g=np.sqrt(1-x*x);gp=-x/g;h=Y-g
    px,dx=basis(u,nx,4.)
    # One function nonzero at the top plus a Dirichlet basis spans polynomials
    # vanishing at the bottom. Neumann at the top is a natural weak condition.
    pb,db=basis(v,nt-1,2.)
    pt=np.column_stack([t,pb]);dt=np.column_stack([np.ones(len(t)),db])
    a=np.kron(gram(dx,dx,wx*h),gram(pt,pt,wt))
    cross=np.kron(gram(dx,px,wx*gp),gram(pt,dt,wt*(1-t)))
    a-=cross+cross.T
    a+=np.kron(gram(px,px,wx/h),gram(dt,dt,wt))
    a+=np.kron(gram(px,px,wx*gp*gp/h),gram(dt,dt,wt*(1-t)**2))
    y=g[:,None]+h[:,None]*t[None,:]
    weights=wx[:,None]*wt[None,:]*h[:,None]/y**2
    partial=np.einsum('ia,ib,ij->abj',px,px,weights,optimize=True)
    b=np.einsum('abj,jc,jd->acbd',partial,pt,pt,optimize=True).reshape(nx*nt,nx*nt)
    vals=eigh((a+a.T)/2,(b+b.T)/2,subset_by_index=(0,5),eigvals_only=True,driver='gvx')
    return vals


def main(output):
    records=[]
    for Y in [3.,3.5,4.,4.5,5.,5.5,6.]:
        d,_=solve(28,56,Y)
        n=solve_neumann(28,56,Y)
        rd=np.array(d['spectral_parameters']);rn=np.sqrt(n-.25)
        records.append(dict(ceiling=Y,cusp_lower_threshold=4*np.pi**2*Y**2,
            dirichlet_eigenvalues=d['eigenvalues'],neumann_ritz_eigenvalues=n.tolist(),
            dirichlet_r=rd.tolist(),neumann_ritz_r=rn.tolist(),numerical_r_gap=(rd-rn).tolist()))
        print(f'Y={Y}: r6 D-N={rd[5]-rn[5]:.4g}, first five max gap={max(rd[:5]-rn[:5]):.4g}',flush=True)
    Path(output,'cusp_bracketing.json').write_text(json.dumps(dict(records=records,
        warning='Neumann Ritz values are not certified lower bounds; negative tiny gaps indicate numerical error.'),indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results_galerkin')
    main(ap.parse_args().output)
