"""Construct compactly supported admissible polynomial quasimodes.

No existing eigenvalues or coefficients are read. Floating outputs are only
candidates; certify_quasimode.py independently checks their exact rationals.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from scipy.linalg import eigh
from numpy.polynomial.legendre import legvander,legder,legval


def components(x,y,nx,ny,Y):
    a=x*(.5-x);ax=.5-2*x;b=x*x+y*y-1;c=(Y-y)**2;cy=-2*(Y-y)
    w=a*b*c;wx=(ax*b+2*x*a)*c;wy=a*(2*y*c+b*cy)
    wxx=(-2*b+4*x*ax+2*a)*c;wyy=a*(2*c+4*y*cy+2*b)
    vx=4*x-1;sy=2/(Y-.75);vy=(2*y-(Y+.75))/(Y-.75)
    def leg(z,n,scale):
        p=legvander(z,n-1);d=np.zeros_like(p);dd=np.zeros_like(p)
        for i in range(1,n):
            co=np.zeros(i+1);co[i]=1
            d[:,i]=legval(z,legder(co))*scale
            if i>1:dd[:,i]=legval(z,legder(co,2))*scale**2
        return p,d,dd
    px,dx,ddx=leg(vx,nx,4.);py,dy,ddy=leg(vy,ny,sy)
    def tensor(p,q):return np.einsum('qi,qj->qij',p,q,optimize=False).reshape(len(x),nx*ny)
    pp=tensor(px,py)
    u=w[:,None]*pp
    ux=wx[:,None]*pp+w[:,None]*tensor(dx,py)
    uy=wy[:,None]*pp+w[:,None]*tensor(px,dy)
    lap=-y[:,None]**2*((wxx+wyy)[:,None]*pp+2*wx[:,None]*tensor(dx,py)
              +2*wy[:,None]*tensor(px,dy)+w[:,None]*(tensor(ddx,py)+tensor(px,ddy)))
    return u,ux,uy,lap


def quadrature(qx,qy,Y):
    sx,wx=roots_legendre(qx);st,wt=roots_legendre(qy)
    x=(sx+1)/4;g=np.sqrt(1-x*x);h=Y-g
    xx=np.broadcast_to(x[:,None],(qx,qy));yy=g[:,None]+h[:,None]*(st[None,:]+1)/2
    ww=wx[:,None]/4*wt[None,:]/2*h[:,None]
    return xx.ravel(),yy.ravel(),ww.ravel()


def solve(nx,ny,Y,count=1,method='generalized',svd_threshold=1e-11):
    x,y,w=quadrature(max(2*nx+12,40),max(2*ny+16,64),Y)
    u,ux,uy,lap=components(x,y,nx,ny,Y)
    def product(a,b,weight):return np.einsum('qi,qj,q->ij',a,b,weight,optimize=True)
    a=product(ux,ux,w)+product(uy,uy,w);b=product(u,u,w/y**2)
    # Independent column scaling, no imposed spectral targets.
    scales=np.sqrt(np.diag(b));a=a/scales[:,None]/scales[None,:];b=b/scales[:,None]/scales[None,:]
    conditioning={}
    if method=='svd':
        # Orthonormalize the sampled functions before squaring their condition
        # number. Removing numerically unresolved directions is a construction
        # choice only; the exact-rational verifier remains unchanged.
        weighted=u*np.sqrt(w/y**2)[:,None]/scales[None,:]
        _,singular,vt=np.linalg.svd(weighted,full_matrices=False)
        keep=singular>svd_threshold*singular[0]
        transform=vt[keep,:].T/singular[keep][None,:]/scales[:,None]
        gx=np.einsum('qi,ij->qj',ux,transform,optimize=False)
        gy=np.einsum('qi,ij->qj',uy,transform,optimize=False)
        reduced=product(gx,gx,w)+product(gy,gy,w)
        ev,v=eigh((reduced+reduced.T)/2,subset_by_index=(0,count-1))
        vec=np.einsum('ij,jk->ik',transform,v,optimize=False)*scales[:,None]
        conditioning=dict(svd_threshold=svd_threshold,retained=int(keep.sum()),
                          total=nx*ny,smallest_relative_singular=float(singular[-1]/singular[0]))
    else:
        ev,vec=eigh((a+a.T)/2,(b+b.T)/2,subset_by_index=(0,count-1))
    states=[]
    for k,e in enumerate(ev):
        coeff=vec[:,k]/scales
        f=np.einsum('qi,i->q',u,coeff,optimize=False)
        df=np.einsum('qi,i->q',lap,coeff,optimize=False)
        norm=np.sum(w/y**2*f*f);res=np.sum(w/y**2*(df-e*f)**2)
        states.append(dict(mu=float(e),coefficients=coeff.tolist(),
            floating_residual_bound=float(np.sqrt(res/norm)),
            coefficient_rationals=[list(map(str,float(v).as_integer_ratio())) for v in coeff],
            mu_rational=list(map(str,float(e).as_integer_ratio()))))
    return dict(nx=nx,ny=ny,Y=str(Y),y_basis_bottom='3/4',method=method,
                conditioning=conditioning,states=states)


def main(output):
    out=Path(output);out.mkdir(exist_ok=True,parents=True);records=[]
    for Y in [4.,5.]:
        for nx,ny in [(6,12),(8,18),(10,24),(12,30)]:
            start=time.monotonic();r=solve(nx,ny,Y)
            name=f'candidate_Y{int(Y)}_{nx}x{ny}.json'
            (out/name).write_text(json.dumps(r,indent=2)+'\n')
            row=dict(file=name,nx=nx,ny=ny,Y=Y,mu=r['states'][0]['mu'],
                     floating_residual_bound=r['states'][0]['floating_residual_bound'],seconds=time.monotonic()-start)
            records.append(row);print(row,flush=True)
    (out/'candidate_study.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results_certification')
    main(ap.parse_args().output)
