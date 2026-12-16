"""Metric and first integrals for the virtual astronaut experiment."""
from pathlib import Path
import json, csv, hashlib, platform
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
import black_hole_interior as model

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results_astronaut'
P=ROOT/'results_gravity_transfer'
config=json.loads((P/'positive.json').read_text())
model.MASS=config['mu_squared']
assert model.MASS==5/16
levels=[.8,1.,1.25,1.5,2.]
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

class Geometry:
    """Ingoing gauge g_vr=-1. Integrate analytic metric slopes from r=0."""
    def __init__(self,params,step=.004,start=-9.):
        pt,x,y=params
        q=np.array([3+pt**2/4,3-pt**2/4-model.MASS*x*x/2,
                     3-pt**2/4-model.MASS*y*y/2])
        blocks=[np.array([[0,0,1,1,-2,-q[1]/2,-q[2]/2]])]
        constraint=0.
        for sig,limit in [(-1,.735),(1,2.30)]:
            def flow(s,a):
                b=a[:3]
                k=sig*np.exp(-b[0]-np.sum(b))
                return np.concatenate((model.eq(a[:12],sig),[k]))/model.speed(a[:12],sig)
            def end(s,a):
                return sig*((a[1]+a[2])*.5-np.log(limit))
            end.terminal=True
            w=sig*np.exp(2*start)
            initial=np.r_[model.horizon(params,sig,start),w/2-(q.sum()+q[0])*w*w/16]
            sol=solve_ivp(flow,(0.,40.),initial,method='DOP853',events=end,
                          max_step=step,rtol=1e-13,atol=1e-16)
            assert sol.status==1
            constraint=max(constraint,max(abs(model.constraints(a[:12],sig)).max()
                             for a in sol.y.T[::20]))
            keep=abs(sol.y[-1])>1e-4
            r=sol.y[-1,keep]
            b=sol.y[:3,keep]
            v=sol.y[3:6,keep]
            a,X,Y=np.exp(-b)
            k=sig*a*a*X*Y
            blocks.append(np.stack((r,-sig*a*a,X,Y,2*v[0]/(X*Y),-v[1]*X/k,-v[2]*Y/k),axis=1))
        table=np.vstack(blocks)
        table=table[table[:,0].argsort()]
        r=table[:,0]
        self.lims=r[0],r[-1]
        self.fun=CubicSpline(r,table[:,4:],axis=0,extrapolate=False).antiderivative()
        self.fun.c[-1]+=([0,1,1]-self.fun(0.))
        self.checks=dict(max_normalized_constraint=constraint,knots=len(r),
            integrated_vs_direct_max=float(np.max(abs(self.fun(r)-table[:,1:4]))))
    def at(self,r,order=0):
        return self.fun(r,nu=order)
    def radius(self,z):
        if z==1: return 0.
        return brentq(lambda r: np.prod(self.at(r)[1:])-z**-2,*self.lims,xtol=1e-15)

class Vacuum:
    def radius(self,z):
        return 2/3*(1-1/z)
    def at(self,r,order=0):
        B=1-1.5*np.asarray(r)
        one=np.ones_like(B)
        if order==0: return np.stack((4/9*(B**2-1/B),B,B),axis=-1)
        if order==1: return np.stack((-2/3*(2*B+B**-2),-1.5*one,-1.5*one),axis=-1)
        return np.stack((2-2/B**3,0*B,0*B),axis=-1)

class Flight:
    def __init__(self,g,speed=.6,step=.002):
        self.g,self.beta=g,speed
        self.r0,self.rf=[g.radius(z) for z in [.8,2.]]
        F=g.at(self.r0)[0]
        self.E=np.sqrt(F/(1-speed**2))
        self.photon=2*np.sqrt(F) # normalization given by the .60 emitter
        def rhs(r,s):
            U,T=self.grav(r)
            return np.r_[1.,1/(self.E+U),s[5:],T*s[2:5]]/U
        self.path=ivp(rhs,(self.r0,self.rf),[0.,0.,1.,1.,1.,0.,0.,0.],
                      method='DOP853',rtol=3e-11,atol=3e-13,max_step=step)
    def grav(self,r):
        g=self.g
        F,X,Y=g.at(r)
        dF,dX,dY=g.at(r,1)
        d2F,d2X,d2Y=g.at(r,2)
        u2=self.E**2-F
        return np.sqrt(u2),np.array([-.5*d2F,(u2*d2X-.5*dF*dX)/X,(u2*d2Y-.5*dF*dY)/Y])
    def row(self,r):
        F,X,Y=self.g.at(r)
        s,v,*_=self.path(r)
        J=self.path(r)[2:5]
        U,T=self.grav(r)
        nullT=self.photon**2*self.g.at(r,2)[1:]/[X,Y]
        return dict(beta=self.beta,z=(X*Y)**-.5,r=r,proper=s,advanced=v,
                    photon_affine=(r-self.r0)/self.photon,omega=self.photon/(self.E+U),
                    T_rad=T[0],T_x=T[1],T_y=T[2],J_rad=J[0],J_x=J[1],J_y=J[2],
                    volume=np.prod(J),null_Tx=nullT[0],null_Ty=nullT[1])
    def independent(self,r):
        # Reduction of order using Killing fields and Gauss quadrature.
        g=self.g
        x,w=leggauss(12)
        a=np.linspace(self.r0,r,257)
        dr=np.diff(a)
        t=(a[:-1,None]+(x+1)*dr[:,None]/2).ravel()
        weight=(w*dr[:,None]/2).ravel()
        F,X,Y=g.at(t).T
        U=np.sqrt(self.E**2-F)
        ds=weight/U
        dF,dX,dY=g.at(self.r0,1)
        def scale(r):
            F,X,Y=g.at(r)
            return np.array([np.sqrt(self.E**2-F),X,Y])
        Y0=scale(self.r0)
        dY0=np.array([-.5*dF,dX*Y0[0],dY*Y0[0]])
        I=np.sum(ds/np.array([U,X,Y])**2,axis=1)
        return np.r_[ds.sum(),np.sum(ds/(self.E+U)),scale(r)*(1/Y0-dY0*I)]

def ivp(f,span,y,**kw):
    sol=solve_ivp(f,span,y,dense_output=True,**kw)
    if not sol.success: raise RuntimeError(sol.message)
    return sol.sol

