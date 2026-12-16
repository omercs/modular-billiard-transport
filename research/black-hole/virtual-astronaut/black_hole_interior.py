"""Classical Einstein-Proca black-brane experiment. See black_hole_log.txt."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root, brentq

HERE=Path(__file__).resolve().parent
DEST=HERE/'results_black_hole'
MASS=-3/16
TARGET=2.88867*np.array([1.,2.,4.])
HEIGHTS=[1.5,1.625,1.75]
STARTS=[32,128,512,2048]

def horizon(params,sign,u0):
    # sign = +1 interior or -1 exterior; proper distance/time ~ exp(u).
    pt,x,y=params
    w=sign*np.exp(2*u0)
    q=np.array([3+pt*pt/4,3-pt*pt/4-MASS*x*x/2,3-pt*pt/4-MASS*y*y/2])
    return np.r_[[ -u0,0,0]+q*w/4,[-1,0,0]+q*w/2,
                 [pt*w/2,x*(1-MASS*w/4),y*(1-MASS*w/4)],
                 [pt*(1-MASS*w/4),-MASS*x*w/2,-MASS*y*w/2]]

def terms(z,sign):
    b,v,a,p=z.reshape(4,3)
    # Signed squared scale factors. Compute complementary products directly
    # to keep the dynamics defined when a scale underflows.
    d=np.exp(-2*b)
    d[0]*=sign
    q=np.array([d[1]*d[2],d[0]*d[2],d[0]*d[1]])
    return d,q,d[0]*q[0],p*p*d,MASS*a*a*q

def eq(z,sign):
    b,v,a,p=z.reshape(4,3)
    d,q,V,E,M=terms(z,sign)
    acc=3*V+(E-M)*.5-.25*E.sum()
    return np.concatenate((v,acc,p*d,-MASS*a*q))

def speed(z,sign):
    # A positive time reparameterization, not a change of the lapse identity.
    return np.linalg.norm(z[3:6])

def scale2(b):
    return (4/3)*(b[0]*b[1]+b[1]*b[2]+b[2]*b[0])

def integrate(params,sign,stop,*,u0=-8.,tol=2e-11,method="DOP853",
              max_step=2.,limit=500000.,dense=True):
    def rhs(t,z):
        return eq(z,sign)/speed(z,sign)
    def event(t,z):
        return stop(z)
    event.terminal=True
    event.direction=1
    sol=solve_ivp(rhs,(0,limit),horizon(params,sign,u0),events=event,
                  rtol=tol,atol=tol*0.003,method=method,dense_output=dense,max_step=max_step)
    if sol.status!=1: raise RuntimeError((sol.message,sol.t[-1],sol.y[:3,-1]))
    return sol

def frame(z):
    # Horizon z_radial=1. Boundary coordinates x_new=c_i*x_old.
    b,v,a,p=z.reshape(4,3)
    lz=(b[1]+b[2])/2
    lzd=(v[1]+v[2])/2
    c=np.exp(lz-b)
    # phi = z^1/4 (source + response*z^1/2 + ...).
    # (3/2 - 2 d/d log z) kills the response term.
    src=(1.5*a-2*eq(z,-1)[6:9]/lzd)*np.exp(-lz/4)
    return src*(2*np.pi*c[0])**1.25/c,np.log(c)

def exterior(params,depth=12.,**kw):
    return integrate(params,-1,lambda z:-(z[1]+z[2])/2-depth,limit=150.,**kw)

def shoot(guess,tol=2e-11,u0=-8.,depth=12.,target=TARGET):
    def residual(p):
        return frame(exterior(p,depth,tol=tol,u0=u0,dense=False).y[:,-1])[0]/target-1
    result=root(residual,guess,tol=1e-10)
    if np.max(np.abs(result.fun))>1.e-8: raise RuntimeError(result)
    return result.x

def constraints(z,sign):
    b,v,a,p=z.reshape(4,3)
    d,q,V,E,M=terms(z,sign)
    H=v@v-v.sum()**2-6*V+.5*(E+M).sum()
    scale=v@v+v.sum()**2+6*abs(V)+.5*(np.abs(E)+np.abs(M)).sum()
    I=v-.5*a*p
    return np.r_[H/scale,I[0]-I[1]+1,I[2]-I[1]]

def inside(params,shift,Lend,**kw):
    return integrate(params,1,lambda z:scale2(z[:3]+shift)-Lend**2,**kw)


def z_gauge(z,sign):
    """Dimensionless checks of the six separate radial equations (149)-(154)."""
    b,v,a,p=z.reshape(4,3)
    _,acc,ad,pd=eq(z,sign).reshape(4,3)
    d,q,V,E,M=terms(z,sign)
    w=v[1:].mean()
    l=b[1:].mean()
    wdot=acc[1:].mean()
    f=-w*w/V
    df=2*wdot/w**2+2*sum(v)/w # d ln |F|/d ln z
    H=b[0]-l+.5*np.log(abs(f))
    dh=v[0]/w-1+df/2
    G=(b[1]-b[2])/2
    dg=(v[1]-v[2])/(2*w)
    ddg=((acc[1]-acc[2])/2-dg*wdot)/w**2
    da=ad/w
    dda=(pd*d-2*v*ad-da*wdot)/w**2
    t,x,y=np.exp(2*(l+np.array([H,G,-G])))
    def res(*terms):
        return sum(terms)/(1+sum(map(abs,terms)))
    return np.array([res(4*f*df,-4*f*dh,-12*f,12,-MASS*x*a[1]**2,-MASS*y*a[2]**2,-t*da[0]**2),
        res(4*f*dh,-4*f*dg**2,-MASS*t/f*a[0]**2,-x*f*da[1]**2,-y*f*da[2]**2),
        res(4*f*ddg,-12*dg,MASS*x*a[1]**2*(dg-1),MASS*y*a[2]**2*(dg+1),
            dg*t*da[0]**2,-x*f*da[1]**2,y*f*da[2]**2),
        *[res(f*dda[i],f*factor*da[i],-MASS*a[i]) for i,factor in enumerate(
            (dh-1,df-dh+2*dg-1,df-dh-2*dg-1))]])

def length(b):
    return np.sqrt(scale2(b))

def derivative(b,v):
    return (4/3)*(np.sum(b,axis=0)*np.sum(v,axis=0)-np.sum(b*v,axis=0))

def height(b):
    s=np.sort(b,axis=0)
    return np.sqrt(.75*scale2(s))/(s[0]+s[1])

def slope(v):
    m=v.mean()
    assert m>0
    return m+(v-m)*(np.sqrt(6)*m/np.linalg.norm(v-m))

class Interior:
    def __init__(self,sol,shift):
        self.sol=sol
        self.sh=shift
        pos=sol.y[:3].T+shift
        q=scale2(pos.T)
        start=np.where(q<STARTS[0]**2)[0][-1]
        self.ss=sol.t[start:]
        self.qq=q[start:]
        assert np.all(np.diff(self.qq)>0)
    def state(self,t):
        l2=np.exp(2*np.atleast_1d(t))
        x=np.interp(l2,self.qq,self.ss)
        for i in range(7):
            z=self.sol.sol(x)
            b=z[:3]+self.sh[:,None]
            v=z[3:6]
            delta=l2-scale2(b)
            if np.max(abs(delta/l2))<3e-13:break
            x+=delta*np.linalg.norm(v,axis=0)/derivative(b,v)
        assert np.max(abs(delta/l2))<1.e-10
        z[:3]=b
        return z
    def pos(self,t):
        return self.state(t)[:3]

class Ray:
    def __init__(self,start,end,z,sh,offset):
        b=z[:3].copy()
        v=slope(z[3:6])
        flux=z[9:12]
        self.segments=[]
        self.hits=[]
        if min(b)<0:raise ValueError('initial point outside ideal chamber')
        for _ in range(4096):
            d=derivative(b,v)
            assert d>0 and abs(scale2(v))<=1e-10*(v@v)
            self.segments.append((scale2(b),b.copy(),v/d))
            i=np.argmin(v)
            k=-v[i]
            if k<=0:break
            wall=np.log(abs(flux[i])/(4*k))+sh[i] if offset else 0.
            du=(b[i]-wall)/k
            if du<=0: raise ValueError('asymptote past start')
            if scale2(b)+d*du>np.exp(2*end):break
            b=b+du*v
            self.hits.append(dict(time=float(np.log(length(b))),axis='txy'[i],wall=float(wall)))
            v-=2*k
            v[i]=k
            # Remove accumulated roundoff normal to the null constraint.
            v=slope(v)
        else:raise RuntimeError('too many reflections')
        self.l2=np.array([s[0] for s in self.segments])
        self.b=np.stack([s[1] for s in self.segments])
        self.v=np.stack([s[2] for s in self.segments])
        assert np.all(np.diff(self.l2)>0)
    def pos(self,t):
        l2=np.exp(2*np.atleast_1d(t))
        i=np.maximum(np.searchsorted(self.l2,l2,side='right')-1,0)
        return (self.b[i]+(l2-self.l2[i])[:,None]*self.v[i]).T

def crossing(model,t,y,h):
    roots=[]
    for i in np.flatnonzero((y[:-1]>h)!=(y[1:]>h)):
        r=brentq(lambda a:height(model.pos(a))[0]-h,t[i],t[i+1],xtol=5e-14)
        roots.append(float(r-t[0]))
    return roots

def duration(roots,first,dt):
    return sum(np.diff([0.]+sorted(roots)+[dt])[int(not first)::2])/dt

def compare(full,start,stop,sh,n):
    t=np.linspace(start,stop,n+1)
    dt=stop-start
    z=full.state(t)
    y=height(z[:3])
    assert np.all(y>0)
    v=z[3:6,0]
    z0=z[:,0]
    report=dict(L=float(np.exp(start)),span=float(dt),initial=z0.tolist(),
                initial_anisotropy_speed=float(np.linalg.norm(v-v.mean())/(np.sqrt(6)*v.mean())),
                min_b=float(z[:3].min()),max_flux_drift=float(np.max(abs(z[9:]-z[9:,0,None]))),
                full={},rays={})
    for h in HEIGHTS:
        roots=crossing(full,t,y,h)
        report['full'][str(h)]=dict(crossings=roots,above=float(duration(roots,y[0]>h,dt)))
    curves=[t-start,y]
    for label,offset in [('ideal',False),('offset',True)]:
        try:
            ray=Ray(start,stop,z0,sh,offset)
        except ValueError as e:
            report['rays'][label]={'failure':str(e)}
            curves.append(y*np.nan)
            continue
        rb=ray.pos(t)
        assert np.max(abs(scale2(rb)/np.exp(2*t)-1))<2e-10
        ry=height(rb)
        assert np.min(ry)>0
        curves.append(ry)
        diff=abs(np.log(ry/y))
        rr=dict(hits=ray.hits,min_sampled_b=float(rb.min()),max_abs_log=float(max(diff)),rms_log=float(np.sqrt(np.mean(diff**2))),heights={})
        for h in HEIGHTS:
            hi=str(h)
            roots=crossing(ray,t,ry,h)
            mismatch=duration(roots+report['full'][hi]['crossings'],bool((ry[0]>h)!=(y[0]>h)),dt)
            grid=np.mean((ry>h)!=(y>h))
            assert abs(grid-mismatch)<(2+len(roots)+len(report['full'][hi]['crossings']))/n
            rr['heights'][hi]=dict(crossings=roots,above=float(duration(roots,ry[0]>h,dt)),mismatch=float(mismatch))
        report['rays'][label]=rr
    return report,np.stack(curves).T


# Alternative 9-variable formulation after contraction begins. The two
# directional integrals and the energy constraint reconstruct all velocities.
def recover(q):
    b,a,p=q.reshape(3,3,-1)
    w=.5*a*p
    w[0]-=1
    w-=w.mean(axis=0)
    d=np.exp(-2*b)
    Q=d[[1,2,0]]*d[[2,0,1]]
    potential=.5*np.sum(p*p*d+MASS*a*a*Q,axis=0)-6*np.prod(d,axis=0)
    m=np.sqrt((np.sum(w*w,axis=0)+potential)/6)
    z=np.concatenate([b,w+m,a,p])
    return z[:,0] if q.ndim==1 else z

def constrained(params,shift,Lend,tol=1e-13,u0=-9.,max_step=3.,method='DOP853'):
    first=inside(params,shift,10.,u0=u0,tol=tol,max_step=max_step,method=method)
    z=first.y[:,-1]
    assert z[3:6].sum()>0
    q0=np.r_[z[:3],z[6:]]
    def rhs(s,q):
        z=recover(q)
        b,v,a,p=z.reshape(4,3)
        d=np.exp(-2*b)
        return np.concatenate([v,p*d,-MASS*a*d[[1,2,0]]*d[[2,0,1]]])/np.linalg.norm(v)
    def event(s,q):return scale2(q[:3]+shift)-Lend**2
    event.terminal=True
    r=solve_ivp(rhs,(0.,500000.),q0,events=event,rtol=tol,atol=tol*.003,
                max_step=max_step,method=method,dense_output=True)
    assert r.status==1
    dense=r.sol
    r.sol=lambda s:recover(dense(s))
    r.y=recover(r.y)
    return r,first

def compare_windows(inner,shift,n=4096):
    full=Interior(inner,shift)
    reports={}
    curves={}
    for label,L,stop in [(str(l),l,np.log(l)+2) for l in STARTS]+[('continuous',32,np.log(2048)+2)]:
        report,c=compare(full,np.log(L),stop,shift,n if label!='continuous' else 4*n)
        reports[label]=report
        curves[label]=c
    return reports,curves


def maximum_residual(sol,sign):
    vals=[]
    for z in sol.y.T:
        if .1<abs(z[1]+z[2])<18 and max(abs(z[:3]))<15:
            vals.append(abs(z_gauge(z,sign)))
    assert vals and np.all(np.isfinite(vals))
    return dict(points=len(vals),residuals=np.max(vals,axis=0).tolist())

def max_constraints(sol,sign):
    # Compare directional charges relative to their constituent terms when
    # cancellation is severe at the AdS boundary.
    vals=[]
    for z in sol.y.T:
        a=abs(constraints(z,sign))
        if sign<0:a[1:]/=1+np.linalg.norm(z[3:6])+np.linalg.norm(z[6:9]*z[9:])
        vals.append(a)
    return np.max(vals,axis=0).tolist()

def vacuum():
    # F=1-z^3 and t_norm=(2/3)t_horizon, for planar AdS-Schwarzschild.
    data=[]
    for sign,l in [(-1,-.75),(1,.75)]:
        s=integrate([0.,0.,0.],sign,lambda z:sign*((z[1]+z[2])/2-l),
                    u0=-9.,tol=1e-13)
        z=s.y[:,-1]
        F=-z[4:6].mean()**2/terms(z,sign)[2]
        errors=[abs(F/(1-np.exp(3*l))-1),abs(z[1]-z[2]),
                abs(np.exp(2*(l-z[0]))/abs(F)-4/9)]
        assert max(errors)<2.e-9
        data.append(dict(log_z=l,relative_F_error=errors[0],abs_xy_error=errors[1],
                         time_normalization_error=errors[2]))
    return data

def sample_diagnostics(sol,shift):
    full=Interior(sol,shift)
    ts=np.linspace(np.log(STARTS[0]),np.log(STARTS[-1])+2,8193)
    z=full.state(ts)
    b=z[:3]
    y=height(b)
    # Independent disk -> half-plane map of DCHS (71),(86). Relabel (t,x,y)
    # as (largest,middle,smallest) using the S3 isometries before projecting.
    C,B,A=np.sort(b,axis=0)
    rho=(2./3)*(A+B+C)
    h=A-rho/2
    g=(B-C)/np.sqrt(3)
    disk=(g-1j*h)/(rho+np.exp(ts))
    half=.5+.5j*np.sqrt(3)*(1+1j*disk)/(1-1j*disk)
    error=max(np.max(abs(half.real-C/(B+C))),np.max(abs(half.imag-y)))
    assert error<1e-9
    assert np.all((half.real>=-1e-10)&(half.real<=.5+1e-10)&(abs(half)>=1-1e-10))
    assert np.all(derivative(b,z[3:6])>0) and np.all(z[3:6].sum(axis=0)>0)
    events=[]
    for i in range(3):
        for ix in np.flatnonzero((z[3+i,:-1]<0)&(z[3+i,1:]>=0)):
            tau=brentq(lambda t:full.state(t)[3+i,0],ts[ix],ts[ix+1])
            events.append(dict(time=float(tau),axis='txy'[i],b=float(full.pos(tau)[i,0])))
    events.sort(key=lambda e:e['time'])
    return dict(disk_map_max_error=float(error),points=len(ts),min_b=float(np.min(b)),turns=events,
                min_Y=float(y.min()),max_Y=float(y.max())),np.column_stack([ts,z.T,y])

def compare_runs(main,other):
    delta_t=[]
    delta_m=[]
    counts=True
    for window in main:
        for key,a in main[window]['full'].items():
            r=other[window]['full'][key]
            if len(a['crossings'])!=len(r['crossings']):counts=False
            else:delta_t.extend(abs(x-y) for x,y in zip(a['crossings'],r['crossings']))
            for model in ('ideal','offset'):
                v=main[window]['rays'][model]
                o=other[window]['rays'][model]
                if 'failure' not in v and 'failure' not in o:
                    delta_m.append(abs(v['heights'][key]['mismatch']-o['heights'][key]['mismatch']))
    return dict(same_counts=counts,max_crossing_time_change=max(delta_t,default=None),
                max_mismatch_change=max(delta_m,default=None))

def config_run(target,guess,tol,u0,step,density,depth=12.,direct=False):
    p=shoot(guess,tol=tol,u0=u0,depth=depth,target=target)
    ext=exterior(p,depth,tol=tol,u0=u0)
    sources,sh=frame(ext.y[:,-1])
    upper=STARTS[-1]*np.exp(2.)
    if direct:
        inn=inside(p,sh,upper,tol=tol,u0=u0,max_step=step)
        early=inn
    else:
        inn,early=constrained(p,sh,upper,tol=tol,u0=u0,max_step=step)
    reports,curves=compare_windows(inn,sh,density)
    check,track=sample_diagnostics(inn,sh)
    diag=dict(settings=dict(tolerance=tol,horizon_start=u0,max_step=step,subintervals=density,
                            exterior_depth=depth,solver='direct' if direct else 'constrained'),
              parameters=p.tolist(),log_coordinate_rescaling=sh.tolist(),target=target.tolist(),
              recovered_sources=sources.tolist(),max_source_err=float(max(abs(sources-target))),
              interior_end_steps=len(inn.t)-1,exterior_check=maximum_residual(ext,-1),
              interior_check=maximum_residual(early,1),frame_check=check,
              horizon_inner_constraints=max_constraints(early,1),late_constraints=max_constraints(inn,1),
              exterior_constraints=max_constraints(ext,-1))
    if max(diag['interior_check']['residuals']+diag['exterior_check']['residuals'])>1.e-7:
        raise AssertionError(diag)
    return dict(diagnostics=diag,windows=reports),curves,track

def study():
    guess=[-.25,.7,1.4]
    main,curves,track=config_run(TARGET,guess,1.e-13,-9.,3.,8192)
    print("Primary complete",flush=True)
    diag=main['diagnostics']
    p=np.array(diag['parameters'])
    results=dict(primary=main,vacuum_controls=vacuum())
    for name,tol,u0,step,n,deep,direct,move in [
        ('refined',4.e-14,-10.,1.75,16384,14.,False,0.),
        ('unconstrained',1.e-13,-9.,3.,4096,12.,True,0.),
        ('source_minus',1.e-13,-9.,3.,4096,12.,False,-.000005),
        ('source_plus',1.e-13,-9.,3.,4096,12.,False,.000005)]:
        target=TARGET+move*np.array([1.,2.,4.])
        r,c,tr=config_run(target,p,tol,u0,step,n,deep,direct)
        agreement=compare_runs(main['windows'],r['windows'])
        agreement['max_abs_log_Y_change']=float(np.max(abs(np.log(tr[:,-1]/track[:,-1]))))
        r['versus_primary']=agreement
        results[name]=r
        if name in ('unconstrained','refined'):
            assert agreement['same_counts'] and agreement['max_crossing_time_change']<1.e-4
            assert agreement['max_abs_log_Y_change']<1.e-4
        assert [e['axis'] for e in r['diagnostics']['frame_check']['turns']]==[e['axis'] for e in diag['frame_check']['turns']]
        print(name,agreement,flush=True)
    shifts=[]
    for depth in (7.,9.,12.,14.):
        ext=exterior(p,depth,tol=1.e-13,u0=-9.)
        s,sh=frame(ext.y[:,-1])
        shifts.append(dict(depth=depth,sources=s.tolist(),log_scales=sh.tolist()))
    results['boundary_fit']=shifts
    # Exact relabeling control. Compare the unpermuted physical frames.
    swap=[0,2,1]
    ext=exterior(p[swap],tol=1.e-13,u0=-9.)
    su,sh=frame(ext.y[:,-1])
    swapped,_=constrained(p[swap],sh,STARTS[-1]*np.exp(2.),tol=1.e-13,u0=-9.,max_step=3.)
    ts=track[:,0]
    unpermuted=Interior(swapped,sh).state(ts)[:3][swap]
    results['axis_swap']=dict(source_error=float(max(abs(su[swap]-TARGET))),
        position_error_over_L=float(np.max(abs((unpermuted-track[:,1:4].T)/np.exp(ts)))),
        height_log_error=float(np.max(abs(np.log(height(unpermuted)/track[:,-1])))))
    assert results['axis_swap']['height_log_error']<1.e-5
    results['inputs']={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                       for name in ['black_hole_protocol.txt','black_hole_interior.py']}
    results['format']='Time is log L. Times in crossing lists are relative to the window start. Fractions use uniform time in that window. Hit times are absolute. No entry is a quantum probability.'
    return results,curves,track

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions')
    res,curves,track=study()
    f=DEST/'comparison.json'
    if args.check:
        old=json.loads(f.read_text())
        assert old['inputs']==res['inputs']
        for name in ('primary','unconstrained','refined','source_minus','source_plus'):
            v=compare_runs(old[name]['windows'],res[name]['windows'])
            assert v['same_counts'] and v['max_crossing_time_change']<1e-5 and v['max_mismatch_change']<1e-5
        baseline=np.load(DEST/'profiles.npz')
        for name,c in curves.items():assert np.max(abs(np.log(c[:,1:]/baseline[name][:,1:])))<1e-4
        print('Replay passed')
    else:
        DEST.mkdir(exist_ok=True)
        f.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
        np.savez_compressed(DEST/'profiles.npz',**curves)
        np.savetxt(DEST/'metric_track.csv',track,delimiter=',',comments='',
                   header='tau,b_t,b_x,b_y,v_t,v_x,v_y,A_t,A_x,A_y,P_t,P_x,P_y,Y')
        print('Saved',f)

if __name__=='__main__':main()

