from astronaut_metric import *

def gamma(g,r,A,C):
    """Christoffel contraction, supporting a single vector or a batch."""
    F,X,Y=g.at(r).T
    dF,dX,dY=g.at(r,1).T
    a,b,x,y=A.T
    c,d,h,k=C.T
    v=-dF*a*c/2+X*dX*x*h+Y*dY*y*k
    return np.stack([v,-F*v+dF*(a*d+b*c)/2,dX/X*(b*h+d*x),dY/Y*(b*k+d*y)],axis=-1)

def launch(f,radius):
    # Exponential map and parallel transport from the central launch event.
    g=f.g
    _,X,Y=g.at(f.r0)
    U=f.grav(f.r0)[0]
    dv=1/(f.E+U)
    base=np.array([0,f.r0,0.,0.])
    W=np.array([dv,U,0.,0.])
    result=[np.r_[base,W]]
    def init(t,z):
        p,H,w=z.reshape(3,4)
        return np.r_[H,-gamma(g,p[1],H,H),-gamma(g,p[1],H,w)]
    for e in [np.array([-dv,f.E,0,0]),np.array([0,0,1/X,0]),np.array([0,0,0,1/Y])]:
        for a in [1,-1]:
            p,_,w=ivp(init,(0,radius),np.r_[base,a*e,W],method='DOP853',rtol=2e-13,
                         atol=2e-15)(radius).reshape(3,4)
            result.append(np.r_[p,w])
    return np.array(result)

def direct(g,tend,initial,ts):
    def flow(t,y):
        a=y.reshape(-1,8)
        V=a[:,4:]
        return np.hstack((V,-gamma(g,a[:,1],V,V))).ravel()
    # A separate method and independent time variable from the central solution.
    sol=ivp(flow,(0,tend),initial.ravel(),method='RK45',rtol=3e-12,atol=2e-14,max_step=.003)
    return sol(ts).T.reshape(len(ts),-1,8)
def cloud(f,radius,rs,save):
    g=f.g
    s,v=f.path(rs)[:2]
    q=direct(g,s[-1],launch(f,radius),s)
    F,X,Y=np.moveaxis(g.at(q[:,:,1]),-1,0)
    a,b,c,d=np.moveaxis(q[:,:,4:],-1,0)
    norm=-F*a*a-2*a*b+(X*c)**2+(Y*d)**2
    invariants=np.stack([F*a+b,X*X*c,Y*Y*d],axis=-1)
    pair=(q[:,1::2,:4]-q[:,2::2,:4])/(2*radius)
    F,X,Y=g.at(rs).T
    U=np.sqrt(f.E**2-F)
    proj=np.stack([-U[:,None]*pair[:,:,0]+pair[:,:,1]/(f.E+U[:,None]),
                   X[:,None]*pair[:,:,2],Y[:,None]*pair[:,:,3]],axis=-1)
    diam=np.diagonal(proj,axis1=1,axis2=2)
    reference=f.path(rs)[2:5].T
    diag=dict(radius=radius,norm_error=abs(norm+1.).max(),
        max_invariant_drift=abs(invariants-invariants[0]).max(),
        center_vr_error=abs(q[:,0,:2]-np.stack([v,rs],axis=1)).max(),
        max_separation_error=abs(diam-reference).max(),endpoint=diam[-1].tolist(),
        max_off_axis=abs(proj-reference[:,None,:]*np.eye(3)[None]).max(axis=0)[~np.eye(3,dtype=bool)].max())
    names=['observer','rad+','rad-','x+','x-','y+','y-']
    crossings=[]
    for i,name in enumerate(names):
        assert np.all(np.diff(q[:,i,1])>0.)
        # Only brackets at discrete outputs, no claim of a root for the satellites.
        n=np.searchsorted(q[:,i,1],0.)
        assert 0<n<len(s)
        crossings.append(dict(particle=name,last_outside=s[n-1],first_inside=s[n]))
    if save:
        write('crossings.csv',crossings)
        write('cloud.csv',[dict(particle=name,proper=t,**dict(zip(
            ('v','r','x','y','dv','dr','dx','dy'),q[n,i]))) for n,t in enumerate(s) for i,name in enumerate(names)])
        write('lengths.csv',[dict(z=(X[n]*Y[n])**-.5,proper=t,
            radial=diam[n,0],x=diam[n,1],y=diam[n,2],max_difference=max(abs(diam[n]-reference[n])))
            for n,t in enumerate(s)])
    return diag

def light(f,rs):
    g=f.g
    lam=(rs-f.r0)/f.photon
    q=direct(g,lam[-1],np.array([0.,f.r0,0.,0.,0.,f.photon,0.,0.]),lam)[:,0]
    F,X,Y=g.at(q[:,1]).T
    v,r,x,y,a,b,c,d=q.T
    norm=-F*a*a-2*a*b+(X*c)**2+(Y*d)**2
    w=(F*a+b)/(f.E+np.sqrt(f.E**2-F))+a*np.sqrt(f.E**2-F)
    write('photon.csv',[dict(z=(X[i]*Y[i])**-.5,affine=t,v=v[i],r=r[i],omega=w[i],
           dr_dlambda=b[i],dv_dlambda=a[i],norm=norm[i]) for i,t in enumerate(lam)])
    return dict(null_error=abs(norm).max(),constant_v_error=abs(v).max(),
                straight_r_error=abs(r-rs).max(),horizon_frequency=f.row(0.)['omega'])


def turn(f):
    r=brentq(lambda r:f.g.at(r,1)[0],0,f.rf)
    return f.row(r)

def run():
    OUT.mkdir(exist_ok=True)
    g=Geometry(config['main']['params'])
    fine=Geometry(config['refined']['params'],.002,-10.)
    v=Geometry(np.zeros(3))
    f=Flight(g)
    FF=Flight(fine,.6,.001)
    vac=Flight(Vacuum())
    vn=Flight(v)
    speeds=[Flight(g,.3),f,Flight(g,.85)]
    rs=np.r_[np.linspace(f.r0,0,301)[:-1],np.linspace(0,f.rf,601)]
    write('flight.csv',[f.row(r) for r in rs])
    write('landmarks.csv',[dict(case=lab,**h.row(h.g.radius(z)))
        for lab,h in [('P',s) for s in speeds]+[('P_refined',FF),('vacuum',vac),('vacuum_numeric',vn)]
        for z in levels])
    write('comparison.csv',[dict(case=k,**h.row(h.g.radius(z)))
            for z in np.linspace(.8,2,601) for k,h in [('P',f),('vacuum',vac)]])
    def compare(a,b):
        diff=[{k:abs(val-B[k]) for k,val in A.items()} for z in np.linspace(.8,2,241)
               for A,B in [(a.row(a.g.radius(z)),b.row(b.g.radius(z)))]]
        return {k:max(row[k] for row in diff) for k in diff[0]}
    diagnostics=dict(platform=platform.platform(),python=platform.python_version(),
        scipy=scipy.__version__,numpy=np.__version__,mass_squared=model.MASS,
        E=f.E,photon_E=f.photon,geometry=g.checks,refined_geometry=fine.checks,
        vacuum_geometry=v.checks,vacuum_comparison=compare(vn,vac),refinement=compare(f,FF),
        independent_max=np.max([abs(h.independent(r)-h.path(r)[:5])
                    for z in levels for h in speeds+[vac,FF] for r in [h.g.radius(z)]],axis=0).tolist(),
        group=[cloud(f,d,rs,d==1e-4) for d in [1e-4,5e-5]],photon=light(f,rs),
        minimum_frequency=turn(f),minimum_refined=turn(FF))
    (OUT/'checks.json').write_text(json.dumps(diagnostics,indent=2,allow_nan=False)+'\n')
    for name in ['refinement','vacuum_comparison','independent_max','group','photon','minimum_frequency']:
        print(name,diagnostics[name])
    assert diagnostics['group'][0]['max_separation_error']<1e-7
    assert diagnostics['group'][1]['max_separation_error']<.4*diagnostics['group'][0]['max_separation_error']
    assert max(diagnostics['independent_max'])<1e-7
    assert max(diagnostics['refinement'].values())<1e-5 and max(diagnostics['vacuum_comparison'].values())<1e-5
    assert max(diagnostics['photon'][k] for k in ('null_error','straight_r_error','constant_v_error'))<1e-11
    assert abs(f.row(0.)['omega']-.8)<1e-12
    return f,speeds

if __name__=='__main__':
    run()

