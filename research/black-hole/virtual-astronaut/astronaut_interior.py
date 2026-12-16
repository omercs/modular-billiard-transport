"""Exploratory extension. Integrate clocks directly in the original harmonic gauge."""
from astronaut_metric import *
from scipy.special import logsumexp

def point(sol,fun):
    return brentq(lambda t:fun(sol.sol(t)),0,sol.t[-1],xtol=1.e-14)

def span(sol,lo,hi,energy,order):
    """Log Gauss-Legendre quadrature per accepted step. Returns natural log increments."""
    x,w=leggauss(order)
    edges=np.r_[lo,sol.t[(sol.t>lo)&(sol.t<hi)],hi]
    h=np.diff(edges)/2
    ts=edges[:-1,None]+(x+1)*h[:,None]
    state=sol.sol(ts.ravel())
    b=state[:3]
    logU=.5*np.logaddexp(2*np.log(energy),-2*b[0])
    logdr=np.log((h[:,None]*w).ravel())-b[0]-b.sum(axis=0)-np.log(np.linalg.norm(state[3:6],axis=0))
    return logsumexp(np.vstack((logdr-logU,logdr,logdr-logU-np.logaddexp(np.log(energy),logU))),axis=1)

def endpoint_tides(state,E):
    b,v=state[:3],state[3:6]
    acc=model.eq(state,1)[3:6]
    a2=np.exp(-2*b[0])
    K=a2*np.exp(-sum(b[1:]))
    return np.r_[-(acc[0]+v[0]*sum(v[1:]))*np.exp(2*sum(b)),
        ((E*E+a2)*(-acc[1:]-v[1:]*(v[0]+sum(v)-v[1:]))+v[0]*a2*v[1:])/K**2]

def extend(label,f,order):
    h=config[label]
    p,sh=h['params'],np.array(h['log_c'])
    u=h['u0']
    W=json.loads((P/'P/predictions.json').read_text())
    L=W['groups']['B']['wall']['L']
    assert L==config['Lref']
    sol,first=model.constrained(p,sh,L*1.30,tol=1e-13,u0=u,max_step=h['step'])
    stop=point(first,lambda a:(a[1]+a[2])/2-np.log(2.))
    reversal=brentq(lambda t:first.sol(t)[3],0,stop)
    st=first.sol(reversal)
    E=f.E
    frev=f.photon/(E+np.sqrt(E**2+np.exp(-2*st[0])))
    firstz=np.exp(st[1:3].mean())
    # The unintegrated near-horizon series contributes r=e^(2u0)/2 + O(e^(4u0)).
    smooth=np.exp(2*u)/2*np.array([1/E,1,1/(2*E**2)])
    physical=np.exp(span(first,0,stop,E,order))+smooth
    absolute=np.array([*f.path(0.)[:1],0.,f.path(0.)[1]])+physical
    residual=absolute-np.array([f.path(f.rf)[0],f.rf,f.path(f.rf)[1]])
    z2state=first.sol(stop)
    tidal_error=endpoint_tides(z2state,E)-f.grav(f.rf)[1]
    cut=[point(sol,lambda a:model.scale2(a[:3]+sh)-l*l) for l in [32.,L,L*np.exp(W['window'])]]
    anchor=sol.sol(cut[1])
    field=np.sqrt(3)*abs(anchor[9:])*np.exp(sh-sh.sum())
    expected=np.array(W['groups']['B']['wall']['f'])
    gap=field-expected
    # Positive increments are accumulated separately, never as differences of rounded clocks.
    increments=[span(first,stop,first.t[-1],E,order)]
    increments.extend(span(sol,a,b,E,order) for a,b in zip([0.]+cut[:-1],cut))
    clock=absolute.copy()
    rows=[]
    for name,inc,a in zip(['L10','L32','Hecke_launch','Hecke_end'],increments,
                          [first.sol(first.t[-1])]+[sol.sol(t) for t in cut]):
        clock+=np.exp(inc)
        rows.append(dict(run=label,mark=name,L=model.length(a[:3]+sh),log10_z=a[1:3].mean()/np.log(10),
            proper=clock[0],photon_affine=(clock[1]-f.r0)/f.photon,advanced=clock[2],
            log10_step_proper=inc[0]/np.log(10),log10_step_affine=(inc[1]-np.log(f.photon))/np.log(10),
            omega=f.photon/(E+np.hypot(E,np.exp(-a[0])))))
    diag=dict(run=label,order=order,turn_z=firstz,turn_frequency=frev,
              z2_error_s_r_v=residual.tolist(),z2_tidal_error=tidal_error.tolist(),
              fields=field.tolist(),max_field_error=abs(gap).max(),proper_at_anchor=rows[-2]['proper'],
              log10_window=rows[-1]['log10_step_proper'],
              log10_to_anchor_from_L32=rows[-2]['log10_step_proper'],
              log10_to_anchor_from_L32_alt=(span(sol,cut[0],cut[1],E,order+6)[0]/np.log(10)),
              log10_window_alt=span(sol,cut[1],cut[2],E,order+6)[0]/np.log(10))
    return rows,diag

def direct_test(f):
    """No algebraic constraint recovery, no L=10 restart. Cross-check the tiny interval."""
    d=config['direct']
    shift=np.array(d['log_c'])
    L=config['Lref']
    duration=json.loads((P/'P/predictions.json').read_text())['window']
    full=model.inside(d['params'],shift,L*1.30,u0=d['u0'],tol=d['tol'],max_step=d['step'])
    a,b=[point(full,lambda y:model.scale2(y[:3]+shift)-l*l) for l in [L,L*np.exp(duration)]]
    state=full.sol(a)
    proper=span(full,0.,a,f.E,16)[0]
    elapsed=f.path(0.)[0]+np.exp(2*d['u0'])/(2*f.E)+np.exp(proper)
    # Independent direct-clock integration: rescale the small increment itself,
    # using the local logarithmic rate at the left edge to avoid underflow.
    def lograte(t):
        z=full.sol(t)
        return -z[0]-sum(z[:3])-np.log(np.hypot(f.E,np.exp(-z[0])))-np.log(np.linalg.norm(z[3:6]))
    base=lograte(a)
    sol=solve_ivp(lambda t,y:[np.exp(lograte(t)-base)],(a,b),[0.],method='RK45',
                  rtol=5e-11,atol=1.e-16,max_step=.125)
    assert sol.success
    logwindow=(base+np.log(sol.y[0,-1]))/np.log(10.)
    return dict(run='direct',proper_at_anchor=elapsed,log10_window=logwindow,
        log10_window_gauss=span(full,a,b,f.E,16)[0]/np.log(10),
        field_error=abs(np.sqrt(3)*abs(state[9:])*np.exp(shift-shift.sum())-config['main']['f']).max())

def hecke(speeds):
    W=json.loads((P/'P/predictions.json').read_text())
    B=W['groups']['B']
    rows=[]
    measurements=list(csv.DictReader((P/'measurements.csv').read_text().splitlines()))
    for row in measurements:
        if row['model']!='P' or int(row['prime'])>5 or float(row['D'])!=1: continue
        i=B['names'].index(row['packet'])
        j=W['primes'].index(int(row['prime']))
        assert abs(float(row['initial'])-B['initial'][i][j])<1e-11
        rows.append({k:row[k] for k in ('packet','prime','initial','drift','allowance')})
    assert len(rows)==12
    write('hecke_archive.csv',rows)
    write('independence.csv',[dict(**row,beta=h.beta,proper_horizon=h.row(0.)['proper'],
                               proper_z2=h.row(h.rf)['proper'],volume_z2=h.row(h.rf)['volume'])
                               for row in rows for h in speeds])
    assert B['initial'][0]==B['initial'][1]

def run():
    OUT.mkdir(exist_ok=True)
    g=Geometry(config['main']['params'])
    fine=Geometry(config['refined']['params'],.002,-10)
    speeds=[Flight(g,s) for s in (.30,.60,.85)]
    a,x=extend('main',speeds[1],12)
    b,y=extend('refined',Flight(fine,.60,.001),18)
    hecke(speeds)
    write('interior.csv',a+b)
    direct=direct_test(speeds[1])
    (OUT/'interior_checks.json').write_text(json.dumps([x,y,direct],indent=2,allow_nan=False)+'\n')
    print(x,y,direct)
    assert abs(direct['log10_window']-direct['log10_window_gauss'])<1.e-6
    assert abs(direct['proper_at_anchor']-x['proper_at_anchor'])<1.e-6
    for d in (x,y):
        assert max(map(abs,d['z2_error_s_r_v']))<1.e-8
        assert max(map(abs,d['z2_tidal_error']))<1.e-5
        assert d['max_field_error']<1.e-7
        assert abs(d['log10_window']-d['log10_window_alt'])<1.e-5
    assert abs(x['proper_at_anchor']-y['proper_at_anchor'])<1.e-6
if __name__=='__main__':
    run()

