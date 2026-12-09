"""Bound sharp DeWitt current and finite-time charge transport at y=3/2."""
import argparse
from fractions import Fraction as F
from functools import lru_cache
from math import comb

import initial_packet_weights as base
from flint import acb, arb, ctx
from height_current_spectrum import DIR, EXT, H, interval, out, write_or_check
from phase_published_modes import real

TIMES = (F(0),F(1,8),F(1,4),F(1,2),F(1))


def dot(a,b):
    return sum((x.conjugate()*y for x,y in zip(a,b)),acb(0))


def length2(a):
    return dot(a,a).real


def symmetric(radius):
    assert radius >= 0
    return arb(0,radius.upper())


def root_upper(x):
    assert x.upper()>=0
    return x.upper().sqrt().upper()


def apply(matrix,x):
    return [sum((a*b for a,b in zip(row,x)),acb(0)) for row in matrix]


class Detector:
    def __init__(self,data):
        self.rows=data["modes"]
        self.r=[interval(m["r"]) for m in self.rows]
        self.u=[[interval(v) for v in m["u"]] for m in self.rows]
        self.dy=[[interval(v) for v in m["dy"]] for m in self.rows]
        self.e0=[real(m["u_tail_sup"]) for m in self.rows]
        self.e1=[real(m["dy_tail_sup"]) for m in self.rows]
        self.b=[[arb(0) for _ in self.rows] for _ in self.rows]
        self.w=[[arb(0) for _ in self.rows] for _ in self.rows]
        for i,m in enumerate(self.rows):
            self.b[i][i]=interval(m["cap"])
            for j in range(i):
                w=sum((v*z-y*t for v,z,y,t in zip(self.u[i],self.dy[j],self.u[j],self.dy[i])),arb(0))/4
                w+=symmetric((self.e0[i]*self.e1[j]+self.e0[j]*self.e1[i])/2)
                self.w[i][j],self.w[j][i]=w,-w
                self.b[j][i]=self.b[i][j]=w/(self.r[j]**2-self.r[i]**2)

    def cap_residual(self,v):
        return region_residual(self.b,v)

    def instantaneous(self,c):
        line=apply(zip(*self.u),c)
        derivative=apply(zip(*self.dy),c)
        error_u=sum(abs(z)*e for z,e in zip(c,self.e0))
        error_d=sum(abs(z)*e for z,e in zip(c,self.e1))
        direct=-dot(line,derivative).imag/4+symmetric(error_u*error_d/2)
        pairs=-sum((self.w[i][j]*(c[i].conjugate()*c[j]).imag
                    for i in range(len(c)) for j in range(i+1,len(c))),arb(0))
        assert direct.overlaps(pairs)
        return (direct.intersection(pairs),
                root_upper(length2(line))/2+error_u,
                root_upper(length2(derivative))/2+error_d)


@lru_cache(None)
def upper_collar_constants(precision):
    # A wider slab, [1,5/2], stays in the full-width part of the billiard.
    # Bound all multiplier norms on a cover, including both endpoints.
    assert ctx.prec==precision
    h,width=F(7,4),F(3,4)
    constants=[arb(0) for _ in range(5)]
    for k in range(256):
        s=real(F(k,128)-1).union(real(F(k+1,128)-1))
        y=real(h)+real(width)*s
        sin,cos=s.sin_cos_pi()
        eta=(1+cos)/2
        d=-arb.pi()*sin/real(2*width)
        dd=-arb.pi()**2*cos/real(2*width**2)
        for i,v in enumerate((y*eta,-y*y*eta*dd,eta/y,abs(d),y*abs(dd))):
            constants[i]=max(constants[i],v.upper())
    return constants


def tail_traces(T,m2,m4,height=H):
    # v=ηH, η=cos²(π(y-h)) on |y-h|<=1/2. The full-width straight strip
    # permits Fourier transformation in y and a sine series in x.
    energy=m2+T/4
    a_norm=root_upper(m4+m2/2+T/16)
    top=height+F(1,2)
    norm_v=real(height+F(1,4))*root_upper(T)
    norm_vy=root_upper(energy+real(2*top**2)*arb.pi()**2*T)
    norm_vyy=real(1/(height-F(1,4)))*a_norm+2*arb.pi()*root_upper(energy)+real(2*top)*arb.pi()**2*root_upper(T)
    value,derivative=root_upper(norm_v*norm_vy),root_upper(norm_vy*norm_vyy)
    if height==F(7,4):
        c0,c1,c2,c3,c4=upper_collar_constants(ctx.prec)
        vy=root_upper(energy+c1*T)
        vyy=c2*a_norm+2*c3*root_upper(energy)+c4*root_upper(T)
        value=min(value,root_upper(c0*root_upper(T)*vy))
        derivative=min(derivative,root_upper(vy*vyy))
    return value,derivative


def initial_cap_mass(height):
    # Unit packet mass density in y is 630 (y-1)^4 (2-y)^4.
    assert 1<=height<=2
    return 630*sum((-1)**j*comb(4,j)*(1-(height-1)**(5+j))/F(5+j) for j in range(5))


def initial_flux(height,name):
    magnitude=4*630*height*(height-1)**4*(2-height)**4
    return {"original":F(0),"toward":magnitude,"away":-magnitude}[name]


def region_residual(matrix,v):
    bv=apply(matrix,v)
    return root_upper(dot(v,bv).real-length2(bv))


def initial_region_charge(mass,c,d,rc,carrier,velocity_error):
    dc=root_upper(real(mass)-length2(d))
    return dot(d,rc).real+carrier*(real(mass)-dot(d,c).real)+symmetric(dc*velocity_error)


def region_charge(matrix,v,rv,carrier,velocity_error,T,m1,m2):
    low=dot(v,apply(matrix,rv)).real
    cross=(root_upper(T)*region_residual(matrix,[a+carrier*b for a,b in zip(rv,v)])+
           velocity_error*region_residual(matrix,v))
    return low,low+m1/2+symmetric(cross+root_upper(T*m2)/2)


def packet(det,summary,name,height=H):
    key="plain" if name=="original" else "phase"
    def vector(field):
        v=[acb(*(interval(w) for w in row[field])) for row in det.rows]
        return [z.conjugate() for z in v] if name=="away" else v
    c=vector(key)
    d=vector(key+"_cap")
    r=det.r
    tail=summary[key]["final"]
    T,m1,m2,m4=(interval(tail[k]) for k in ("remaining_spatial","remaining_frequency_first_moment",
                                            "remaining_frequency_second_moment","remaining_frequency_fourth_moment"))
    L1=sum(rr*abs(z)**2 for rr,z in zip(r,c))
    total=L1+m1
    assert total>0
    a,b=tail_traces(T,m2,m4,height)
    carrier=arb(35) if len(c)==20 else (m1.lower()/T.upper()).mid()
    velocity_error=root_upper(m2-2*carrier*m1+carrier**2*T)
    rc=[rr*z for rr,z in zip(r,c)]
    q0low=dot(c,apply(det.b,rc)).real
    q0=initial_region_charge(initial_cap_mass(height),c,d,rc,carrier,velocity_error)
    exact0=real(initial_flux(height,name))
    results=[]
    for time in TIMES:
        v=[z*acb(0,rr*real(time)).exp() for z,rr in zip(c,r)]
        rv=[rr*z for z,rr in zip(v,r)]
        finite,u_norm,d_norm=det.instantaneous(v)
        reverse=[z.conjugate()*acb(0,-rr*real(time)).exp() for z,rr in zip(c,r)]
        assert finite.overlaps(-det.instantaneous(reverse)[0])
        flux_error=u_norm*b+d_norm*a+a*b
        all_j=finite+symmetric(flux_error)
        if not time:
            assert all_j.contains(exact0)
            all_j=exact0
        qlow,qt=region_charge(det.b,v,rv,carrier,velocity_error,T,m1,m2)
        transport=qt-q0 if time else arb(0)
        low_transport=qlow-q0low if time else arb(0)
        # Independently integrate the twenty-mode Wronskians in time.
        integrated=arb(0)
        for i in range(len(c)):
            for j in range(i+1,len(c)):
                beat=r[j]-r[i]
                kernel=(acb(0,beat*real(time)).exp()-1)/acb(0,beat)
                integrated-=det.w[i][j]*(c[i].conjugate()*c[j]*kernel).imag
        assert integrated.overlaps(low_transport)
        k=str(len(c))
        result=dict(time=str(time),J=out(all_j/total),transport=out(transport/total))
        result["J"+k]=out(finite/total)
        result["J_minus_J"+k]=out((all_j-finite)/total) if not time else out(symmetric(flux_error)/total)
        result["transport"+k]=out(low_transport/total)
        result["transport_minus_"+k]=out((transport-low_transport)/total)
        results.append(result)
    return dict(raw_initial_flux=str(initial_flux(height,name)),
                full_charge=out(total),unresolved_field_trace_norm_upper=out(a)[1],
                unresolved_derivative_trace_norm_upper=out(b)[1],samples=results)


def forty_tail(det,floor):
    from phase_packet_weights import FIRST
    summary={}
    for key,record in (("plain",FIRST),("phase","results_phase_packet/first_eight.json")):
        low=base.load(record)
        modes=[]
        for m,r in zip(det.rows,det.r):
            c=acb(*(interval(w) for w in m[key]))
            w=base.bounds((c.conjugate()*c).real)
            assert w[0]>0
            modes.append((w,base.bounds(r),base.bounds(r*r),{}))
        summary[key]={"final":base.norm_budget(modes,floor**2+F(1,4),
                        F(low["mean_frequency_squared_exact"]),F(low["mean_frequency_fourth_exact"]))}
    return summary


def calculate(control=False,higher=False):
    ctx.prec=256
    filename="traces_control.json" if control else "traces.json"
    data=base.load(DIR/filename)
    if higher:
        extra="traces_higher"+("_control" if control else "")+".json"
        more=base.load(DIR/extra)
        assert data["retained"]==more["retained"]
        data["modes"]+=more["modes"]
    assert [m["mode"] for m in data["modes"]]==list(range(1,len(data["modes"])+1))
    det=Detector(data)
    summary=forty_tail(det,F(more["next_r_lower"])) if higher else base.load(EXT)["summary"]
    assert F(604800,960)*H**2*(H-1)**4*(2-H)**4*4/H==F(945,64)
    rows={name:packet(det,summary,name) for name in ("original","toward","away")}
    result=dict(height=str(H),times=list(map(str,TIMES)),packets=rows,
                traces_sha256=base.digest(DIR/filename),extension_sha256=base.digest(EXT))
    if higher:
        result["higher_traces_sha256"]=base.digest(DIR/extra)
        result["remaining_moments"]={key:{k:v for k,v in s["final"].items() if k.startswith("remaining")}
                                     for key,s in summary.items()}
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--control",action="store_true")
    args.add_argument("--check",action="store_true")
    args.add_argument("--higher",action="store_true")
    par=args.parse_args()
    result=calculate(par.control,par.higher)
    filename="current"+("_higher" if par.higher else "")+("_control" if par.control else "")+".json"
    write_or_check(DIR/filename,result,par.check)
    for name,packet_result in result["packets"].items():
        for row in packet_result["samples"]:
            k="40" if par.higher else "20"
            print(name,row["time"],*(tuple(round(float(z),5) for z in row[key])
                                      for key in ("J"+k,"J","transport"+k,"transport")))
