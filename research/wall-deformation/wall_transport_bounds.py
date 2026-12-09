"""Certify finite-window averages, including every unresolved Dirichlet mode."""
import argparse
from fractions import Fraction as F

import initial_packet_weights as base
from flint import acb, arb, ctx
from check_height_current import intersection, subtract
from height_current import Detector, root_upper, symmetric
from height_current_spectrum import HIGH, LOW, interval, out, write_or_check
from packet_scattering import UPPER_DIR, amplitudes, published
from phase_packet_weights import FIRST
from phase_published_modes import PHASE, RECORDS, real
from two_detector_balance import load_lines
from wall_transport import OUT, PACKETS, WINDOWS


def positive(v):
    a,b = base.bounds(v)
    assert b>=0
    return interval((max(F(0),a),b))


def spectral_boxes(sign):
    raw = [row for f in (LOW,RECORDS,HIGH) for row in base.load(f)["rows"]]
    assert [row["nspec"] for row in raw]==list(range(1,len(raw)+1))
    assert all(row["symmetry"] in (0,1) and F(row["dr"])>=0 for row in raw)
    assert all(F(l["r"])+F(l["dr"]) < F(u["r"])-F(u["dr"]) for l,u in zip(raw,raw[1:]))
    assert len(published())>=41
    levels = []
    for row in published()[:41]:
        r = real(row["r"])+symmetric(real(row["dr"]))
        lam = r*r+arb(1)/4
        # Nested domains between the modular domain and a vertical stretch.
        k = 1+F(sign,440)
        levels.append(lam*interval((min(1,k*k),max(1,k*k))))
    return levels


def geometric_modes(sign,grid):
    prefix = "witness" if grid=="fine" else "witness_"+grid
    data = base.load(OUT/f"{prefix}_{sign:+d}.json")
    assert data["candidate_sha256"] == base.digest(OUT/f"{grid}_{sign:+d}.npz")
    bands = spectral_boxes(sign)
    assert all(a<b for a,b in zip(bands,bands[1:]))
    norms,dist,r,errors,shifts = [],[],[],[],[]
    for j,rb in enumerate(data["r"]):
        n = interval(data["norm2"][j]).sqrt()
        shift = interval(rb)**2+arb(1)/4
        delta = root_upper(interval(data["residual2"][j]))/n
        gap = bands[j+1].lower()-shift.upper()
        if j:
            gap = min(gap,shift.lower()-bands[j-1].upper())
        assert delta < gap, (sign,j,delta,gap)
        lam = bands[j].intersection(shift+symmetric(delta))
        bands[j]=lam
        errors.append(delta)
        shifts.append(shift)
        r.append((lam-arb(1)/4).sqrt())
        norms.append(n)
    for j,(shift,delta) in enumerate(zip(shifts,errors)):
        gap = bands[j+1].lower()-shift.upper()
        if j:
            gap=min(gap,shift.lower()-bands[j-1].upper())
        s=(delta/gap).upper()
        assert s<1
        dist.append((s*(2/(1+(1-s*s).sqrt())).sqrt()).upper())
    B = []
    for i in range(len(r)):
        row = []
        for j in range(len(r)):
            q = interval(data["cap"][max(i,j)][min(i,j)])/(norms[i]*norms[j])
            v = q+symmetric(dist[i]+dist[j])
            row.append(v.intersection(interval((0,1) if i==j else (F(-1,2),F(1,2)))))
        B.append(row)
    c = {}
    for name,k in PACKETS.items():
        coeff = []
        for j,d in enumerate(dist):
            re = interval(data["overlaps"][0 if k==0 else 1][j])/norms[j]+symmetric(d)
            im = arb(0) if k==0 else interval(data["overlaps"][2][j])/norms[j]+symmetric(d)
            coeff.append(acb(re,-im if k>0 else im))
        c[name]=coeff
    return r,B,c,(bands[-1]-arb(1)/4).sqrt().lower(),dist


def average(r,B,c,floor,moments,window):
    a,b = window
    n = len(c)
    weight = [abs(z)**2 for z in c]
    norm_low = sum(w*v for w,v in zip(weight,r))
    T = positive(1-sum(weight))
    m2 = positive(real(moments["mean_frequency_squared_exact"])-sum(w*v**2 for w,v in zip(weight,r)))
    m4 = positive(real(moments["mean_frequency_fourth_exact"])-sum(w*v**4 for w,v in zip(weight,r)))
    maxm = root_upper(T*m2)
    lower = max((floor*T).lower(),(m2.lower()**3/m4.upper()).sqrt().lower())
    excess = (m2-floor**2*T).lower()
    if excess>0:
        rms = ((m4-floor**2*m2).upper()/excess).sqrt().upper()
        lower=max(lower,(floor*T+excess/(floor+rms)).lower())
    m1 = interval((base.bounds(lower)[0],base.bounds(maxm)[1]))
    val = sum(weight[j]*r[j]*B[j][j] for j in range(n))
    cross = arb(0)
    for j in range(n):
        rj = r[j]
        for k in range(j+1,n):
            beat = r[k]-rj
            assert beat>0
            phase = acb(0,beat*(a+b)/2).exp()
            kernel = phase*((beat*(b-a)/2).sinc())
            val += ((c[j].conjugate()*c[k]*kernel).real*(rj+r[k])*B[j][k])
        outside = root_upper(B[j][j]-sum(B[j][k]**2 for k in range(n)))
        assert floor>rj
        cross += abs(c[j])*outside*(floor+rj)/(floor-rj)
    cross = (2*root_upper(T)*cross/(b-a)).upper()
    norm = norm_low+m1
    assert norm>0
    # For fixed other quantities the shared-tail rational expression is
    # monotone in M1, so its extrema occur at one of the two endpoints.
    part = val+symmetric(cross+maxm/2)
    full = ((part+m1.lower()/2)/(norm_low+m1.lower())).union(
           (part+m1.upper()/2)/(norm_low+m1.upper()))
    return dict(full=out(full),resolved_over_own_charge=out(val/norm_low),
                omitted_charge=out(m1/norm),cross_error_upper=out(cross/norm)[1],
                tail_self_radius_upper=out(maxm/(2*norm))[1])


def calculate():
    ctx.prec=160
    moments={k:base.load(FIRST if k=="original" else PHASE) for k in PACKETS}
    sources={}
    domains = {"lower":-1,"modular":0,"raised":1}
    grids = ("fine","refined","deep")
    for label in [f"{grid}_{domain}" for grid in grids for domain in domains]+["published","published_control"]:
        if not label.startswith("published"):
            grid,domain = label.split("_")
            r,B,c,floor,d = geometric_modes(domains[domain],grid)
        else:
            data=load_lines(UPPER_DIR,True,label.endswith("control"))
            det=Detector(data)
            r,B=det.r,det.b
            c={k:amplitudes(det.rows,k) for k in PACKETS}
            floor=real(data["next_r_lower"])
            d=[]
        cases={}
        for n in (16,20,24,28,32,36,40):
            floor_n=r[n].lower() if n<len(r) else floor
            cases[str(n)]={name:[average(r[:n],B,v[:n],floor_n,moments[name],w) for w in WINDOWS]
                           for name,v in c.items()}
        sources[label]=dict(cases=cases,mode_distance_upper=[out(q)[1] for q in d])
    final,shifts={},{}
    for name in PACKETS:
        rows=[]
        differences=[]
        for i,w in enumerate(WINDOWS):
            row={}
            for tag in domains:
                labels = [f"{g}_{tag}" for g in grids]
                if tag=="modular":
                    labels+=["published","published_control"]
                    for n in sources["published"]["cases"]:
                        intersection(*(sources[l]["cases"][n][name][i]["resolved_over_own_charge"] for l in labels))
                row[tag]=intersection(*(cut[name][i]["full"] for lab in labels
                                        for cut in sources[lab]["cases"].values()))
            rows.append(row)
            diff = {tag:subtract(row[tag],row["modular"]) for tag in ("lower","raised")}
            diff["raised_minus_lower"] = subtract(row["raised"],row["lower"])
            differences.append(diff)
        for tag in domains:
            intersection(rows[0][tag],out((interval(rows[1][tag])+interval(rows[2][tag]))/2))
        final[name]=rows
        shifts[name]=differences
    inputs=[FIRST,PHASE,LOW,RECORDS,HIGH,*sorted(UPPER_DIR.glob("traces*.json"))]
    return dict(windows=[list(w) for w in WINDOWS],full=final,
                differences=shifts,spectral_witnesses=sources,
                protocol_sha256=base.digest("wall_transport_protocol.txt"),
                inputs={str((base.ROOT/p).relative_to(base.ROOT)):base.digest(p) for p in inputs},
                witness_sha256={p.name:base.digest(p) for p in sorted(OUT.glob("witness*.json"))})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=calculate()
    write_or_check(OUT/"certificate.json",result,args.check)
    for name in PACKETS:
        print(name,result["full"][name][0],result["differences"][name][0])
