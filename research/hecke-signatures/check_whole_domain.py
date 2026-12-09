"""Coverage, boundary, holdout and independent-quadrature checks for full T_2.

The floating checks corroborate the certificate; they do not certify digits.
Run after both commands listed in whole_domain_log.txt.
"""
import copy,hashlib,json
from fractions import Fraction
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import legval2d
from scipy.special import roots_legendre
from certify_quasimode import arb,ctx,fmpq,fmpq_mpoly_ctx,polynomial
from flint import acb
from certify_whole_domain import PATCHES,verify_partition,height,coords,mul
from maass_experiment import pullback


def frac(pair):return Fraction(int(pair[0]),int(pair[1]))
def ball(s):return arb(s.strip('[]'))
def bounds(record,prefix):return frac(record[prefix+'_lower_exact']),frac(record[prefix+'_upper_exact'])
def overlap(a,b):return max(a[0],b[0])<=min(a[1],b[1])
def hf(name,x):
    if name=='Y':return x*0+5
    if name=='Y2':return x*0+2.5
    return np.sqrt({'g':1-x*x,'a':4*x-x*x,'b':4-x*x,
                    'c':3-2*x-x*x,'d':3+2*x-x*x}[name])


def boundary_checks(candidate):
    u,_,_,_=polynomial(candidate)  # Rechecks every exact source-wall factor.
    pc=fmpq_mpoly_ctx.get(('x','y'),'lex');x,y=pc.gens();q=x*x+y*y;r=(1-x)**2+y*y
    tests=[
      ('upward_fold_left',(2,0,0,1),'half',4*x-1),
      ('upward_fold_right',(2,-1,0,1),'half',4*x-1),
      ('upward_cutoff_left',(2,0,0,1),'cutoff',2*y-5),
      ('upward_cutoff_right',(2,-1,0,1),'cutoff',2*y-5),
      ('down0_fold_untranslated',(0,-2,1,0),'half',q-4*x),
      ('down0_fold_translated',(1,-2,1,0),'half',q-4*x),
      ('down0_circle_inverted',(0,-2,1,0),'circle',q-4),
      ('down0_circle_direct',(1,0,0,2),'circle',q-4),
      ('down1_fold_untranslated',(0,-2,1,-1),'half',q-3+2*x),
      ('down1_fold_translated',(-1,-1,1,-1),'half',q-3+2*x),
      ('down1_circle_inverted',(0,-2,1,-1),'circle',r-4),
      ('down1_circle_direct',(1,-1,0,2),'circle',r-4)]
    records=[]
    for name,M,kind,boundary in tests:
        a,b,c,d=M;D=(c*x+d)**2+c*c*y*y
        X=(a*x+b)*(c*x+d)+a*c*y*y;Y=(a*d-b*c)*y
        wall={'half':4*X*X-D*D,'circle':X*X+Y*Y-D*D,'cutoff':Y-5*D}[kind]
        assert wall % boundary==0,name
        records.append(dict(name=name,target_wall=kind,source_boundary=str(boundary),exact_zero=True))
    assert u.subs({'x':fmpq(0)})==0 and u.subs({'x':fmpq(1,2)})==0
    assert u%(q-1)==0 and u.subs({'y':fmpq(5)})==0
    assert u.derivative(1).subs({'y':fmpq(5)})==0
    # Principal sqrt is not analytic across its negative-real cut; rejection
    # is essential even though each real patch radicand is positive.
    assert not height('g',acb(2)).is_finite()
    px,py=coords((0,-2,1,0),acb(0,1),acb(1))
    assert not px.is_finite() and not py.is_finite()
    return records


def main():
    out=Path('results_whole_domain');ctx.prec=768
    base=json.loads((out/'certificate.json').read_text())
    reverse=json.loads(Path('results_whole_domain_reverse/certificate.json').read_text())
    pilot=json.loads(Path('results_whole_domain_pilot/certificate.json').read_text())
    path=Path(base['candidate']);candidate=json.loads(path.read_text())
    assert base['candidate_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    for run in [base,reverse]:
        assert run['candidate_sha256']==base['candidate_sha256']
        assert run['verifier_sha256']==hashlib.sha256(Path('certify_whole_domain.py').read_bytes()).hexdigest()
        for name,digest in run['helper_hashes'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
        lo,hi=map(Fraction,run['coefficient_interval']);ql,qh=bounds(run,'expectation')
        error=frac(run['spectral_error_upper_exact'])
        assert lo<=ql-error and hi>=qh+error
        assert lo<=frac(run['coefficient_lower_exact']) and hi>=frac(run['coefficient_upper_exact'])
    assert base['coefficient_interval']==reverse['coefficient_interval']
    assert overlap(bounds(base,'expectation'),bounds(reverse,'expectation'))
    assert overlap(bounds(base,'expectation'),bounds(pilot,'expectation'))
    patches={p['name']:p for p in base['patch_integrals']}
    for other in [reverse,pilot]:
        for p in other['patch_integrals']:assert overlap(bounds(p,'integral'),bounds(patches[p['name']],'integral'))
    pairs=[('up_left','down0_direct'),('up_right','down1_direct'),
           ('down0_invert_translate','down1_invert')]
    for first,second in pairs:assert overlap(bounds(patches[first],'integral'),bounds(patches[second],'integral'))
    verify_partition(PATCHES)
    I=(1,0,0,1);S=(0,-1,1,0);Tm=(1,-1,0,1);Tp=(1,1,0,1)
    initial_matrices={'2z':(2,0,0,1),'z/2':(1,0,0,2),'(z+1)/2':(1,1,0,2)}
    words=[[],[Tm],[S],[S,Tp],[S],[],[Tm,S,Tm],[Tm,S],[Tm]]
    for patch,word in zip(PATCHES,words):
        M=initial_matrices[patch['term']]
        for generator in word:M=mul(generator,M)
        assert M==tuple(patch['matrix'])
    controls=[]
    def reject(name,modified):
        try:verify_partition(modified)
        except ValueError as exc:controls.append(dict(name=name,rejection=str(exc)))
        else:raise AssertionError('Invalid coverage accepted: '+name)
    for i,p in enumerate(PATCHES):reject('omitted_'+p['name'],copy.deepcopy(PATCHES[:i]+PATCHES[i+1:]))
    reject('duplicate_patch',copy.deepcopy(PATCHES+[PATCHES[3]]))
    p=copy.deepcopy(PATCHES);p[1]['sign']=1;reject('wrong_odd_sign',p)
    p=copy.deepcopy(PATCHES);p[7]['matrix']=[0,-2,1,0];reject('wrong_matrix',p)
    p=copy.deepcopy(PATCHES);p[3]['high']='b';reject('wrong_curve',p)
    p=copy.deepcopy(PATCHES);p[0]['high']='Y';reject('crossed_target_cutoff',p)
    boundaries=boundary_checks(candidate)

    c=np.array(candidate['states'][0]['coefficients']).reshape(candidate['nx'],candidate['ny'])
    assert all(Fraction(float(v))==frac(q) for v,q in zip(c.ravel(),candidate['states'][0]['coefficient_rationals']))
    Y=float(candidate['Y']);bottom=float(Fraction(candidate['y_basis_bottom']))
    def original(z):
        values=np.zeros(len(z));mask=z.imag<=Y;x=z.real[mask];y=z.imag[mask]
        pp=legval2d(4*x-1,(2*y-Y-bottom)/(Y-bottom),c)
        values[mask]=x*(.5-x)*(x*x+y*y-1)*(Y-y)**2*pp
        return values
    def extension(z):
        reduced=pullback(z)
        return np.sign(reduced.real)*original(np.abs(reduced.real)+1j*reduced.imag)
    def initial(term,z):return {'2z':2*z,'z/2':z/2,'(z+1)/2':(z+1)/2}[term]
    quadrature=[];holdouts=[];samples={};rng=np.random.default_rng(2026112907)
    for nx,nt in [(49,79),(72,112)]:
        sx,wx=roots_legendre(nx);st,wt=roots_legendre(nt);totals=[];patch_differences=[]
        for p in PATCHES:
            a,b=map(lambda s:float(Fraction(s)),p['x']);x=(a+b)/2+(b-a)/2*sx[:,None]
            low=hf(p['low'],x);jac=hf(p['high'],x)-low;y=low+(st[None,:]+1)/2*jac
            z=(x+1j*y).ravel();weight=(wx[:,None]*wt[None,:]*(b-a)/4*jac/y**2).ravel()
            value=float(np.sum(weight*original(z)*extension(initial(p['term'],z))))
            diff=abs(value-float(ball(patches[p['name']]['integral_ball'])))
            assert diff<1e-11,(p['name'],diff)
            totals.append(value);patch_differences.append(dict(name=p['name'],value=value,difference=diff))
        # A separate whole-domain mass grid, not the certified moment formulas.
        x=(sx[:,None]+1)/4;low=np.sqrt(1-x*x);jac=5-low;y=low+(st[None,:]+1)/2*jac
        z=(x+1j*y).ravel();weight=(wx[:,None]*wt[None,:]/8*jac/y**2).ravel()
        mass=float(np.sum(weight*original(z)**2));q=sum(totals)/np.sqrt(2)/mass
        assert abs(mass-float(ball(base['full_norm_ball'])))<1e-11
        assert abs(q-float(ball(base['expectation_ball'])))<1e-11
        quadrature.append(dict(orders=[nx,nt],patches=patch_differences,full_norm=mass,
             expectation=q,difference=abs(q-float(ball(base['expectation_ball'])))))
    for p in PATCHES:
        a,b=map(lambda s:float(Fraction(s)),p['x']);x=rng.uniform(a,b,256)
        y=hf(p['low'],x)+rng.uniform(0,1,256)*(hf(p['high'],x)-hf(p['low'],x));z=x+1j*y
        xx,yy=coords(p['matrix'],x,y);fixed=p['sign']*original(p['sign']*xx+1j*yy)
        general=extension(initial(p['term'],z));diff=float(np.max(abs(fixed-general)))
        assert diff<1e-9
        samples[p['name']]=z;holdouts.append(dict(name=p['name'],points=256,maximum_difference=diff))
    # Numerical coverage of exact-zero regions is corroboration only.
    z=rng.uniform(0,.5,256)+1j*rng.uniform(2.5,5,256)
    assert np.all(extension(2*z)==0);samples['upward_zero']=z
    z=rng.uniform(0,.5,256)+1j*rng.uniform(5,9,256)
    assert np.all(original(z)==0);samples['source_zero']=z
    np.savez(out/'independent_points.npz',**samples)
    lo,hi=map(Fraction,base['coefficient_interval']);old=json.loads(Path('results_inversion/prime_2.json').read_text())
    oldlo,oldhi=map(Fraction,old['coefficient_interval']);assert oldlo<lo<hi<oldhi
    q=quadrature[-1]['expectation'];assert not float(lo)<=q*np.sqrt(2)<=float(hi)
    assert all(not float(lo)<=q-float(ball(p['integral_ball']))/np.sqrt(2)<=float(hi)
               for p in base['patch_integrals'])
    # Reference comparison is deliberately last and is never construction input.
    reference=json.loads(Path('results/operator_prime_signatures.json').read_text())['states'][0]['primes'][0]
    assert reference['prime']==2 and lo<Fraction(reference['coefficient'])<hi
    refined=[]
    for directory in [out,Path('results_whole_domain_reverse')]:
        r=json.loads((directory/'spectral_refinement.json').read_text())
        assert r['source_sha256']==hashlib.sha256((directory/'certificate.json').read_bytes()).hexdigest()
        assert r['verifier_sha256']==hashlib.sha256(Path('refine_whole_domain.py').read_bytes()).hexdigest()
        source=json.loads((directory/'certificate.json').read_text());t=frac(source['projection_squared_bound_exact'])
        # A wholly rational outward check, using a rational upper bound on
        # 3/sqrt(2) whose square comparison is exact. No ball arithmetic here.
        M=Fraction('2.121320343559643');assert M>0 and M*M>=Fraction(9,2) and 0<=t<1
        ql,qh=bounds(source,'expectation');rl,rh=map(Fraction,r['coefficient_interval'])
        assert -M<ql<qh<M and rl<=(ql-M*t)/(1-t) and rh>=(qh+M*t)/(1-t)
        assert rl<=frac(r['coefficient_lower_exact']) and rh>=frac(r['coefficient_upper_exact'])
        assert lo<rl<rh<hi and rl<Fraction(reference['coefficient'])<rh
        refined.append(r)
    assert refined[0]['coefficient_interval']==refined[1]['coefficient_interval']
    record=dict(status='all checks passed',candidate_sha256=base['candidate_sha256'],
        scope='Computer-assisted certificate corroboration; no independent human or formal audit.',
        final_reverse_intervals_identical=True,all_nine_patch_intervals_overlap_in_three_runs=True,
        exact_outward_rounding=True,all_nine_matrix_words_checked=True,
        paired_integral_identities=pairs,exact_boundary_checks=boundaries,
        rejected_coverage_controls=controls,analytic_branch_cut_and_pole_rejected=True,
        independent_real_quadrature=quadrature,seed=2026112907,holdouts=holdouts,
        zero_region_samples_each=256,missing_patch_and_normalization_controls_detected=True,
        coefficient_interval=base['coefficient_interval'],width_exact=str(hi-lo),
        width_improvement_over_local=float((oldhi-oldlo)/(hi-lo)),
        posthoc_old_numerical_coefficient=reference['coefficient'],posthoc_inside_interval=True,
        normalization_refinement=dict(coefficient_interval=refined[0]['coefficient_interval'],
          width_exact=refined[0]['width_exact'],width_improvement_over_local=refined[0]['width_improvement_over_local'],
          reverse_result_identical=True,independent_exact_rational_bound_check=True,
          posthoc_old_numerical_coefficient_inside=True))
    (out/'validation.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(status=record['status'],final_result=record['normalization_refinement'],
          rejected_partition_controls=len(controls),boundary_interfaces_checked=len(boundaries),
          random_branch_holdouts=sum(p['points'] for p in holdouts)),indent=2))


if __name__=='__main__':main()
