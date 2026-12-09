"""Independent diagnostics and exact endpoint checks for the enclosure code.

Only Arb plus the documented theorem supplies rigorous norms/enclosures.
mpmath quadrature and new floating quadrature grids are corroborating tests.
"""
import argparse,contextlib,hashlib,io,json
from fractions import Fraction
from pathlib import Path
import mpmath as mp
import numpy as np
from certify_quasimode import (arb,ctx,fmpq,Moments,polynomial,verify,
                              fraction_of_exact_arb)
from polynomial_quasimode import quadrature,components


def exact(pair):return Fraction(int(pair[0]),int(pair[1]))


def main(directory):
    out=Path(directory);rows=json.loads((out/'certified_intervals.json').read_text())
    checks=[];maxi=maxj=0
    for row in rows:
        label=row['label'];path=out/row['candidate'];candidate=json.loads(path.read_text())
        base=json.loads((out/f'state_{label}_certificate.json').read_text())
        assert base['candidate_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
        assert base['verifier_sha256']==hashlib.sha256(Path('certify_quasimode.py').read_bytes()).hexdigest()
        n=exact(base['norm_squared_lower_exact']);r=exact(base['residual_squared_upper_exact'])
        eps=exact(base['radius_exact_dyadic']);center=Fraction(base['mu_rational'])
        assert n>0 and r>=0 and eps>=0 and eps**2*n>=r
        lo,hi=map(Fraction,base['lambda_interval'])
        assert lo<=center-eps and hi>=center+eps
        rlo,rhi=map(Fraction,base['r_interval'])
        assert rlo>0 and rlo*rlo<=center-eps-Fraction(1,4)
        assert rhi*rhi>=center+eps-Fraction(1,4)
        methods=[]
        for precision,method in [(512,'recurrence'),(1024,'recurrence'),(768,'hypergeometric')]:
            with contextlib.redirect_stdout(io.StringIO()):
                other=verify(path,precision,method,row['index'],
                    out/f'check_state_{label}_{precision}_{method}.json')
            assert other['lambda_interval']==base['lambda_interval']
            assert other['r_interval']==base['r_interval']
            methods.append(dict(precision=precision,method=method,rounded_intervals_identical=True))
        maxi=max(maxi,base['maximum_moment_indices'][0]);maxj=max(maxj,base['maximum_moment_indices'][1])
        # A disjoint, denser integration grid, never used to construct/select
        # coefficients. Diagnostic only: this quadrature has no error proof.
        nx=candidate['nx'];ny=candidate['ny'];Y=float(candidate['Y'])
        x,y,w=quadrature(2*nx+29,2*ny+37,Y)
        u,_,_,lap=components(x,y,nx,ny,Y)
        state=candidate['states'][row['index']];c=np.array(state['coefficients'])
        f=np.einsum('qi,i->q',u,c,optimize=False)
        res=np.einsum('qi,i->q',lap,c,optimize=False)-state['mu']*f
        norm=float(np.sum(w/y**2*f*f));resnorm=float(np.sqrt(np.sum(w/y**2*res*res)/norm))
        relative=abs(resnorm-float(eps))/float(eps)
        assert abs(norm-1)<1e-8 and relative<1e-4
        checks.append(dict(label=label,exact_radius_inequality=True,outward_endpoint_checks=True,
            repeated_checks=methods,holdout_quadrature=[2*nx+29,2*ny+37],
            holdout_residual=resnorm,relative_difference_from_ball_residual=relative))

    # Exhaustive cross-check of every moment index that can be used by any
    # selected polynomial, for all three cutoff heights.
    ctx.prec=768;moment_count=0
    for Y in [5,6,7]:
        a=Moments(fmpq(Y),maxi,maxj);b=Moments(fmpq(Y),maxi,maxj,'hypergeometric')
        for i in range(maxi+1):
            for j in range(maxj+1):
                assert a(i,j).overlaps(b(i,j)),(Y,i,j)
                moment_count+=1
    # Direct high-precision integration also checks j=1, where the two ball
    # implementations otherwise share the same logarithmic formula.
    mp.mp.dps=120;direct=[];mom=Moments(fmpq(7),maxi,maxj)
    for i,j in [(0,0),(0,1),(1,1),(maxi,1),(maxi,maxj),(maxi,0),(4,9),(17,32)]:
        if j==1:fun=lambda x:x**i*(mp.log(7)-mp.log(1-x*x)/2)
        else:fun=lambda x:x**i*(mp.mpf(7)**(j-1)-(1-x*x)**(mp.mpf(j-1)/2))/(j-1)
        independent=mp.quad(fun,[0,mp.mpf('.5')])
        ball_mid=mp.mpf(mom(i,j).str(120,radius=False))
        relative=abs(independent-ball_mid)/abs(independent)
        assert relative<mp.mpf('1e-100')
        direct.append(dict(i=i,j=j,relative_difference=mp.nstr(relative,12)))

    candidate=json.loads((out/rows[0]['candidate']).read_text())
    controls=[]
    for precision in [64,128]:
        try:
            with contextlib.redirect_stdout(io.StringIO()):verify(out/rows[0]['candidate'],precision)
        except ArithmeticError as exc:controls.append(dict(precision=precision,status='refused enclosure',reason=str(exc)))
        else:raise AssertionError('Expected low-precision cancellation to prevent verification.')
    ctx.prec=768
    # Deliberately wrong spectral center must produce a correspondingly wide
    # residual enclosure, even though the same good waveform is supplied.
    old=exact(candidate['states'][0]['mu_rational']);changed=old+1
    candidate['states'][0]['mu_rational']=[str(changed.numerator),str(changed.denominator)]
    u,res,_,Y=polynomial(candidate);mom=Moments(Y,maxi,maxj)
    wrong_radius=(mom.integrate(res*res)/mom.integrate(u*u)).sqrt()
    assert wrong_radius>arb('0.99')
    # A single cutoff factor has nonzero top normal derivative. Such a zero
    # extension is inadmissible for this residual theorem (surface delta).
    pc=u.context();x,y=pc.gens()
    bad=x*(fmpq(1,2)-x)*(x*x+y*y-1)*(Y-y)
    assert bad.derivative(1).subs({'y':Y})!=0

    intervals=[tuple(map(Fraction,row['lambda_interval'])) for row in rows]
    assert all(intervals[k][1]<intervals[k+1][0] for k in range(len(intervals)-1))
    record=dict(status='all checks passed',scope='Numerical/code corroboration plus exact rational endpoint checks; not an independent formal proof.',
        states=checks,ball_moment_overlap_count=moment_count,moment_indices=[maxi,maxj],
        direct_mpmath_moment_checks=direct,low_precision_controls=controls,
        wrong_center_radius_ball=wrong_radius.str(30),single_cutoff_factor_rejected=True,
        disjoint_intervals=True,certified_lower_count=6)
    (out/'validation.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(status=record['status'],moment_checks=moment_count,
        worst_holdout_relative_difference=max(c['relative_difference_from_ball_residual'] for c in checks),
        disjoint_intervals=True,certified_lower_count=6),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results_certification')
    main(ap.parse_args().output)
