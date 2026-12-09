"""Single residual fit constrained by its geometry-only Ritz vector, with the shift fixed."""
import argparse
from pathlib import Path

from eighth_richer_trial import OUT, RITZ, compare
from certify_odd_prime import digest, save
from check_odd_prime import read
from polynomial_quasimode import components, quadrature
import numpy as np

FIT = OUT/'candidate_eight_Y7_22x60_residual_fit.json'
PROTOCOL = Path('eighth_residual_fit_protocol.txt')


def construct(source, output):
    if output.exists(): raise FileExistsError(output)
    data=read(source)
    nx,ny=data['nx'],data['ny']
    assert (nx,ny)==(22,60) and data['Y']=='7.0' and len(data['states'])==8
    x,y,w=quadrature(56,136,7.)
    u,ux,uy,lap=components(x,y,nx,ny,7.)
    del ux,uy
    trial=data['states'][7]
    start=np.array(trial['coefficients'])
    sw=np.sqrt(w)/y
    u*=sw[:,None]
    lap*=sw[:,None]
    lap-=trial['mu']*u
    old_values=np.dot(u,start)
    normalization=(np.dot(u.T,old_values)) / (np.dot(old_values,old_values))
    scales=np.linalg.norm(lap,axis=0)
    assert np.all(scales>0)
    lap/=scales
    _,s,vt=np.linalg.svd(lap,full_matrices=False)
    keep=s>1e-13*s[0]
    v=vt[keep,:]
    # In z=Sigma*V^T*diag(scales)*c coordinates the objective is ||z||,
    # and the scalar constraint is g.z=1. Its minimizer is g/(g.g).
    g=(np.dot(v,normalization/scales))/s[keep]
    z=g/(np.dot(g,g))
    coeff=(np.dot(v.T,z/s[keep]))/scales
    attained=float(np.dot(normalization,coeff))
    assert abs(attained-1)<1e-8
    sampled=np.linalg.norm(np.dot(lap,scales*coeff))/np.linalg.norm(np.dot(u,coeff))
    data['states'][7]={**trial,'coefficients':coeff.tolist(),
                       'coefficient_rationals':[list(map(str,float(c).as_integer_ratio())) for c in coeff],
                       'floating_residual_bound':float(sampled)}
    data['residual_fit']=dict(protocol_sha256=digest(PROTOCOL), input_candidate=str(source),
                              input_sha256=digest(source),state_index=7,grid=[56,136],
                              svd_relative_cutoff=1e-13, directions_retained=int(keep.sum()),
                              constraint_value=attained,smallest_relative_singular=float(s[-1]/s[0]))
    save(output,data)
    print('Residual fit frozen',digest(output),'retained directions',int(keep.sum()))


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run with assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['construct','certify'])
    parser.add_argument('--source',type=Path,default=RITZ)
    parser.add_argument('--output',type=Path,default=FIT)
    args=parser.parse_args()
    if args.action=='construct': construct(args.source,args.output)
    else:
        desc=read(FIT)['residual_fit']; assert desc['input_sha256']==digest(RITZ) and desc['protocol_sha256']==digest(PROTOCOL)
        compare(FIT,OUT/'residual_fit_comparison.json',PROTOCOL)
