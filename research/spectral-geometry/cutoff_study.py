"""Crossed cutoff/basis control on identical spatial and Hecke point sets."""
import argparse,json
from pathlib import Path
import numpy as np
from galerkin_experiment import solve,evaluate,laplacian
from validate_galerkin import draw,extend


def main(output):
    out=Path(output); rows=[]
    x=draw(49363,16,ymax=1.9);h=draw(49364,32,ymax=1.9);points=np.r_[x,h]
    interior=draw(49362,200)
    for Y,nx,nt in [(6.,24,48),(6.,32,64),(8.,24,48),(8.,32,64)]:
        rec,vec=solve(nx,nt,Y);j=5;c=vec[:,j];e=rec['eigenvalues'][j]
        f=evaluate(points,c,rec['config']);prime_rows=[]
        for p in [2,3,5,13,37,97]:
            args=np.concatenate([p*points]+[(points+b)/p for b in range(p)])
            vals,nzero=extend(args,c,rec['config'])
            tp=vals.reshape(p+1,-1).sum(axis=0)/np.sqrt(p)
            cp=np.sum(tp[:16]*f[:16])/np.sum(f[:16]**2)
            prime_rows.append(dict(p=p,coefficient=float(cp),zero_extended=nzero,
                  residual=float(np.linalg.norm(tp[16:]-cp*f[16:])/np.linalg.norm(f[16:]))))
        spatial=evaluate(interior,c,rec['config']);ds=laplacian(interior,c,rec['config'])
        row=dict(config=rec['config'],r=rec['spectral_parameters'][j],primes=prime_rows,
                 max_hecke_holdout=max(p['residual'] for p in prime_rows),
                 strong_PDE_holdout=float(np.linalg.norm(ds-e*spatial)/(e*np.linalg.norm(spatial))))
        rows.append(row)
        print(f'Y={Y}, {nx}x{nt}, PDE={row["strong_PDE_holdout"]:.3g}, Hecke={row["max_hecke_holdout"]:.3g}',flush=True)
    np.savez(out/'cutoff_control_points.npz',extraction=x,holdout=h,interior=interior)
    (out/'cutoff_control.json').write_text(json.dumps(dict(state=6,records=rows),indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results_galerkin')
    main(ap.parse_args().output)
