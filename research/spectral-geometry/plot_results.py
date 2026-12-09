"""Standalone scientific figures from saved numerical results."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/zeta-mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from maass_experiment import KQuadrature


def main(output):
    out=Path(output)
    s=json.loads((out/'constructed_states.json').read_text())['states']
    v=json.loads((out/'validation.json').read_text())['states']
    h=json.loads((out/'operator_prime_signatures.json').read_text())['states']
    scan=np.genfromtxt(out/'scan.csv',delimiter=',',names=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,2,figsize=(13,8.5),layout='constrained')
    fig.suptitle('Geometry-only reconstruction of five odd Maaß candidates',fontsize=18,weight='bold')
    a=ax[0,0]
    a.semilogy(scan['r'],scan['relative_training_residual'],color='#54739b',lw=1.4,label='Uniform scan, step 0.05')
    a.scatter([x['r'] for x in s],[x['score'] for x in s],c='#bc482c',s=35,label='Refined candidates',zorder=3)
    for i,x in enumerate(s,1): a.annotate(str(i),(x['r'],x['score']),xytext=(5,6),textcoords='offset points')
    a.set(xlabel='Spectral parameter r',ylabel='Relative construction residual',ylim=(1e-13,5),title='A. Eigenvalue search; no reference values supplied')
    a.legend(fontsize=8,loc='lower left');a.grid(alpha=.15)
    a=ax[0,1]
    arr=np.array([[p['coefficient'] for p in x['primes']] for x in h])
    im=a.imshow(arr,aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2)
    a.set_xticks(np.arange(25),[str(p['prime']) for p in h[0]['primes']],rotation=90,fontsize=8)
    a.set_yticks(np.arange(5),[f'{i+1}: r={x["r"]:.4f}' for i,x in enumerate(s)])
    a.set(xlabel='Prime p',title='B. Hecke signatures from the reconstructed waveforms')
    fig.colorbar(im,ax=a,shrink=.8,label='Hecke eigenvalue aₚ')
    a=ax[1,0]; ids=np.arange(1,6)
    for key,label,color,marker in [('final_confirmation','Unused points','#196e65','o'),('mpmath_S','Independent evaluator','#54739b','s'),('r_shift_control','r shifted by +0.03','#ad7927','^'),('shuffled_prime_control','Shuffled primes','#bc482c','x')]:
        a.semilogy(ids,[x[key] for x in v],marker=marker,color=color,label=label,lw=1.2)
    a.set(xticks=ids,xlabel='Candidate',ylabel='Relative modular residual',title='C. Holdout checks and negative controls')
    a.legend(fontsize=8,loc='center left');a.grid(alpha=.15)
    a=ax[1,1]
    for i,x in enumerate(v): a.semilogy(np.arange(1,41),np.maximum(x['coefficient_delta'],1e-16),label=f'Candidate {i+1}',lw=1.2)
    a.axvline(37,color='#888888',ls=':',lw=1)
    a.set(xlabel='Fourier index n',ylabel='Change under independent refit',title='D. High-index coefficients lose accuracy',ylim=(1e-16,1))
    a.legend(fontsize=8,loc='upper left');a.grid(alpha=.15)
    fig.savefig(out/'experiment_summary.png',dpi=180)
    fig.savefig(out/'experiment_summary.svg')
    plt.close(fig)
    # Efficient grid: Bessel functions depend only on height, sin only on x.
    xx=np.linspace(0,.5,200);yy=np.linspace(np.sqrt(3)/2,2.6,260);nn=np.arange(1,17)
    pref=np.sin(2*np.pi*nn[:,None]*xx[None,:])
    k=KQuadrature(2*np.pi*yy[:,None]*nn[None,:],320)
    fig,axes=plt.subplots(1,5,figsize=(13,6),layout='constrained',sharey=True)
    for i,(state,a) in enumerate(zip(s,axes),1):
        values=np.einsum('yn,n,nx->yx',np.sqrt(yy[:,None])*k(state['r']),np.array(state['coefficients'][:16]),pref,optimize=False)
        values[xx[None,:]**2+yy[:,None]**2<1]=np.nan
        values/=np.nanmax(abs(values))
        a.pcolormesh(xx,yy,values,cmap='RdBu_r',vmin=-1,vmax=1,shading='auto',rasterized=True)
        a.plot(xx,np.sqrt(1-xx**2),'k',lw=1)
        a.set(title=f'{i}. r={state["r"]:.6f}',xlabel='x',xlim=(0,.5),ylim=(yy[0],yy[-1]))
    axes[0].set_ylabel('y')
    fig.suptitle('Reconstructed wavefunctions in the Dirichlet billiard\nEach panel is scaled to its own maximum; coordinates describe the model’s configuration space',fontsize=13)
    fig.savefig(out/'reconstructed_wavefunctions.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results')
    main(ap.parse_args().output)
