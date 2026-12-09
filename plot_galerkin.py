"""Scientific figures for the independent reconstruction and cutoff study."""
import os,json
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/zeta-mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out=Path('results_galerkin')
conv=json.loads((out/'convergence.json').read_text())['records']
states=json.loads((out/'extended_validation.json').read_text())['states']
old=json.loads(Path('results/constructed_states.json').read_text())['states']
ref=[x['r'] for x in old]+[float(json.loads(Path('provenance/sixth_state_reference.json').read_text())['r'])]
control=json.loads((out/'cutoff_control.json').read_text())['records']
bracket=json.loads((out/'cusp_bracketing.json').read_text())['records']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(13,8.5),layout='constrained')
fig.suptitle('Independent polynomial reconstruction: six odd Maaß candidates',fontsize=17,weight='bold')
a=ax[0,0]
for j in range(6):
    error=[abs(c['spectral_parameters'][j]-ref[j]) for c in conv]
    a.semilogy(range(len(conv)),error,'o-',lw=1,label=f'State {j+1}')
a.set_xticks(range(len(conv)),[f'{c["config"]["nx"]}×{c["config"]["nt"]}' for c in conv])
a.set(xlabel='Polynomial basis dimensions (Y=6)',ylabel='Absolute r error against post-hoc comparison',title='A. Independent eigenproblem converges')
a.legend(fontsize=8,ncol=2);a.grid(alpha=.15)
a=ax[0,1];x=np.arange(4);width=.36
a.bar(x-width/2,[r['strong_PDE_holdout'] for r in control],width,label='Local PDE residual',color='#54739b')
a.bar(x+width/2,[r['max_hecke_holdout'] for r in control],width,label='Prime-operator holdout',color='#b65b36')
a.set_yscale('log');a.set_xticks(x,[f'Y={r["config"]["ceiling"]:g}\n{r["config"]["nx"]}×{r["config"]["nt"]}' for r in control])
a.set(ylabel='Relative error',title='B. Same points: both cutoff and resolution matter')
a.legend(fontsize=8);a.grid(axis='y',alpha=.15)
a=ax[1,0]
a.semilogy([r['ceiling'] for r in bracket],[abs(r['numerical_r_gap'][5]) for r in bracket],'o-',color='#196e65')
a.set(xlabel='Domain ceiling Y',ylabel='Absolute difference in r for state 6',title='C. Dirichlet/Neumann Ritz gap — NOT certified')
a.text(.96,.92,'Ritz gaps are diagnostics,\nnot proof intervals.',transform=a.transAxes,fontsize=9,ha='right',va='top')
a.grid(alpha=.15)
a=ax[1,1];data=np.array([[p['coefficient'] for p in s['primes']] for s in states])
im=a.imshow(data,cmap='RdBu_r',vmin=-2,vmax=2,aspect='auto')
a.set_xticks(range(25),[str(p['prime']) for p in states[0]['primes']],rotation=90,fontsize=8)
a.set_yticks(range(6),[f'{i+1}: {s["r"]:.4f}' for i,s in enumerate(states)])
a.set(xlabel='Prime p',title='D. 150 Hecke coefficients from polynomial states')
fig.colorbar(im,ax=a,shrink=.8,label='aₚ')
fig.savefig(out/'independent_experiment.png',dpi=180)
fig.savefig(out/'independent_experiment.svg')
