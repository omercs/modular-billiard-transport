"""Plot achieved coefficient enclosure widths; no hypothetical precision bars."""
import json,os,tempfile
from pathlib import Path
from fractions import Fraction
import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'zeta-matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def width(path):
    data=json.loads(Path(path).read_text());a,b=map(Fraction,data['coefficient_interval'])
    return float(b-a)


new=[width(f'results_inversion/prime_{p}.json') for p in [2,3,5]]
old=[width(f'results_isolation/hecke_p{p}.json') for p in [2,3]]
fig,ax=plt.subplots(figsize=(9,4.6),layout='constrained')
fig.patch.set_facecolor('#f7f9fc');ax.set_facecolor('#f7f9fc')
x=np.arange(3)
ax.bar(x[:2]-.19,old,width=.34,color='#9ca8bb',label='Earlier high-cusp observable')
ax.bar(x+.19,new,width=.34,color='#245bba',label='Verified lower-height observable')
ax.set_yscale('log');ax.set_ylim(1e-5,.8)
ax.set_xticks(x,['Prime 2','Prime 3','Prime 5'])
ax.set_ylabel('Certified interval width (smaller is better)')
ax.set_title('Three certified prime coefficients',loc='left',fontsize=17,pad=25,weight='bold')
ax.text(0,1.035,'Same isolated odd state and frozen trial function',transform=ax.transAxes,
        fontsize=10,color='#536177')
for k,factor in enumerate(np.array(old)/new[:2]):
    ax.text(x[k]+.19,new[k]*1.35,f'{factor:,.1f}× narrower',ha='center',fontsize=10,color='#173d80')
ax.text(x[2]+.19,new[2]*1.4,'First certificate',ha='center',fontsize=10,color='#173d80')
ax.grid(axis='y',which='major',alpha=.18);ax.set_axisbelow(True)
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='upper right',frameon=False,fontsize=9)
fig.text(.01,-.035,'Computer-assisted bounds; independent proof/code audit remains outstanding.',
         fontsize=9,color='#536177')
fig.savefig('results_inversion/progress.png',dpi=180,bbox_inches='tight')
