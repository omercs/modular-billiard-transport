"""Scientific coverage diagram for the nine proved prime-2 patches."""
import json,os,tempfile
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'zeta-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from fractions import Fraction
from certify_whole_domain import PATCHES
from check_whole_domain import hf


def main():
    out=Path('results_whole_domain');result=json.loads((out/'spectral_refinement.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(12,6.5),sharey=True)
    fig.patch.set_facecolor('#f7f8fc')
    colors=['#458fb8','#ca6755','#678fb5','#65ac92','#ad87b5',
            '#dbb96e','#bf7f94','#6aa8b2','#c9a56a']
    positions=[(.125,1.65),(.375,1.65),(.125,1.47),(.40,1.07),(.39,1.66),
               (.25,3.4),(.25,1.26),(.28,1.76),(.25,3.4)]
    for axis,term,title in zip(axes,['2z','z/2','(z+1)/2'],
                               ['Upward image: 2z','Downward image: z/2','Downward image: (z+1)/2']):
        axis.set_title(title,fontsize=12,pad=12)
        x=np.linspace(0,.5,400);axis.plot(x,np.sqrt(1-x*x),color='#27364b',lw=1.6)
        for i,p in enumerate(PATCHES):
            if p['term']!=term:continue
            left,right=map(lambda s:float(Fraction(s)),p['x']);xx=np.linspace(left,right,300)
            axis.fill_between(xx,hf(p['low'],xx),hf(p['high'],xx),
                              color=colors[i],alpha=.8,edgecolor='white',linewidth=1.2)
            px,py=positions[i];sign='+' if p['sign']>0 else '−'
            axis.text(px,py,f'{i+1}  {sign}',ha='center',va='center',fontsize=12,
                      fontweight='bold',color='#142b3a')
        if term=='2z':
            axis.axhspan(2.5,5,facecolor='#e7eaf0',hatch='///',edgecolor='#c5cbd5',lw=0)
            axis.text(.25,3.65,'Exactly zero\ntarget above cutoff',ha='center',va='center',
                      color='#45536a',fontsize=11)
        axis.axhline(5,color='#27364b',lw=1.3)
        axis.set_xlim(0,.5);axis.set_ylim(.78,5.12);axis.set_xlabel('x')
        axis.set_xticks([0,.25,.5],['0','¼','½']);axis.spines[['top','right']].set_visible(False)
        axis.set_facecolor('white');axis.grid(axis='y',alpha=.12)
    axes[0].set_ylabel('y  (height in the half-domain)')
    fig.suptitle('Prime 2: all nine integration pieces accounted for',x=.06,ha='left',
                  y=.98,fontsize=18,fontweight='bold',color='#142b3a')
    fig.text(.06,.895,'Numbers match the proof table; + / − gives the odd-reflection sign. '
             'Each panel is one term of T₂.',fontsize=10,color='#45536a')
    fig.text(.06,.11,'Source y > 5: exactly zero. Curved interfaces are included; no boundary strips are dropped.',
             fontsize=10,color='#45536a')
    lo,hi=result['coefficient_interval']
    fig.text(.06,.063,f'Final a₂ enclosure: [{lo}, {hi}]   •   Width 4.1161 × 10⁻¹¹',
             fontsize=11,fontweight='bold',color='#142b3a')
    fig.text(.06,.025,'One isolated odd eigenstate • Computer-assisted enclosure • Independent proof audit remains outstanding',
             fontsize=9,color='#45536a')
    fig.subplots_adjust(left=.06,right=.98,top=.84,bottom=.19,wspace=.16)
    fig.savefig(out/'coverage.png',dpi=180,facecolor=fig.get_facecolor())
    fig.savefig(out/'coverage.pdf',facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=='__main__':main()
