"""Make the local, offline flight replay and static comparison."""
import os, tempfile
os.environ.setdefault("MPLCONFIGDIR",os.path.join(tempfile.gettempdir(),"astro-zeta-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results_astronaut'
raw=list(csv.DictReader((OUT/'comparison.csv').read_text().splitlines()))
def data(case):
    return {k:np.array([float(row[k]) for row in raw if row['case']==case]) for k in raw[0] if k!='case'}
P,V=data("P"),data("vacuum")
ink='#102f40'
muted='#476174'
aqua='#007c79'
coral='#c64a2f'
blue='#416ab3'
gray='#87969d'
bg='#f7f7f1'
def figure():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
        'axes.labelcolor':muted,'axes.edgecolor':'#c6cfd0','xtick.color':muted,'ytick.color':muted,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.facecolor':bg,'figure.facecolor':bg,'axes.axisbelow':True})
    fig,axes=plt.subplots(2,2,figsize=(13,8.6))
    fig.subplots_adjust(left=.081,right=.948,top=.77,bottom=.159,hspace=.58,wspace=.26)
    fig.text(.04,.945,'VIRTUAL ASTRONAUT     /     PLANAR AdS     •     0.60 c AT LAUNCH',color=aqua,weight='bold',size=11)
    fig.text(.04,.885,'Falling across the horizon',size=28,weight='bold')
    fig.text(.04,.842,'Same launch, two geometries. The clock measures time on board. The photon is sampled by separate falling receivers.',size=12,color=muted)
    z=P['z']
    for idx,(ax,title) in enumerate(zip(axes.flat,['Time on the astronaut’s clock','Photon frequency relative to emission',
                                                   'Radial tide per unit separation','Volume relative to launch'])):
        ax.set_title(title,loc='left',weight='bold',size=14,pad=14,color=ink)
        ax.axvspan(1,2,color='#e7eeed',zorder=-5)
        ax.axvline(1.,color=gray,ls=':',lw=1.8)
        ax.set_xlim(.8,2.015)
        ax.set_xticks([.8,1,1.25,1.5,1.75,2],['0.8','1','1.25','1.5','1.75','2'])
        ax.grid(axis='y',color='#cbd6d6',linewidth=.7)
        ax.tick_params(length=0,pad=6,labelsize=10)
        key=['proper','omega','T_rad','volume'][idx]
        for d,c,ls in [(V,blue,'--'),(P,aqua,'-')]:
            ax.plot(z,d[key],color=c,lw=2.8,ls=ls)
            ax.scatter([2],[d[key][-1]],s=35,color=c,zorder=4,clip_on=False)
        ax.scatter(1,P[key][100],color=aqua,s=38,ec=bg,zorder=5)
        if idx==0:
            ax.set_ylim(-.01,.89)
            ax.annotate('Horizon · 0.331',xy=(1,P[key][100]),xytext=(1.09,.64),
                        arrowprops=dict(arrowstyle='-',color=muted),fontsize=11)
            ax.text(1.96,.804,'0.768',ha='right',weight='bold',color=aqua)
            ax.text(1.96,.53,'0.648',ha='right',weight='bold',color=blue)
        if idx in [1,3]:ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        if idx==1:
            ax.set_ylim(.57,1.04)
            k=np.argmin(P[key])
            ax.scatter(z[k],P[key][k],color=coral,zorder=4)
            ax.annotate('Minimum 70.62%',xy=(z[k],P[key][k]),xytext=(1.46,.88),
                        arrowprops=dict(arrowstyle='-',color=coral),color=coral,weight='bold')
            ax.text(1.033,.82,'80%',weight='bold',color=aqua)
        if idx==2:
            ax.set_ylim(-8.2,8.2)
            ax.axhline(0,lw=1,color=gray)
            ax.text(1.05,4.9,'Stretching',color=blue,weight='bold')
            ax.text(1.05,-5.9,'Squeezing',color=aqua,weight='bold')
        if idx==3:
            ax.set_ylim(.22,1.05)
            ax.text(1.96,.595,'49.3%',color=blue,weight='bold',ha='right')
            ax.text(1.96,.245,'31.6%',color=aqua,weight='bold',ha='right')
        if idx>=2:ax.set_xlabel('Area depth z   •   horizon at 1',labelpad=9,size=10)
    handles=axes[0,0].get_lines()
    fig.legend(handles=[handles[2],handles[1]],labels=['Three vector fields (P)','Vacuum control'],frameon=False,
               loc='lower left',bbox_to_anchor=(.031,.02),ncol=2,handlelength=3,fontsize=11)
    fig.text(.96,.045,'Shading marks the interior. Units set the AdS radius and c to 1.',ha='right',color=muted,size=10)
    fig.savefig(OUT/'flight.png',dpi=162)
    plt.close(fig)
def interactive():
    fields=['z','r','proper','advanced','photon_affine','omega','T_rad','T_x','T_y','J_rad','J_x','J_y','volume']
    def pack(d):
        return np.column_stack([d[k] for k in fields]).round(10).tolist()
    main=np.genfromtxt(OUT/'flight.csv',delimiter=',',names=True)
    html=(ROOT/'astronaut_template.html').read_text()
    (OUT/'flight.html').write_text(html.replace('/*DATA*/',json.dumps([pack(main),pack(V)],separators=(',',':'))))
if __name__=='__main__':
    figure()
    interactive()

