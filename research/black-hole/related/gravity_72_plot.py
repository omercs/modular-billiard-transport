"""Plot the saved finite-grid measurements and the separate transfer controls."""
import csv,json
from pathlib import Path
# This archive contains the measured tables. Plot them without the simulation environment.
OUT = Path(__file__).resolve().parent / "results_gravity_72"
def read(path):
    return json.loads(path.read_text())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
def rows(k):return list(csv.DictReader((OUT/(k+'.csv')).open()))
ink='#122F40';teal='#007972';persimmon='#C85326';mute='#486477';purple='#7457a6'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':mute,
    'axes.titleweight':'bold','axes.titlepad':14,'axes.titlesize':14,
    'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#CFD8DB',
    'xtick.color':mute,'ytick.color':mute,'xtick.major.size':0,'ytick.major.size':0,'font.size':11})
def setup(title,sub):
    fig,ax=plt.subplots(1,2,figsize=(12.8,5.8))
    fig.subplots_adjust(left=.086,right=.963,wspace=.26,top=.694,bottom=.203)
    fig.text(.051,.90,title,fontsize=21,weight='bold')
    fig.text(.052,.823,sub,fontsize=12,color=mute)
    for p in ax:
        p.set_axisbelow(True)
        p.grid(axis='y',color='#E4EBED',linewidth=1)
        p.tick_params(pad=7)
    return fig,ax
def save(fig,k):
    fig.savefig(OUT/(k+'.png'),dpi=155,facecolor='white')
    plt.close(fig)
def main():
    info=read(OUT/'status.json')
    ref=info['ref'][1]
    local=info['local']
    data={(m['name'],m['rule']):float(m['full']) for m in rows('direct')}
    keys=[['u8','u10','u12'],['d12','d15','d18']]
    def get(i,n,t,r):return data[(keys[i][(n-48)//12]+f'_{t}_14',r)]
    fig,(left,right)=setup('How much does the prime-5 signal move?',
          'Same narrow packet, two polynomial degrees. Each point is a finite calculation at D = 1 and T = 0.08.')
    for j,(ax,caption) in enumerate(zip([left,right],['More spatial intervals','More time steps'])):
        ax.set_title(caption,loc='left')
        ax.axhline(1e9*local,color=purple,linestyle=(0,(4,3)),lw=1.7)
        for i,(col,marker) in enumerate([(teal,'o'),(persimmon,'s')]):
            for r in ('s9','f10'):
                vals=np.array([get(i,n,25600,r) for n in [48,60,72]] if j==0 else
                           [get(i,72,t,r) for t in [12800,25600,51200]])*1e9
                main=r=='s9'
                ax.plot(np.arange(3)+(-.026 if main else .026),vals,color=col,marker=marker,ms=7,
                        ls='-' if main else ':',lw=2.1 if main else 1.25,mfc=col if main else 'white',mew=1.5)
        ax.set_xticks(range(3),['48','60','72'] if not j else ['12,800','25,600','51,200'])
        ax.set_xlabel('Normal intervals at 25,600 steps' if j==0 else 'Time steps at 72 intervals',labelpad=10)
        ax.set_xlim(-.13,2.13)
        ax.margins(y=.12)
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    left.set_ylabel('Full signed change in billionths',labelpad=10)
    fig.legend(handles=[Line2D([],[],color=c,marker=m,lw=2,label=l) for c,m,l in
                       [(teal,'o','Degree 6'),(persimmon,'s','Degree 4')]]+
               [Line2D([],[],c=purple,ls='--',label='Local solver at 10,240 steps')],
               ncol=3,loc='lower left',bbox_to_anchor=(.048,.006),frameon=False)
    fig.text(.63,.049,'Solid markers use s9. Open markers use f10.',color=mute,fontsize=10)
    save(fig,'resolution')
    fig,(left,right)=setup('Two different tests of the same wave',
        'Left, compare two whole grids. Right, refine only the initial slope at the wall and compare with the finer grid.')
    left.set_title('Gap between degrees 4 and 6',loc='left')
    right.set_title('Slope-only error from 60 to 72',loc='left')
    tr=rows('transfer')
    for ax in [left,right]:
        ax.axhline(2,color=persimmon,ls='--',lw=1.8)
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x,pos:f'{np.format_float_positional(x,trim="-")}%'))
        ax.minorticks_off()
        ax.set_xlim(-.38,2.38)
        ax.margins(y=.20)
    right.set_xticks(range(3),['60 grid','72 grid','Merged grid'])
    left.set_xticks(range(3),['48','60','72'])
    left.set_xlabel('Normal intervals at 25,600 steps',labelpad=10)
    right.set_xlabel('Integration panels at 25,600 steps',labelpad=10)
    for j,r in enumerate(['s9','f10']):
        markers=['o','D']
        vals=[abs((get(1,n,25600,r)-get(0,n,25600,r))/ref)*100 for n in [48,60,72]]
        left.plot(np.arange(3)+.08*(j-.5),vals,marker=markers[j],color=ink,lw=1,ls='-' if not j else ':',ms=8,
                  mfc=ink if not j else 'white')
        for i,(d,col) in enumerate([(6,teal),(4,persimmon)]):
            for h,l in enumerate(['60','72','union']):
                m,=[m for m in tr if m['rule']==r and m['layout']==l and m['degree']==str(d) and m['grids_RS']=='CF']
                right.scatter(h+.12*(i-.5)+.045*(j-.5),100*abs(float(m['delta'])/ref),s=63,marker=markers[j],
                              facecolors=col if j==0 else 'white',edgecolors=col,lw=1.6)
    fig.text(.052,.05,'Percent of the reference magnitude. Dashed line at 2%. Solid circles use s9 and open diamonds use f10.',color=mute,fontsize=10)
    fig.legend(handles=[Line2D([],[],color=c,marker='o',lw=0,label=str(d)) for c,d in [(teal,'6'),(persimmon,'4')]],
               ncol=2,loc='lower right',bbox_to_anchor=(.97,.005),frameon=False,columnspacing=1,handletextpad=.3,title='Degree')
    save(fig,'slope')
if __name__=='__main__':main()
