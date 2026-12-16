"""The common shift of two degrees, then the decomposition by integration branch."""
from gravity_72_plot import *
def chart():
    fig,(left,right)=setup('A second sensitivity runs along the wall',
        'Raise the tangential degree from 14 to 18. Keep the packet, 72 normal intervals and 25,600 time steps fixed.')
    left.set_title('Full change by integration rule',loc='left')
    right.set_title('Which images contribute?',loc='left')
    angles=rows('angle_changes')
    branches=rows('branch_changes')
    x=np.arange(5)
    labels=['s9','f10','s12','s16','f16']
    for i,(degree,col,sym) in enumerate([('6',teal,'o'),('4',persimmon,'s')]):
        vals=[1e12*float(next(z['full'] for z in angles if z['normal_degree']==degree and z['rule']==r)) for r in labels]
        left.scatter(x+(i-.5)*.14,vals,c=col,marker=sym,s=68,lw=.75,edgecolors='white',label='Normal degree '+degree)
    left.legend(ncol=2,loc='lower center',frameon=False,fontsize=10,handletextpad=.3)
    left.set_xticks(x,labels)
    left.set_ylim(-25.8,-17)
    left.set_ylabel('Signed change  ×  10¹²')
    left.set_xlabel('Integration rule',labelpad=9)
    right.axhline(0,color=mute,lw=1)
    for j in range(6):
        b=[z for z in branches if int(z['branch'])==j]
        v=np.array([float(z['mean']) for z in b])*1e12
        h=v.mean()
        right.bar(j,h,width=.65,color=purple if j>=4 else '#89A5AE',zorder=3)
        right.text(j,h+(.42 if h>=0 else -.51),f'{h:+.2f}',weight='bold',ha='center',
                   va='bottom' if h>=0 else 'top',fontsize=9)
    right.set_ylim(-14,5)
    right.set_xticks(range(6),['z/5','(z+1)/5','(z+2)/5','(z+3)/5','(z+4)/5','5z'],fontsize=9)
    right.set_xlabel('Prime-5 image before folding',labelpad=9)
    right.set_ylabel('Residual change  ×  10¹²')
    fig.text(.052,.043,'Bars average the two placements, two normal degrees and both order-16 rules. Individual placements can have opposite signs.',fontsize=10,color=mute)
    save(fig,'tangential')
if __name__=='__main__':chart()
