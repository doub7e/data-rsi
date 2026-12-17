"""Plot numerical score distortion and side contributions from completed JSON outputs."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import run_path,get,put
def main():
    r=run_path('lorif-rank-calibration');cv=get(r/'curvature-metrics.json');f=get(r/'storage-metrics.json')['by_panel']
    fig,(a,b)=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    colors=['#1c777c','#b9684a','#526392','#8e6d3b']
    for (q,record),c in zip(cv.items(),colors):
        rr=[32,128,256,512]
        a.plot(rr,[record['versus_full_rank'][str(n)]['relative_l2'] for n in rr],'o-',label=q,color=c)
        ss=[1,4,8,16,32]
        for panel,style in [('indexed',':'),('other_sources','-')]:
            b.plot(ss,[f[panel][q]['historical_curvature128'][str(n)]['relative_l2'] for n in ss],style,color=c,marker='o',ms=3)
    for ax,ticks in [(a,rr),(b,ss)]:
        ax.set_xscale('log',base=2);ax.set_xticks(ticks,labels=[str(n) for n in ticks])
        ax.set_ylabel('Relative L2 score error');ax.axhline(.2,ls='--',c='#777777',lw=.8)
        ax.spines[['top','right']].set_visible(False)
    a.set_xlabel('Curvature rank');b.set_xlabel('Stored gradient rank')
    a.set_title('Fixed full index vs exact damped solve');b.set_title('96 turns/panel vs dense projected gradients')
    a.legend(fontsize=8);b.text(.01,.97,'Dotted: indexed sources; solid: other sources',transform=b.transAxes,va='top',fontsize=8)
    fig.savefig(r/'rank-sensitivity.png',dpi=170);plt.close(fig)
    d=run_path('top-readback-sides');v=get(d/'sides.json')['scores']
    fig,(a,b)=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,g,title in [(a,'overall','All four tasks, equal task weight'),(b,'queue','Async queue task')]:
        pos=np.array(list(v[g+'_failure'].values()));neg=np.array(list(v[g+'_recovery'].values()));ix=np.arange(3)
        for k,y,col,label in [(0,pos,'#af6e44','Rejected'),(1,neg,'#3a748c','Recovered'),(2,pos-neg,'#446f4f','Difference')]:
            ax.bar(ix+(k-1)*.25,y,.24,color=col,label=label)
        ax.axhline(0,color='#333',lw=.7);ax.set_xticks(ix,['5776','1443','1681']);ax.set_xlabel('Raw top training turn')
        ax.set_ylabel('LoRIF score');ax.set_title(title)
        ax.spines[['top','right']].set_visible(False)
    b.legend(fontsize=8);fig.savefig(d/'side-decomposition.png',dpi=160)
if __name__=='__main__':main()

