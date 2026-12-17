"""Plot within-prefix sample-size curves and score changes on identical Python programs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import get,run_path

out=run_path('behavior-scale-comparison')
rows=get(run_path('behavior-wrapper-intervention')/'scores.json')['scores']
curves=get(out/'paired-vs-expanded.json')['split_half_fixed_panels']
fig,(left,right)=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
for group,color,label in [('score_blind_length_match','#187b75','Score-blind controls (12)'),
                           ('selected','#9b709c','Prior / ranked cases (12)')]:
    pairs=[r for r in rows if r['query']=='action__python_heredoc__mean'
           and (r['group']=='score_blind_length_match')==(group=='score_blind_length_match')]
    for i,row in enumerate(pairs):
        values=[row['rank4_lorif_original'],row['rank4_lorif_edited']]
        if row['original_style']=='heredoc':
            values.reverse()
        left.plot([0,1],values,'o-',ms=3,lw=1.1,color=color,alpha=.75,label=label if i==0 else None)
left.set(xticks=[0,1],xticklabels=['python -c','python heredoc'],xlim=(-.17,1.17),
         ylabel='LoRIF score (fixed natural query)',title='One training turn per line, same Python AST')
left.axhline(0,lw=.7,color='#777777',ls='--')
left.legend(fontsize=8,loc='lower right')
for key,lab,c in [('warning_vs_strict/full','Warning vs strict, full (2 tasks)','#2472a1'),
                  ('hard_rejection/full','Repeated rejection, full (1 task)','#ae595a'),
                  ('hard_rejection/action','Repeated rejection, action (1 task)','#348572')]:
    bank=curves[key]['points']
    x=[v['m'] for v in bank]
    right.plot(x,[v['median'] for v in bank],marker='o',color=c,label=lab)
    right.fill_between(x,[v['p10'] for v in bank],[v['p90'] for v in bank],alpha=.12,color=c)
right.axhline(0,color='#777777',lw=.8,ls='--')
right.set(xticks=[1,2,3],xlim=(.85,3.15),ylim=(-1,1.04),xlabel='Responses per class in each disjoint half',
          ylabel='Gradient cosine',title='Same prefixes, 200 resamples (10th–90th pct.)')
right.legend(fontsize=7,loc='lower left')
for ax in (left,right):
    ax.spines[['top','right']].set_visible(False)
fig.savefig(out/'wrapper-and-query-stability.png',dpi=175)
