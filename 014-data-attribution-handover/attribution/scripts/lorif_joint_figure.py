"""Small heatmap of the independent paired projection-width and training-rank calibration."""
from common import get,run_path
D=run_path('lorif-projection-rank-joint')
def main():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    import numpy as np
    d=get(D/'comparison.json')['summaries']
    fig,axs=plt.subplots(2,2,layout='constrained',figsize=(10,7),sharex=True,sharey=True)
    widths=[1,2,4,8];ranks=[4,16,32,'dense'];im=None
    for i,mode in enumerate(['dot','ridge']):
        for j,seed in enumerate([42,314]):
            ax=axs[i,j];table=d[mode]
            a=np.array([[table[f's{seed}-w{w}-{r}']['median_spearman'] for r in ranks] for w in widths])
            im=ax.imshow(a,cmap='viridis',vmin=0,vmax=1,aspect='auto')
            for ni,w in enumerate(widths):
                for nj,r in enumerate(ranks):
                    v=table[f's{seed}-w{w}-{r}']
                    ax.text(nj,ni,f"{v['median_spearman']:.2f}\n{v['median_top10']:.0f}/10",ha='center',va='center',fontsize=8,
                       color='#101010' if v['median_spearman']>.65 else 'white',fontweight='bold' if v['passes'] else 'normal')
            ax.set_title(f'{mode} | projection seed {seed}')
            ax.set_xticks(range(4),[str(r) for r in ranks]);ax.set_yticks(range(4),[str(w)+'×' for w in widths])
            if i==1:ax.set_xlabel('Training factor rank')
            if j==0:ax.set_ylabel('Projection width per axis')
    fig.colorbar(im,ax=axs,shrink=.8,label='Median Spearman correlation')
    fig.suptitle('48 held-out training sources: median Spearman and top-ten overlap')
    fig.savefig(D/'joint-calibration.png',dpi=170)
if __name__=='__main__':main()


def crosscheck():
    """The three query gradients are shared across the independent panels."""
    import numpy as np
    from common import put
    old=run_path('lorif-projection-reference')
    checks=[]
    for block in [0,17,35]:
        with np.load(D/f'gram-{block:02d}.npz') as new,np.load(old/f'gram-{block:02d}.npz') as prior:
            for stem in sorted({k.split('/')[0] for k in new.files}):
                for ka,kb in [('raw','exact'),('s42-w1-dense','s42-w1')]:
                    a=new[f'{stem}/{ka}'][:3,:3];b=prior[f'{stem}/{kb}'][:3,:3]
                    checks.append({'layer':stem,'comparison':ka,'relative_gram_error':float(np.linalg.norm(a-b)/np.linalg.norm(b)),
                        'max_diagonal_relative_error':float(np.max(np.abs(np.diag(a)-np.diag(b))/np.abs(np.diag(b))))})
    put(D/'independent-query-parity.json',checks)
    data=get(D/'comparison.json');sm=data['summaries'];bud=data['storage_budget']
    text=['','## 相同因子预算能买到哪种精度','',
         '每轴 8 倍且 rank 4、每轴 2 倍且 rank 16、每轴 1 倍且 rank 32 的因子字节数完全相同。下表使用同一独立面板，显示 ridge 查询的中位 Spearman / 正向前10重合个数。','',
         '| 配置 | 全深度 19,968 个单元的预算 | seed 42 | seed 314 |','|---|---:|---|---|']
    for w,r in [(1,4),(8,4),(2,16),(1,32),(4,32),(8,32),(8,'dense')]:
        v=[sm['ridge'][f's{s}-w{w}-{r}'] for s in [42,314]]
        text.append(f"| {w}×，{r} | {bud[f'w{w}-{r}']['GiB_at_19968']:.1f} GiB | {v[0]['median_spearman']:.3f} / {v[0]['median_top10']:.0f} | {v[1]['median_spearman']:.3f} / {v[1]['median_top10']:.0f} |")
    text+=['',f'仅改变训练来源的独立重算与上一次校准具有相同的三个 benchmark query。将 21 个原矩阵和生产宽度投影矩阵各自对应的三个 query 间 Gram 单独交叉校验：42 个比对的最大相对 Frobenius 差为 {max(r["relative_gram_error"] for r in checks):.3g}。','',
            '[两个投影 seed 的宽度 × 秩热图](joint-calibration.png) · [查询自相关独立复算](independent-query-parity.json)']
    path=D/'REPORT.md';orig=path.read_text().split('\n## 相同因子预算能买到哪种精度')[0];path.write_text(orig+'\n'+'\n'.join(text)+'\n')
if __name__=='__main__':crosscheck()

