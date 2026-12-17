from pathlib import Path
import json,sys,statistics,math
from common import ROOT,run_path,get,put,now

def link(stage,name,label):
    d=run_path(stage);p=d/'run.json'
    if not (d/name).is_file():return
    m=get(p);path=f'runs/{stage}/{name}'
    if all(a['path']!=path for a in m['artifacts']):m['artifacts'].append({'label':label,'path':path});put(p,m)

def projection(stage):
    d=run_path(stage);summary=get(d/'summary.json');spec=get(d/'plan.json');compar=get(d/'comparison.json')['per_query'];base=get(run_path('pilot')/'result.json')['projection']['layers']
    nb=len(spec['blocks']);lb=[v for f in d.glob('gram-*.json') for v in get(f)['query_gradient_checks']]
    txt=[f'# 随机投影是否保留原始梯度的排名 · {nb*7} 个矩阵','',
        f'在同一 H200、同一冻结模型和完全相同的一次反传上，先算未投影线性层梯度，再投影到不同宽度。使用 {nb} 个 Transformer block、每个 block 七种矩阵。估计曲率用 32 个不同来源的 turn，排名用另外 48 个来源的 turn。三个实际 query 是解析再次拒绝、Python 调用方式、pandas 字段选择。候选和 query 均不再做低秩存储，以隔离投影误差。预注册的 Spearman 目标为三个 query 中位数 ≥0.90，每条 ≥0.80，前十重合的中位数 ≥0.70。','',
        '每轴宽度指输入轴与输出轴同时放大。每轴 2 倍对应每个矩阵的投影总维度 4 倍。原始模型梯度基准与每种投影使用同一源样本估计的岭正则逆；小面板不是原 19,968 个样本的训练曲率。本表“头部重合”按未投影参考的前十计算。','',
        '| 每轴宽度 | Q/O、K/V 每矩阵总维度 | MLP 每矩阵总维度 | 种子 | 普通点积秩相关 / 前十重合 | 岭逆分数秩相关 / 前十重合 | 岭逆相对 L2 误差 |','|---:|---:|---:|---:|---:|---:|---:|']
    for w in [.5,1,2,4]:
        for seed in [42,314]:
            k=f's{seed}-w{w:g}';a=summary['dot'][k];b=summary['ridge'][k]
            txt.append(f"| {w:g} | {int(4096*w*w):,} | {int(12288*w*w):,} | {seed} | {a['spearman']:.3f} / {a['top10_overlap']:.2f} | {b['spearman']:.3f} / {b['top10_overlap']:.2f} | {b['rel_l2']:.3f} |")
    txt+=['','逐 query 结果如下，避免中位掩盖表现最差的方向。使用当前生产投影种子 42。','',
          '| Query | 1倍岭逆秩相关 | 2倍 | 4倍 | 1倍前十重合 | 4倍前十重合 |','|---|---:|---:|---:|---:|---:|']
    for i,q in enumerate(spec['queries']):
        a,b,c=[compar['ridge'][f's42-w{w}'][i] for w in [1,2,4]]
        txt.append(f"| {q['id']} | {a['spearman']:.3f} | {b['spearman']:.3f} | {c['spearman']:.3f} | {a['top10_overlap']:.2f} | {c['top10_overlap']:.2f} |")
    passes=[]
    for w in [.5,1,2,4]:
        good=[]
        for seed in [42,314]:
            k=f's{seed}-w{w:g}';rows=compar['ridge'][k]
            good.append(summary['ridge'][k]['spearman']>=.90 and min(r['spearman'] for r in rows)>=.80 and summary['ridge'][k]['top10_overlap']>=.70)
        if all(good):passes.append(w)
    eff='、'.join(map(str,passes))+' 倍通过两个种子的三个门槛。' if passes else '测试的宽度中，没有一个在两个种子上同时通过全部三个门槛。'
    txt+=['',eff,
          f'在该实验逐 block 校准的 {len(lb)} 项中，把真实梯度投回生产矩阵后与旧 H200 缓存的 cosine 最小为 {min(v["cosine"] for v in lb):.6f}，中位 {statistics.median(v["cosine"] for v in lb):.6f}。这是代码路径一致性的核对，排名保真度以上表为准。','',
          '当前存储为每个训练矩阵两个 bfloat16 因子；理论 payload = 2 字节 × 存储秩 ×（输入投影宽度 + 输出投影宽度）。下表按全部 252 个生产矩阵计算，不计文件头和临时工作区。',
          '','| 每轴宽度 | 存储秩 | 19,968 turns | 9,437 轨迹 | 205,393 turns |','|---:|---:|---:|---:|---:|']
    payload=sum(l['projected_input_dim']+l['projected_output_dim'] for l in base)
    for w,r in [(1,4),(1,32),(2,32),(4,32)]:
        sizes=[w*payload*r*2*n/(1024**3) for n in (19968,9437,205393)]
        txt.append(f'| {w} | {r} | {sizes[0]:.1f} GiB | {sizes[1]:.1f} GiB | {sizes[2]:.1f} GiB |')
    txt+=['','[冻结行号和 query 权重](plan.json) · [逐 query/深度指标](comparison.json) · [全原始分数](paired-scores.npz)']
    if (d/'lambda-check.json').exists():
        val=get(d/'lambda-check.json');txt+=['',
         '相同 32 个校准来源另以真实全库的阻尼换算到每样本均值单位后复算（存档 λ 除以 19,968）；两空间共享该 λ。冻结样本的 bootstrap 区间与两种 λ 对照可在[附加数值表](lambda-check.json)逐项核查。']
    (d/'REPORT.md').write_text('\n'.join(txt)+'\n')
    for n,lab in [('plan.json','冻结的样本与权重'),('comparison.json','逐查询与逐深度比较'),('lambda-check.json','固定生产阻尼复核和源行置信区间'),('summary.json','两个种子与每轴宽度'),('projection.png','投影宽度与原始梯度排名')]:link(stage,n,lab)

def census():
    n='sft-thought-supervision';d=run_path(n);result=get(d/'result.json');v=result['metrics'];o=get(d/'opening-patterns.json')
    lab={'thought':'公开 think 标签内的文字','analysis':'动作 JSON 中的 analysis','plan':'动作 JSON 中的 plan','command':'命令 keystrokes 内的文字','other':'其余内容、标签、JSON 框架或不完整动作'}
    txt=['# 实际有多少 SFT 监督落在思考、判断和命令上','',
         f"读取冷启动数据快照中的全部 9,437 条轨迹、{v['turns']:,} 个助手回合，对齐 {v['target_tokens']:,} 个实际训练目标 token。{v['turns_with_tagged_thought']:,} 个回合有非空的显式思考，{v['recognized_action_turns']:,} 个目标可识别出动作 JSON。按原 tokenizer 重编码无法逐 token 对齐的回合数为 {v.get('unaligned_turns',0)}。",'',
         '| 当前目标的部分 | token 数 | 占全部监督 |','|---|---:|---:|']
    for k,h in lab.items():txt.append(f"| {h} | {v[k+'_tokens']:,} | {result['token_share_all'][k]*100:.2f}% |")
    c=result['per_tagged_turn_thought_share_quantiles']
    txt+=['',f"在带非空思考的回合里，按每个回合等权看，思考比例为 p10 {c[0]:.1%}、中位 {c[1]:.1%}、p90 {c[2]:.1%}。41.52% 使用全库 token 加权分母，较长回合占比较大。",
          '','最频繁的目标开头来自实际输入 ID。','',
          '| 前两个 token 解码 | 回合数 |','|---|---:|']
    for x in o['first_two'][:8]:
        text=x['text'].replace('\n','\\\\n');txt.append(f"| `{text}` | {x['turns']:,} |")
    txt+=['','在按种子选出的 16 个不同源行里，59362 根据读回的文件发现修掉数值后留下缩进问题，于是下一步只修缩进再读回；130258 把刚看的两段计时代码与早先触发条件联系起来，解释时长为何加倍，然后确认对应实现；9292 详细诊断也承诺给合法 JSON，下一条工具回执仍然拒绝。这些是训练目标中可以读到的推断及其结果。涉及多少 token、是否提供参数梯度、SFT 是否改进实际判断另有独立测量。',
          '','[全部16条逐项阅读](READ-16.md) · [开头 token 原始分布](opening-patterns.json) · [训练 token 计数](result.json)']
    (d/'REPORT.md').write_text('\n'.join(txt)+'\n')
    for nm,lab in [('READ-16.md','16个源行逐条阅读'),('read-16.json','原始观察/推理/行动证据'),('opening-patterns.json','真实首 token 分布'),('manual-sample.json','冻结的16个回合'),('supervision.png','训练监督分布')]:link(n,nm,lab)

if __name__=='__main__':
    if sys.argv[1]=='census':census()
    else:projection(sys.argv[1])

