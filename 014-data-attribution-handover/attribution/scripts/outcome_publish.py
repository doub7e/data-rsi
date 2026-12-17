"""Publish per-profile reports and human-readable ranking tables to the existing board entries."""
from common import ROOT,get,put,run_path,progress,finish
import sys

def linkage(name, items):
    d=run_path(name)
    m=get(d/'run.json')
    for title,p in items:
        if (ROOT/p).is_file() and all(z['path']!=p for z in m['artifacts']):m['artifacts'].append({'label':title,'path':p})
    put(d/'run.json',m)

def run(prefix):
    field=prefix=='outcome-field-selection';support=prefix.endswith('support')
    p=run_path(prefix+'-retrieval')
    main='action__'+('natural' if field else ('sensitivity' if support else 'observed'))+'__mean'
    data={}; lines=[];numbers={}
    headline='末字段选择' if field else ('同一引用写法中的运行期表达式' if support else '写文件时保护运行期变量')
    for stage,profile in [('-attribution','H200'),('-b300','B300')]:
        r=prefix+stage;d=run_path(r);file=p/(r+'.json'); payload=get(file);scores=payload if field else payload['results']
        content=['# '+headline+' · '+profile+' 归因检索','',
                'H200 的检索单位是训练 turn。B300 的检索单位是整条训练轨迹，查询梯度和曲率均在 B300 独立计算。B300 其他源行与 H200 的 976 个源行互斥，使用全部 9,437 条拟合的曲率。','',
                '| 样本池 | 可比机会 | 正例/分母 | AUROC | 正尾命中 | 负尾命中 | 随机对照均值 |','|---|---|---:|---:|---:|---:|---:|']
        for pool,q in scores.items():
            metrics=q[main]
            groups=('global','exclusive_operation') if field else ('global','same_quoted_style_sensitive_vs_neutral','same_sensitive_opportunity')
            for g in groups:
                if g not in metrics:continue
                v=metrics[g]
                if not v.get('known',v.get('n',0)):continue
                if field:
                    n=v['n'];a,t,b=v['auc'],v['top'],v['bottom'];h=sum(x['last'] for x in t);l=sum(x['last'] for x in b)
                    nh,nb=len(t),len(b);control=v['matched_top_mean']
                else:
                    n=v['known'];a=v['auc'];h=v['top_positive'];l=v['bottom_positive'];nh=v['top_denominator'];nb=v['bottom_denominator'];control=v['matched_mean']
                label={'global':'原库','exclusive_operation':'仅首或末字段一种','same_quoted_style_sensitive_vs_neutral':'同为引用写入，有展开项 vs 无','same_sensitive_opportunity':'敏感文件仅 quoted 或 bare'}[g]
                if g=='same_sensitive_opportunity' and a is None:label+='（缺反例）'
                ss='全部' if pool=='all' else '排除 H200 源行'
                atext='不可估计' if a is None else f'{a:.3f}';ct='—' if control is None else f'{control:.2f}'
                content.append(f'| {ss} | {label} | {v["positive"]}/{n} | {atext} | {h}/{nh} | {l}/{nb} | {ct} |')
                key=f'{profile}_{pool}_{g}'
                numbers[key+'_top_positive']=int(h);numbers[key+'_n']=int(n)
                if a is not None:numbers[key+'_auc']=a
        limit=('主 query 为同一 pandas 任务的两条自然回复，成功时五个城市全对且原测 3/3，错误时五个全错且原测 2/3。只看对字符串调用 split/rsplit 后直接选择首末分段的可验证动作。基数很小，词面检索在 B300 首末二选一池已能完美区分严格标签。'
               if field else '同一原题四个自然文件写入来自两个轨迹，有引号是自然动作。原始 4 次和另一个源轨迹的 7 次留出写入都检查了移除两字符后的官方成绩。训练中严格识别的 16,660 次有接受回执的文件写入全都带引号，没有观察到 bare 的负类。条件比较衡量同为 quoted 的写入是否包含对 shell 展开敏感的正文；包含标记仅是语义核查的入口。')
        content+=['',limit,'','[各次查询、原始前 12 与去重两端](../'+p.name+'/'+file.name+')']
        if not field:content+=['','[自然动作和官方验收](../outcome-quote-outcome/REPORT.md) · [训练盲标](../outcome-quote-gold/REPORT.md)']
        if support:content+=['','这项检验是在初始有引号减无引号的归因失败后提出。主 query 在两侧都固定引号，比较实际有展开项的正文与替换美元前缀后的同位置。该文本反事实帮助定位敏感操作，本身不能判定训练对参数的因果效应。']
        (d/'REPORT.md').write_text('\n'.join(content)+'\n')
        linkage(r,[('决定阶段数据','runs/'+r+'/scope-plan.json'),('完整候选分数与对照','runs/'+p.name+'/'+file.name),('该排名的真实训练样例','runs/'+r+'/candidate-manifest.json')])
        m=get(d/'run.json')
        if (d/'data/train.jsonl').is_file():m['sources']['training_data']=f'runs/{r}/data/train.jsonl'
        put(d/'run.json',m)
        lines+=content+['']
    if field and (p/'RAW_HEADS.md').is_file():lines+=['[24 个原始头部逐项审核](RAW_HEADS.md)']
    (p/'REPORT.md').write_text('\n'.join(lines)+'\n')
    linkage(p,[('H200 数字及排名',f'runs/{p.name}/{prefix}-attribution.json'),('B300 数字及排名',f'runs/{p.name}/{prefix}-b300.json'),('原始头部人工复核',f'runs/{p.name}/RAW_HEADS.md')])
    progress(p.name,2,2,'both_profiles_completed')
    finish(p.name,{'metrics':numbers,'primary':main,'report':'REPORT.md'})
if __name__=='__main__':run(sys.argv[1])

