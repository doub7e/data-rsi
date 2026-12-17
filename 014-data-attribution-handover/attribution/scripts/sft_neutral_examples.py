"""Display first prespecified source in each independent panel; no ranking-based selection."""
import json
from common import get,put,run_path
D=run_path('sft-neutral-action-choice')
descriptions={
    '1183':('定位 typeguard 警告应指向调用者还是库内部。两次都运行同一复现脚本。',
       '告警指向库内 _functions.py:303。','告警指向调用它的 test_issue.py 第7行。',
       '查看负责栈层级的 get_stacklevel 定义。','另写并运行装饰器场景的测试。'),
    '9367':('修复 pandas.json_normalize。上一步在同一段 Python 输入上运行几个小例子。',
       '普通记录已输出；嵌套路径的分支使用 result 时还未赋值。','前两个例子能输出；单字典输入报需要显式 index 的 ValueError。',
       '查看 _normalize.py 520–590 行。','查看该文件 506–520 行的单字典处理。'),
    'csv-json-jsonl-merger--s01':('合并三份记录，均查看同一个输出 CSV 的前30行。',
       '能看到多处空联络字段。','若干同样记录的联络字段已填上。',
       '重写并运行合并脚本。','统计输出文件行数。')}
def main():
    sel=get(D/'selection.json')
    rows=[json.loads(l) for l in (D/'paired-preferences.jsonl').open()]
    lines=['# 两个观察怎样改变两条具体命令的相对偏好','',
        '各面板取预先固定的第一项。每个数字为共同短历史下 L(B)−L(A)（每命令 token 平均 NLL）；正值表示 A 的平均损失较低。两种命令直接前向计分，模型没看到 A/B 文字选项。','']
    for panel,gs in sel['sources'].items():
        if not gs:continue
        g=gs[0];intro,oa,ob,ca,cb=descriptions[g]
        e=next(r for r in rows if r['panel']==panel and r['source']==g and r['history']=='common' and r['mode']=='mean')
        lines+=[f'## {panel} · {g}','','题目和共同前序动作：'+intro,'',
                '观察 A：'+oa+' 随后的真实命令 A：'+ca,'','观察 B：'+ob+' 随后的真实命令 B：'+cb,'',
                '|检查点|观察 A 下 A 相对 B|观察 B 下 A 相对 B|A−B 观察偏好变化|','|---|---:|---:|---:|']
        for t,lab in [('before','Qwen3-8B'),('after','SFT 后')]:
            r=e[t];lines.append(f"|{lab}|{r['a_under_Oa']:+.4f}|{r['a_under_Ob']:+.4f}|{r['shift']:+.4f}|")
        lines+=['']
    lines+=['[所有来源逐项结果](paired-preferences.jsonl) · [完整面板统计](REPORT.md)']
    (D/'CASES.md').write_text('\n'.join(lines)+'\n')
    m=get(D/'run.json');p='runs/'+D.name+'/CASES.md'
    if not any(v['path']==p for v in m['artifacts']):m['artifacts'].append({'path':p,'label':'事先固定的三个实例'});put(D/'run.json',m)
if __name__=='__main__':main()

