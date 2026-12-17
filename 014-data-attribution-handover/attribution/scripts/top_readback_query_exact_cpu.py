"""Use saved H200 gradients to read request-side perturbations with the exact same-damping inverse."""
import json
from common import ROOT,get,now,put,run_path,sha
TOP=[5776,1443,1681]
PREF=('top-readback-query-check','top-readback-query-boundary','top-readback-query-whitespace')
EX=run_path('lorif-exact-heads')
OUT=run_path('top-readback')
def score():
    import numpy as np
    from safetensors.numpy import load_file
    meta=get(EX/'preconditioned-train.json');p=EX/'preconditioned-train.safetensors'
    assert sha(p)==meta['sha256']
    ix=[meta['turn_ids'].index(t) for t in TOP];all_inv=load_file(str(p))
    m=np.concatenate([all_inv[n][ix,:] for n in meta['layer_names']],axis=1).astype(np.float64)
    results={};delta={};checks={}
    cases={'top-readback-query-check':[('phrase on s09','s09_phrase_both','s09_original'),('repair visible braces','s09_braces_visible_only','s09_original'),
                                      ('remove merged duplicate','s09_no_merge_duplicate','s09_original')],
           'top-readback-query-boundary':[('native s06 add closing','s06_original_toggle_tag','s06_original'),
                        ('same layout s06 add closing','s06_factorial_closed','s06_factorial_open'),
                        ('same layout reasoning B minus A','s08_factorial_open','s06_factorial_open'),
                        ('change newline layout of s06','s06_factorial_open','s06_original')],
           'top-readback-query-whitespace':[('three whitespace changes','111','000'),
                        ('leading change only','100','000'),('post-think change only','010','000'),('pre-action change only','001','000')]}
    for r in PREF:
        d=run_path(r);rows=get(d/'query-tokens.json')['queries']
        assert (d/'complete.json').exists()
        old=(get(d/'score-changes.json') if r!=PREF[-1] else get(d/'scores.json'))
        results[r]={}
        for j,row in enumerate(rows):
            key=row['id'];f=d/'elementary'/((key if r==PREF[-1] else f'q{j:04d}')+'.safetensors')
            mk=get(f.with_suffix('.json'));assert sha(f)==mk['sha256']
            g=load_file(str(f));results[r][key]={k:(m@v.astype(np.float64)).tolist() for k,v in g.items()}
        def original(k):
            if r==PREF[0]:return np.array(old['variants'][k]['scores'])
            if r==PREF[1]:return np.array(old['single_reply_scores'][k])
            return np.array(old['cells'][k]['groups']['full'])
        delta[r]={}
        for name,new,ref in cases[r]:
            exact=np.array(results[r][new]['full'])-results[r][ref]['full']
            delta[r][name]={'new':new,'reference':ref,'rank128_delta':(original(new)-original(ref)).tolist(),'full_gram_delta':exact.tolist()}
    outs=results[PREF[-1]]
    exact_parts={g:(np.array(outs['111'][g])-outs['000'][g]).tolist() for g in outs['000']}
    for r in PREF[:2]:
        for name in ['s09','s00','s06','s08']:
            tag=name+'_original'
            if tag not in results[r]:continue
            checks[r+'/'+tag]=results[r][tag]['full']
    put(OUT/'query-edits-exact.json',{'at':now(),'turn_ids':TOP,'exact_inverse_sha256':meta['sha256'],'reference':meta['reference'],
         'single_reply_and_tokenpart_scores':results,'paired_differences':delta,'eight_cell_endpoint_token_contributions':exact_parts,'unedited':checks})
    fmt=lambda v:' / '.join(f'{x:+.3f}' for x in v)
    lines=['# 相同数据和阻尼下更换曲率求解方式','',
           '训练样本一直是先前 rank-128 全库排序产生的原始前三名 5776 / 1443 / 1681。此处复用所有保存的 H200 query 梯度。重新计算数值使用同一训练源、同样的 rank-4 存储梯度和相同的逐层阻尼，采用完整 Gram 的逆算；不会把另一种求解的排序冒充原始排序。','',
           '| 对同一回复所做改动 | 原 rank-128 分数变化 | 完整 Gram 分数变化 |','|---|---|---|']
    for gs in delta.values():
        for key,vals in gs.items():lines.append('| '+key+' | '+fmt(vals['rank128_delta'])+' | '+fmt(vals['full_gram_delta'])+' |')
    lines+=['','八格端点 111 减 000 的完整 Gram 差为 '+fmt(exact_parts['full'])+'；首两个 token 的加权贡献为 '+fmt(exact_parts['first2'])+'，其余 token 为 '+fmt(exact_parts['tail'])+'。','',
             '[每个完整分数、原样校核与分段数值](query-edits-exact.json)']
    (OUT/'QUERY-EDITS-EXACT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':score()

