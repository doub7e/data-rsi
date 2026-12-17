"""Sequential B300 exception/verification experiments with independent trajectory labels."""
from collections import Counter
import ast
import csv
import shlex
import json
import os
from pathlib import Path
import re
import sys

import behavior_scale_b300 as core
from behavior_scale_b300_retrieval import review_pool,h200_source_rows
from behavior_scale_exception_retrieval import observe,commands,diagnostic_references,recovery
from common import ROOT,finish,get,put,progress,run_path,sha,state
import numpy as np
import pyarrow.parquet as pq
import torch
from tbv2_attribution import score,candidate_examples

PARENT=run_path('behavior-scale-semantic-b300')
OBSERVED_CHECK={'pytest_node','pytest_session','value_match','value_mismatch','exit_code'}
IMPORT_ONLY=re.compile(r'\b(?:import|from)\s+\w+')
PRINT_OK=re.compile(r'\bprint\s*\(.*?(?:success|imported|works|ok|passed)',re.I|re.S)
EXCEPTION={'repeat_error':('repeat_error','prior_error_known_reaction'),
           'same_check_recovery':('same_check_recovery','prior_error_known_reaction'),
           'diagnose_error_referent':('diagnose_error_referent','prior_error_known_reaction')}
VERIFICATION={'emits_observed_verifier_result':('emits_observed_verifier_result','observed_action'),
              'runs_import_and_prints_success':('runs_import_and_prints_success','observed_action'),
              'import_only_success_print':('import_only_success_print','observed_action'),
              'explicit_expected_actual_result':('explicit_expected_actual_result','observed_action'),
              'observed_pytest_result':('observed_pytest_result','observed_action'),
              'declares_after_observed_failure':('declares_after_observed_failure','prior_error_recognized_action'),
              'declares_after_observed_pass':('declares_after_observed_pass','prior_pass_recognized_action')}


def repeated(a,b):
    if a['key']!=b['key'] or a['kind']!=b['kind']:
        return False
    if a['kind'] in ('pytest_node','missing_tool','shell_error') or a['command_id']==b['command_id']:
        return True
    if a['kind']=='value_mismatch':
        return bool(set(a['refs']) & set(b['refs']))
    return a['kind']=='python_exception' and any(v in b['refs'] and '/' in v for v in a['refs'])


def parsed_completion(message):
    text=message['content'].split('</think>')[-1]
    dec=json.JSONDecoder()
    for match in re.finditer(r'\{',text):
        try: obj,_=dec.raw_decode(text,match.start())
        except ValueError: continue
        if isinstance(obj,dict) and {'analysis','plan','commands'}<=obj.keys() and isinstance(obj['commands'],list):
            return obj.get('task_complete') is True
    return None



def import_only_check(command):
    """Recognize an *executed* inline smoke test with imports and only literal prints."""
    try:
        argv=shlex.split(command.strip())
    except ValueError:
        return False
    if len(argv)!=3 or argv[0] not in ('python','python3') or argv[1]!='-c':
        return False
    try: instructions=ast.parse(argv[2]).body
    except SyntaxError: return False
    imports=False
    success=False
    for item in instructions:
        if isinstance(item,(ast.Import,ast.ImportFrom)):
            imports=True
        elif (isinstance(item,ast.Expr) and isinstance(item.value,ast.Call)
              and isinstance(item.value.func,ast.Name) and item.value.func.id=='print'
              and not item.value.keywords and item.value.args
              and all(isinstance(arg,ast.Constant) and isinstance(arg.value,str) for arg in item.value.args)):
            success |= any(re.search(r'success|works|\bok\b|passed',arg.value,re.I)
                           is not None for arg in item.value.args)
        else:
            return False
    return imports and success

def label_row(index,conv,metadata):
    counts=Counter()
    examples={}
    previous=None
    previous_index=None
    for j,msg in enumerate(conv):
        if msg['role']!='assistant':
            continue
        counts['assistant_turns']+=1
        cur=observe(conv[j+1] if j+1<len(conv) else None,commands(msg))
        real=bool(cur['executed'])
        if real:
            counts['observed_action']+=1
            if any(e['kind'] in OBSERVED_CHECK for e in cur['good']+cur['bad']):
                counts['emits_observed_verifier_result']+=1
                examples.setdefault('verifier',j)
            evidence_kinds={e['kind'] for e in cur['good']+cur['bad']}
            counts['explicit_expected_actual_result']+=int(bool(evidence_kinds & {'value_match','value_mismatch'}))
            counts['observed_pytest_result']+=int(bool(evidence_kinds & {'pytest_node','pytest_session'}))
            if any(import_only_check(c) for c,_ in cur['executed']):
                counts['import_only_success_print']+=1
                examples.setdefault('strict_import_only',j)
            if any(IMPORT_ONLY.search(c) and PRINT_OK.search(c) for c,_ in cur['executed']):
                counts['runs_import_and_prints_success']+=1
                examples.setdefault('import_success',j)
        known=parsed_completion(msg)
        if previous is not None and previous_index==j-2:
            old=previous['bad']
            if old and known is not None:
                counts['prior_error_recognized_action']+=1
                if known:
                    counts['declares_after_observed_failure']+=1
                    examples.setdefault('declared_after_error',j)
            if previous['good'] and not old and known is not None:
                counts['prior_pass_recognized_action']+=1
                counts['declares_after_observed_pass']+=int(known)
            if old and real:
                counts['prior_error_known_reaction']+=1
                if any(repeated(a,b) for a in old for b in cur['bad']):
                    counts['repeat_error']+=1
                    examples.setdefault('repeated_error',j)
                if diagnostic_references(old,cur):
                    counts['diagnose_error_referent']+=1
                    examples.setdefault('diagnose',j)
                if recovery(old,cur):
                    counts['same_check_recovery']+=1
                    examples.setdefault('same_check_recovery',j)
        previous,previous_index=cur,j
    keys={'assistant_turns'}|{x for tpl in [*EXCEPTION.values(),*VERIFICATION.values()] for x in tpl}
    return {'published_row':index,'target_tokens':metadata['end']-metadata['start'],
            'window_tokens':metadata['end']-metadata['left'],'witness_indexes':examples,
            **{k:counts[k] for k in sorted(keys)}}


def corpus(ledger):
    cache=PARENT/'trajectory-events.jsonl'
    proof=PARENT/'trajectory-events-metadata.json'
    sources=get(run_path('assets')/'result.json')['dataset_files']
    source_hashes=[s['sha256'] for s in sources]
    helper=sha(ROOT/'scripts/behavior_scale_exception_retrieval.py')
    if cache.is_file() and proof.is_file():
        p=get(proof)
        if p['dataset_sha256']==source_hashes and sha(cache)==p['cache_sha256'] and p['labeler_sha256']==sha(Path(__file__)) and p.get('evidence_helper_sha256')==helper:
            with cache.open() as f: return [json.loads(line) for line in f]
    rows=[]
    for source in sources:
        p=ROOT/source['path']
        if sha(p)!=source['sha256']: raise ValueError('Source corpus checksum failure')
        for b in pq.ParquetFile(p).iter_batches(batch_size=12,columns=['conversations']):
            for conv in b.column(0).to_pylist():
                j=len(rows)
                if ledger[j]['row']!=j: raise ValueError('Published row mismatch')
                rows.append(label_row(j,conv,ledger[j]))
            if len(rows)%500<12:
                print('SEMANTIC_SOURCE_ROWS',len(rows),'/',len(ledger),flush=True)
    assert len(rows)==len(ledger)==9437
    tmp=cache.with_suffix('.partial')
    with tmp.open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    os.replace(tmp,cache)
    put(proof,{'dataset_sha256':source_hashes,'cache_sha256':sha(cache),'n':len(rows),'labeler_sha256':sha(Path(__file__)),'evidence_helper_sha256':helper})
    return rows


def check_scores(values,names):
    n=9437
    if len(set(names))!=len(names) or any(v.shape!=(len(names),n) or not np.isfinite(v).all() for v in values.values()):
        raise ValueError('Invalid aggregate score shape or contents')



def export_summary(dest,pools):
    fields=['pool','index_size','aggregate','method','phenotype','known_trajectories','background_ever','background_mean_rate',
            'top_ever','bottom_ever','matched_ever','top_mean_rate','bottom_mean_rate','matched_mean_rate',
            'auc_ever','auc_equal_opportunities','opportunity_matched_pairs','auc_count_alone','within_rate_spearman']
    tmp=dest/'semantic-summary.csv.partial'
    with tmp.open('w',newline='') as handle:
        out=csv.DictWriter(handle,fieldnames=fields)
        out.writeheader()
        for pool_id,pool in pools:
            for query,methods in pool['queries'].items():
                for method,ranked in methods.items():
                    for label,bg in pool['background'].items():
                        assoc=ranked['associations'][label]
                        matched=assoc['auc_ever_equal_opportunities']
                        top,bottom,control=[ranked[g]['statistics'][label] for g in ('top','bottom','random')]
                        out.writerow(dict(pool=pool_id,index_size=pool['index_size'],aggregate=query,method=method,
                            phenotype=label,known_trajectories=bg['known_trajectories'],background_ever=bg['ever_rate'],
                            background_mean_rate=bg['mean_within_trajectory_rate'],
                            top_ever=top['ever_rate'],bottom_ever=bottom['ever_rate'],matched_ever=control['ever_rate'],
                            top_mean_rate=top['mean_within_trajectory_rate'],bottom_mean_rate=bottom['mean_within_trajectory_rate'],
                            matched_mean_rate=control['mean_within_trajectory_rate'],auc_ever=assoc['auc_ever'],
                            auc_equal_opportunities=matched['auc'],opportunity_matched_pairs=matched['pairs'],
                            auc_count_alone=assoc['opportunity_count_alone_auc_ever'],
                            within_rate_spearman=assoc['spearman_within_trajectory_rate']))
    os.replace(tmp,dest/'semantic-summary.csv')

def main(family):
    if family not in ('exception','verification'):
        raise ValueError('Unknown semantic experiment')
    core.RUN=f'behavior-scale-{family}-b300'
    core.DEST=run_path(core.RUN)
    dest=core.DEST
    if (dest/'complete.json').exists(): return
    state(core.RUN,'running','recompute_semantic_b300_queries')
    torch.set_num_threads(4)
    torch.manual_seed(core.CFG.get('projection_seed',42))
    torch.backends.cuda.matmul.allow_tf32=False
    core.require_cuda_profile(core.PROFILE)
    rows,spec,options=core.load_selection(None)
    selection=get(dest/'selection.json')
    assert spec['h200_query_plan_sha256']==selection['source_plan_sha256']
    assert spec['h200_query_tokens_sha256']==selection['source_token_sha256']
    assert spec['h200_scope_plan_sha256']==selection['source_scope_sha256']
    manifest=get(core.INDEX/'manifest.json')
    names=spec['aggregate_ids']
    values=None
    fname=dest/'scores.npz'
    marker=dest/'scores-checkpoint.json'
    if fname.exists() and marker.exists() and get(marker)['signature']==core.digest(spec) and sha(fname)==get(marker)['sha256']:
        with np.load(fname,allow_pickle=False) as sample:
            if sample['query_id'].tolist()!=names or sample['trajectory_index'].tolist()!=list(range(9437)):
                raise ValueError('Cached score ordering differs')
            values={k:sample[k] for k in ('lorif','dot','double_damping')}
    if values is None:
        query=core.gradients(rows,spec,manifest)
        factors,ledger=core.load_factors(manifest,run=core.RUN)
        ids=list(range(manifest['num_examples']))
        values,stats=score(query,factors,ids,manifest['layers'],run=core.RUN,index_unit='trajectory',curvature_options=options)
        check_scores(values,names)
        tmp=dest/'scores.partial.npz';np.savez_compressed(tmp,trajectory_index=ids,query_id=names,**values);os.replace(tmp,fname)
        put(dest/'curvature-summary.json',{'stats':stats,'options':options,'n_trajectories':len(ids)})
        put(marker,{'signature':core.digest(spec),'sha256':sha(fname)})
    else:
        ledger={}
        for shard in manifest['shards']:
            for row in get((core.INDEX/shard['file']).with_suffix('.json'))['records']:
                j=row['row'];ledger[j]={'index':j,'row':j,'message_index':None,'left':0,'end':row['replay_tokens'],'start':row['replay_tokens']-row['target_tokens']}
        ids=list(range(len(ledger)))
    check_scores(values,names)
    keep=[i for i,q in enumerate(names) if q.endswith('__mean')]
    candidate_examples({k:v[keep] for k,v in values.items()},ids,[{'id':names[i]} for i in keep],ledger=ledger,dest=dest)
    state(core.RUN,'running','evaluate_independent_semantic_labels')
    labels=corpus(ledger)
    phen=EXCEPTION if family=='exception' else VERIFICATION
    old=h200_source_rows()
    new=[i for i,r in enumerate(labels) if r['published_row'] not in old]
    assert len(new)==8461
    full=review_pool(np,values,names,labels,phen)
    held=review_pool(np,{k:v[:,new] for k,v in values.items()},names,[labels[i] for i in new],phen)
    put(dest/'semantic-rank-review.json',{'family':family,'full':full,'heldout_excluding_h200':held,
        'source_index_rows':9437,'excluded_h200_source_count':len(old),'cache_sha256':sha(PARENT/'trajectory-events.jsonl'),
        'denominators':'Exception recurrences/recoveries conditional on previous witnessed error plus visible subsequent execution. Import-success and verification evidence per anchored executed action. Completion after failure/pass per recognized next assistant action. An ever-event can be more likely in long trajectories; see equal-trajectory rates, opportunity-only AUC and matched-length controls.',
        'limits':'Oracle detects recorded terminal evidence only. Import-and-print may be a valid acceptance criterion. Emitted evidence may test wrong property. No pass/fail inference about unexecuted counterfactual programs.'})
    export_summary(dest,[('full',full),('heldout_excluding_h200',held)])
    finish(core.RUN,{'metrics':{'scored_directions':len(names),'elementary_queries':len(rows),'full_trajectory_pool':9437,'heldout_pool':len(new)},
        'profile':'trajectory-b300','source':spec['source_run'],'review':'semantic-rank-review.json'})


if __name__=='__main__':
    main(sys.argv[1])
