"""Recompute chosen H200 query aggregates on B300 with exactly the frozen masks."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

from trajectory_b300_pilot import (
    TrajectoryCollector, SDPBackend, head_loss_and_gradient, probe_head, project, sdpa_kernel,
)
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from attribution_compat import require_attribution_compatibility, require_cuda_profile
from common import ROOT, finish, get, progress, put, run_path, sha, state
from completion_b300_attribution import CFG, DEVICE, INDEX, PROFILE, load_factors
from tbv2_attribution import SETUP, score, candidate_examples

RUN = os.environ.get('BEHAVIOR_B300_RUN','behavior-scale-b300')
if RUN not in ('behavior-scale-b300','behavior-scale-brace-b300','async-dispatch-b300'):
    raise ValueError('Unexpected B300 scoring run id')
DEST = run_path(RUN)


def digest(metadata):
    return hashlib.sha256(json.dumps(metadata,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def scope_intervals(q, scope):
    start,end = q['target_start'],q['target_end']
    if not 0<start<end<=len(q['ids']):
        raise ValueError(f"Invalid full target {q['id']}: {start},{end}")
    spans = q['scopes'][scope]
    previous = start
    for a,b in spans:
        if not all(type(i) is int for i in (a,b)) or not previous<=a<b<=end:
            raise ValueError(f"Overlapping or misaligned {scope} spans in {q['id']}")
        previous=b
    if not spans or (scope=='full' and sum(b-a for a,b in spans)!=end-start):
        raise ValueError(f"Incomplete {scope} scope in {q['id']}")
    return tuple(tuple(pair) for pair in spans)


def load_selection(requested):
    selection = get(DEST/'selection.json')
    stem = selection.get('source_run','behavior-scale-format-attribution')
    if Path(stem).name != stem:
        raise ValueError('Expected H200 run id')
    src = run_path(stem)
    if not (src/'complete.json').exists():
        raise RuntimeError('H200 source run has not completed')
    query_plan = src/'query-plan.json'
    token_file = src/'query-tokens.json'
    scope_file = src/'scope-plan.json'
    tokens = get(token_file)
    if tokens['query_plan_sha256'] != sha(query_plan):
        raise ValueError('Frozen tokens differ from H200 query plan')
    runtime = get(src/'query-runtime.json')
    frozen = get(scope_file)
    token_sha = sha(token_file)
    if runtime['identity']['profile_id'] != 'turn-h200':
        raise ValueError('Expected a turn-h200 source')
    if (frozen['token_file_sha256'] != token_sha or runtime['token_file_sha256'] != token_sha
            or frozen['query_plan_sha256'] != tokens['query_plan_sha256']
            or runtime['query_plan_sha256'] != tokens['query_plan_sha256']):
        raise ValueError('H200 runtime, token export and group weights disagree')
    groups = frozen['aggregates']
    all_groups = {g['id']:g for g in groups}
    names = requested or selection['aggregate_ids']
    if (not names or len(set(names))!=len(names) or len(all_groups)!=len(groups)
            or set(names)-set(all_groups)):
        raise ValueError('Unknown, duplicate or empty aggregate selection')
    by_id = {q['id']:q for q in tokens['queries']}
    if len(by_id)!=len(tokens['queries']):
        raise ValueError('Duplicated elementary query ids')
    by_query = defaultdict(lambda: defaultdict(list))
    for j,name in enumerate(names):
        g = all_groups[name]
        nonzero = []
        for qid,w in g['weights'].items():
            if not math.isfinite(w) or qid not in by_id:
                raise ValueError(f'Invalid H200 weight or query in {name}: {qid}')
            if w:
                spans=scope_intervals(by_id[qid],g['scope'])
                nonzero.append((qid,w))
                by_query[qid][spans].append((j,w,g['scope']))
        if not nonzero:
            raise ValueError(f'Empty aggregate {name}')
    out = [(q,by_query[q['id']]) for q in tokens['queries'] if q['id'] in by_query]
    signature = {
        'source_run':stem,'h200_query_plan_sha256':sha(query_plan),'h200_query_tokens_sha256':token_sha,
        'h200_scope_plan_sha256':sha(scope_file),'selection_sha256':sha(DEST/'selection.json'),
        'aggregate_ids':names,'selected_weights':{n:all_groups[n] for n in names},
        'b300_index_manifest_sha256':sha(INDEX/'manifest.json'),'implementation_sha256':sha(Path(__file__)),
    }
    options = get(src/'curvature-summary.json')['options'] if (src/'curvature-summary.json').exists() else SETUP['curvature']
    return out,signature,options


def model_collector(manifest):
    assets = get(run_path('assets')/'result.json')
    model = AutoModelForCausalLM.from_pretrained(ROOT/assets['model_path'],dtype=torch.bfloat16,
                local_files_only=True,attn_implementation='sdpa').to(DEVICE)
    model.requires_grad_(False)
    model.enable_input_require_grads()
    model.config.use_cache=False
    model.gradient_checkpointing_disable()
    model.eval()
    if model.is_gradient_checkpointing or model.config.attention_dropout != 0:
        raise RuntimeError('B300 trajectory index numerical configuration mismatch')
    col = TrajectoryCollector(model)
    identity = require_cuda_profile(PROFILE)
    identity.update(model_revision=assets['model_revision'],projection_sha256_by_module=col.projection_hashes)
    require_attribution_compatibility(manifest['metadata'],identity)
    return model,col,identity


def shared_scopes(model,collector,tokens,scopes,consume):
    """Use the same hidden states, distinct token-mean CE gradients and fresh hook sums."""
    ids = torch.tensor(tokens,device=DEVICE,dtype=torch.long)[None]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        hidden = model.model(input_ids=ids,use_cache=False).last_hidden_state
        for i,spans in enumerate(scopes):
            count = sum(b-a for a,b in spans)
            collector.gradients.clear()
            loss,grad = head_loss_and_gradient(model,hidden,ids,spans,count)
            hidden.backward(grad,retain_graph=i+1<len(scopes))
            consume(spans,collector.gradients,float(loss.detach()),count)
    collector.gradients.clear()


def test_shared_backwards(model,collector,tokens):
    """Check one contiguous and one disjoint CE mask against recomputation."""
    ids = tokens[:min(64,len(tokens))]
    n = len(ids)
    if n<10:
        raise ValueError('Need at least ten tokens in a query for numerical validation')
    scopes = (((2,n),),((1,3),(n-3,n-1)))
    measured = {}
    def capture(spans,grads,loss,count):
        measured[spans]=({k:v.detach().clone() for k,v in grads.items()},loss,count)
    shared_scopes(model,collector,ids,scopes,capture)
    report=[]
    for spans in scopes:
        ref_loss,ref_count=project(model,collector,[(ids,spans)])
        g,loss,count=measured.pop(spans)
        if set(g)!=set(collector.gradients) or ref_count!=count:
            raise RuntimeError('Numerical check gradients have different module or token coverage')
        diff=torch.stack([(v-collector.gradients[k]).norm() for k,v in g.items()])
        norm=torch.stack([v.norm() for v in collector.gradients.values()])
        report.append({'target_tokens':count,'loss_abs_error':abs(ref_loss-loss),
                       'relative_l2':float(diff.norm()/norm.norm().clamp_min(1e-15)),
                       'max_layer_relative_l2':float((diff/norm.clamp_min(1e-12)).max())})
    collector.gradients.clear()
    return report


def gradients(rows,spec,manifest):
    state(RUN,'running','b300_query_gradients')
    file=DEST/'query-gradients.safetensors'
    proof=DEST/'query-runtime.json'
    signature=digest(spec)
    if file.exists() and proof.exists():
        doc=get(proof)
        if doc['signature']==signature and sha(file)==doc['gradient_file_sha256']:
            require_attribution_compatibility(manifest['metadata'],doc['identity'])
            return load_file(file,device=DEVICE)
    model,col,identity=model_collector(manifest)
    head=probe_head(model)
    check=test_shared_backwards(model,col,rows[0][0]['ids'])
    shared=all(v['loss_abs_error']<=2e-5 and v['relative_l2']<=1e-4
               and v['max_layer_relative_l2']<=1e-3 for v in check)
    put(DEST/'shared-backward-check.json',{'layers':len(col.specs),'head_reference_loss':head,
        'comparison_to_independent_backwards':check,'use_shared_forward':shared})
    print('B300_QUERY_READY',identity['gpu_name'],len(rows),len(spec['aggregate_ids']),shared,flush=True)
    checkpoint=DEST/f'aggregate-checkpoint-{signature[:16]}.safetensors'
    done,metrics=0,[]
    if checkpoint.exists():
        with safe_open(checkpoint,framework='pt') as f:
            meta=f.metadata()
        assert meta['signature']==signature and meta['shared']==str(shared)
        done=int(meta['queries_finished'])
        metrics=json.loads(meta['metrics'])
        sums=load_file(checkpoint,device=DEVICE)
    else:
        sums={l['name']:torch.zeros((len(spec['aggregate_ids']),l['projected_input_dim'],
               l['projected_output_dim']),device=DEVICE,dtype=torch.float64) for l in manifest['layers']}
    n_layers=len(manifest['layers'])
    for j,(q,scoped) in enumerate(rows):
        if j<done:
            continue
        ids=q['ids']
        # If the H200 replay needed a left crop, preserve all supervised
        # positions and their causal context with that same whole-turn window.
        end=q['target_end']
        left=max(0,end-CFG['window_limit'])
        if left>=q['target_start']:
            raise ValueError(f"Target itself spans multiple H200 windows; export exact windows for {q['id']}")
        ids=ids[left:end]
        local={tuple((a-left,b-left) for a,b in spans):refs for spans,refs in scoped.items()}
        def add(spans,grads,loss,count):
            if not math.isfinite(loss) or len(grads)!=n_layers:
                raise ValueError(f"Invalid gradient or NLL for {q['id']}")
            for index,w,scope in local[spans]:
                for k,g in grads.items():
                    sums[k][index].add_(g,alpha=w)
            metrics.append({'query':q['id'],'scope_aliases':sorted({t[2] for t in local[spans]}),
                'span_sha256':digest([(a+left,b+left) for a,b in spans]),
                'left_crop':q.get('prefix_tokens_removed',0)+left,'target_tokens':count,
                'replay_tokens':spans[-1][1],'mean_target_nll':loss})
        # H200's scoped_gradient ends the causal replay at the last selected
        # target. Share only across masks with exactly the same replay length.
        by_end=defaultdict(list)
        for spans in local:
            by_end[spans[-1][1]].append(spans)
        for b,span_sets in by_end.items():
            if shared and len(span_sets)>1:
                shared_scopes(model,col,ids[:b],span_sets,add)
            else:
                for spans in span_sets:
                    loss,count=project(model,col,[(ids[:b],spans)])
                    add(spans,col.gradients,loss,count)
        if (j+1)%16==0 and j+1<len(rows):
            temp=checkpoint.with_suffix('.partial')
            save_file({k:v.cpu() for k,v in sums.items()},str(temp),metadata={
                'signature':signature,'shared':str(shared),'queries_finished':str(j+1),
                'metrics':json.dumps(metrics,separators=(',',':'))})
            os.replace(temp,checkpoint)
        progress(RUN,j+1,len(rows),'b300_query_gradients',distinct_scope_backwards=len(metrics))
        print('B300_ELEMENTARY',j+1,len(rows),q['id'],len(local),flush=True)
    for hook in col.handles:
        hook.remove()
    del model,col
    aggregate={k:v.float().contiguous() for k,v in sums.items()}
    if not all(bool(v.isfinite().all()) for v in aggregate.values()):
        raise ValueError('Non-finite aggregated gradient')
    temp=file.with_suffix('.partial')
    save_file({k:v.cpu() for k,v in aggregate.items()},str(temp))
    os.replace(temp,file)
    put(proof,{'signature':signature,'identity':identity,'source':spec,'queries':metrics,
               'names':spec['aggregate_ids'],'mean_reduction':'selected tokens per elementary example and scope',
               'gradient_file_sha256':sha(file),'accumulator_dtype':'float64','score_dtype':'float32',
               'shared_forward':shared})
    return aggregate


def main(requested):
    torch.set_num_threads(4)
    torch.manual_seed(CFG.get('projection_seed',42))
    torch.backends.cuda.matmul.allow_tf32=False
    require_cuda_profile(PROFILE)
    rows,spec,options=load_selection(requested)
    if (DEST/'complete.json').exists():
        if get(DEST/'query-runtime.json')['signature']!=digest(spec):
            raise ValueError('Completed run has a different selection; use a new run')
        return
    manifest=get(INDEX/'manifest.json')
    queries=gradients(rows,spec,manifest)
    names=spec['aggregate_ids']
    factors,ledger=load_factors(manifest,run=RUN)
    ids=list(range(manifest['num_examples']))
    values,stats=score(queries,factors,ids,manifest['layers'],run=RUN,
                       index_unit='trajectory',curvature_options=options)
    fname=DEST/'scores.npz'
    temp=DEST/'scores.partial.npz'
    np.savez_compressed(temp,trajectory_index=ids,query_id=names,**values)
    os.replace(temp,fname)
    put(DEST/'curvature-summary.json',{'source':'full B300 individual trajectories','options':options,
                                       'exact_trajectory_examples':len(ids),'layers':stats})
    candidate_examples(values,ids,[{'id':k} for k in names],ledger=ledger,dest=DEST)
    if RUN=='behavior-scale-brace-b300':
        from behavior_scale_brace_b300_retrieval import review
    else:
        from behavior_scale_b300_retrieval import review
    review(values,names,ledger,DEST)
    finish(RUN,{'metrics':{'aggregate_queries':len(names),'elementary_turns':len(rows),
             'distinct_scope_backwards':sum(len(groups) for q,groups in rows),
             'curvature_trajectories':len(ids),'projected_layers':len(manifest['layers'])},
             'selected_aggregates':names,'score_source':'scores.npz','source_h200':spec['source_run'],
             'qualitative_review_status':'pending'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aggregate',action='append',help='Selected H200 aggregate; repeat to select several')
    main(parser.parse_args().aggregate)
