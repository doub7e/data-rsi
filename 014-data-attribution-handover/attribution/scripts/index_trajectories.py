"""Resumable trajectory-level LoRIF index, using the validated B300 pilot path."""
import fcntl
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict

from trajectory_b300_pilot import (
    Rows, TrajectoryCollector, make_inputs, probe_head, project, OVERLAP,
    np, torch, save_file, AutoModelForCausalLM,
)
from common import ROOT, finish, get, progress, put, run_path, sha, state
from attribution_compat import require_cuda_profile


def main(partition):
    name=f'trajectory-index-{partition}'
    run=run_path(name)
    cfg=get(ROOT/'configs/trajectory-index.json')
    body=run_path('trajectory-index')/'factors'
    body.mkdir(exist_ok=True)
    identity=require_cuda_profile(cfg['profile_id'])
    state(name,'running','load_model',gpu=identity['gpu_name'])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    prep=get(run_path('prepare')/'result.json')['artifacts']
    assert prep['turns.jsonl']['sha256']==cfg['turns_ledger_sha256']
    assert prep['rows.arrow']['sha256']==cfg['row_tokens_sha256']
    assert sha(ROOT/'scripts/trajectory_b300_pilot.py')==cfg['worker_source_sha256']
    assert OVERLAP==cfg['window_overlap']
    rows=Rows()
    per_row=defaultdict(list)
    for turn in rows.turns:
        per_row[turn['row']].append((turn['start'],turn['end']))
    assert set(per_row)==set(range(cfg['corpus_rows']))
    path=ROOT/get(run_path('assets')/'result.json')['model_path']
    model=AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                              local_files_only=True,attn_implementation='sdpa').to('cuda')
    model.requires_grad_(False)
    model.enable_input_require_grads()
    model.config.use_cache=False
    model.gradient_checkpointing_disable()
    model.eval()
    assert not model.is_gradient_checkpointing and model.config.attention_dropout==0
    collector=TrajectoryCollector(model)
    assert collector.projection_hashes==cfg['projection_sha256_by_module']
    identity.update(model_revision=cfg['model_revision'],projection_sha256_by_module=collector.projection_hashes)
    layers=[{**asdict(spec),'key':f'L{i:03d}','factor_rank':cfg['storage_rank']}
            for i,spec in enumerate(collector.specs.values())]
    put(run/'contract.json',{'identity':identity,'layers':layers,'index_config_sha256':sha(ROOT/'configs/trajectory-index.json')})
    print('INDEX_READY',name,identity['gpu_name'],probe_head(model),flush=True)
    state(name,'running','index_trajectories',gpu=identity['gpu_name'])
    size=cfg['shard_size']
    assigned=[(i,start,min(start+size,len(per_row))) for i,start in enumerate(range(0,len(per_row),size))
              if i%cfg['workers']==partition]
    total=sum(end-start for _,start,end in assigned)
    committed=0
    config_sha=sha(ROOT/'configs/trajectory-index.json')
    for i,start,end in assigned:
        payload=body/f'shard-{i:06d}.safetensors'
        marker=payload.with_suffix('.json')
        with payload.with_suffix('.lock').open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            if marker.exists():
                rec=get(marker)
                assert rec['start']==start and rec['end']==end and rec['config_sha256']==config_sha
                assert payload.stat().st_size==rec['bytes']
            else:
                began=time.monotonic()
                records=[]
                buffer={}
                for j in range(start,end):
                    spans=per_row[j]
                    inputs=make_inputs(rows,j,spans,cfg['window_limit'])
                    loss,count=project(model,collector,inputs)
                    assert count==sum(b-a for a,b in spans) and np.isfinite(loss)
                    for layer,(left,right) in collector.factors(cfg['storage_rank']).items():
                        for side,item in [('left',left),('right',right)]:
                            key=(layer,side)
                            if key not in buffer:
                                buffer[key]=torch.empty((end-start,*item.shape),dtype=torch.bfloat16)
                            buffer[key][j-start].copy_(item)
                    records.append({'row':j,'nll':loss,'target_tokens':count,
                                    'replay_tokens':sum(len(ids) for ids,_ in inputs),'windows':len(inputs)})
                    if (j-start+1)%8==0:
                        progress(name,committed+j-start+1,total,'processing_shard',committed=committed,shard=i)
                        print('ROW_PROGRESS',i,j,committed+j-start+1,total,flush=True)
                tensors={}
                for layer in layers:
                    for side in ('left','right'):
                        x=buffer[layer['name'],side]
                        assert torch.isfinite(x.float()).all()
                        tensors[f"{layer['key']}.{side}"]=x.contiguous()
                partial=payload.with_suffix('.partial')
                save_file(tensors,str(partial),metadata={'start':str(start),'end':str(end),'profile_id':cfg['profile_id'],
                                                         'config_sha256':config_sha})
                digest=sha(partial)
                os.replace(partial,payload)
                put(marker,{'index':i,'start':start,'end':end,'file':payload.name,'bytes':payload.stat().st_size,
                    'sha256':digest,'seconds':time.monotonic()-began,'config_sha256':config_sha,'records':records})
                print('SHARD_COMMITTED',i,start,end,flush=True)
            committed+=end-start
            progress(name,committed,total,'committed_shard',committed=committed,shard=i)
    finish(name,{'metrics':{'indexed_trajectories':committed,'shards':len(assigned)},
                 'gpu':identity['gpu_name'],'index_config_sha256':config_sha})


if __name__=='__main__':
    main(int(sys.argv[1]))
