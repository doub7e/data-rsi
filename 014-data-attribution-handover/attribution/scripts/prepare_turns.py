"""Create an immutable per-row token store and a one-entry-per-assistant-turn ledger."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments

from common import ROOT, CONFIG as cfg, finish, get, progress, run_path, sha, state

META_FIELDS = ('task', 'trial_name', 'episode', 'run_id')
SCHEMA = pa.schema([('ids', pa.list_(pa.int32()))])


def normalized(raw):
    """Map assistant targets to their raw message position; merge adjacent user context."""
    messages = []
    origins = []
    system = None
    for i, m in enumerate(raw):
        role, content = m['role'], m['content']
        if not isinstance(content, str):
            raise ValueError('non-string message')
        if role == 'system' and i == 0:
            system = content
        elif role == 'user' and messages and messages[-1]['role'] == 'user':
            messages[-1]['content'] += '\n\n' + content
        elif role in ('user', 'assistant'):
            messages.append(dict(role=role, content=content))
            if role == 'assistant':
                origins.append(i)
        else:
            raise ValueError(f'unsupported role {role!r}')
    while messages and messages[-1]['role'] == 'user':
        messages.pop()
    if (not messages or len(messages) % 2
            or any(m['role'] != ('user' if i % 2 == 0 else 'assistant') for i, m in enumerate(messages))):
        raise ValueError('unpaired messages')
    return system, messages, origins


def encode(tok, tpl, raw):
    ids = []
    spans = []
    try:
        system, messages, origins = normalized(raw)
    except ValueError:
        # Explicitly preserve the source roles and targets for non-alternating rows.
        for i, msg in enumerate(raw):
            role, content = msg['role'], msg['content']
            if role not in ('user','system','assistant','tool') or not isinstance(content,str):
                raise ValueError(f'unsupported message at {i}')
            ids.extend(tok.encode(f'<|im_start|>{role}\n', add_special_tokens=False))
            start = len(ids)
            ids.extend(tok.encode(content + '<|im_end|>\n', add_special_tokens=False))
            if role == 'assistant':
                spans.append((i, start, len(ids)))
        return ids, spans, 'explicit_chatml_non_alternating'
    pairs = tpl.encode_multiturn(tok, messages, system, None)
    assert len(pairs) == len(origins)
    for origin, (source, target) in zip(origins, pairs):
        ids.extend(source)
        start = len(ids)
        ids.extend(target)
        spans.append((origin, start, len(ids)))
    return ids, spans, 'qwen3_nothink'


def main():
    dest = run_path('prepare')
    state('prepare', 'running', 'tokenize')
    if (dest / 'complete.json').exists():
        return
    assets = get(run_path('assets') / 'result.json')
    assert assets['dataset_revision'] == cfg['dataset_revision']
    tok = AutoTokenizer.from_pretrained(ROOT / assets['model_path'], local_files_only=True)
    tpl = get_template_and_fix_tokenizer(tok, DataArguments(template='qwen3_nothink'))
    assert type(tpl).__name__ == 'Template', type(tpl)
    # A focused gate for current- and previous-turn reasoning preservation and token boundaries.
    example = [{'role':'user','content':'Task'}, {'role':'assistant','content':'<think>prior</think>\nfirst'},
               {'role':'user','content':'Observation'}, {'role':'assistant','content':'<think>current</think>\nsecond'}]
    ids, spans, encoding = encode(tok, tpl, example)
    assert len(spans) == 2 and encoding == 'qwen3_nothink'
    for (_, start, end), needle in zip(spans, ('<think>prior</think>', '<think>current</think>')):
        assert start > 0 and needle in tok.decode(ids[start:end], skip_special_tokens=False)
    assert ids[:spans[0][2]] == encode(tok, tpl, example[:2])[0]
    counter = Counter()
    seq_lengths, target_lengths = [], []
    seen = set()
    nrows = 0
    limit = cfg['sequence_limit']
    (dest / 'data').mkdir(exist_ok=True)
    parts = [dest / name for name in ['rows.arrow.partial', 'turns.jsonl.partial', 'data/train.jsonl.partial']]
    with pa.OSFile(str(parts[0]), 'wb') as stream, pa.ipc.new_file(stream, SCHEMA) as writer, parts[1].open('w') as manifest, parts[2].open('w') as viewer:
        for item in assets['dataset_files']:
            path = ROOT / item['path']
            assert sha(path) == item['sha256']
            parquet = pq.ParquetFile(path)
            cols = ['conversations', *[f for f in META_FIELDS if f in parquet.schema_arrow.names]]
            for batch in parquet.iter_batches(batch_size=32, columns=cols):
                tokens = []
                for row in batch.to_pylist():
                    raw = row['conversations']
                    ids, spans, how = encode(tok, tpl, raw)
                    targets = sum(m['role'] == 'assistant' for m in raw)
                    assert len(spans) == targets, (nrows, len(spans), targets)
                    counter[how] += 1
                    tokens.append(ids)
                    meta = {f: row.get(f) for f in META_FIELDS}
                    # A deterministic raw-dialogue preview for the board, with full data in the pinned parquet.
                    if nrows < 128:
                        viewer.write(json.dumps(dict(conversations=raw, published_row=nrows, **meta), ensure_ascii=False) + '\n')
                    for origin, start, end in spans:
                        assert 0 < start < end <= len(ids)
                        length, target = min(end, limit), end - start
                        windows = (target + limit - 2) // (limit - 1)
                        left = max(0, end - limit) if windows == 1 else max(0, start - (limit - 1))
                        identity = hashlib.sha256()
                        identity.update(np.asarray(ids[:end], dtype='<i4').tobytes())
                        identity.update(start.to_bytes(8, 'little'))
                        h = identity.hexdigest()
                        counter['duplicate_encoded_prefix_target'] += h in seen
                        seen.add(h)
                        counter['context_over_limit'] += end > limit
                        counter['target_chunked'] += windows > 1
                        counter['replay_tokens_upper_bound'] += length if windows == 1 else windows * limit
                        counter['target_tokens'] += target
                        seq_lengths.append(length)
                        target_lengths.append(target)
                        manifest.write(json.dumps({
                            'index':counter['turns'], 'row':nrows, 'message_index':origin,
                            'start':start, 'end':end, 'left':left, 'fingerprint':h,
                            'encoding':how, **meta,
                        }, ensure_ascii=False) + '\n')
                        counter['turns'] += 1
                    nrows += 1
                writer.write_batch(pa.record_batch([pa.array(tokens, type=SCHEMA.field('ids').type)], schema=SCHEMA))
                progress('prepare', nrows, cfg['published_rows'], 'tokenize', assistant_turns=counter['turns'])
    assert nrows == cfg['published_rows']
    artifacts = {}
    for partial, name in zip(parts, ['rows.arrow', 'turns.jsonl', 'data/train.jsonl']):
        target = dest / name
        os.replace(partial, target)
        artifacts[name] = {'sha256':sha(target), 'bytes':target.stat().st_size}
    quantiles = [0,0.25,0.5,0.9,0.95,0.99,1]
    finish('prepare', {
        'metrics':dict(counter, published_rows=nrows, distinct_encoded_turns=len(seen)),
        'length_q':quantiles, 'replay_prefix_length':np.quantile(seq_lengths, quantiles).tolist(),
        'target_length':np.quantile(target_lengths, quantiles).tolist(),
        'loss_contract':{'template':'LLaMA-Factory qwen3_nothink, training-style replay proxy; shipped inference Jinja can remove earlier reasoning',
                         'supervision':'Only current assistant target, CE including the causal shift and template turn end',
                         'normalization':'Per-target-token mean',
                         'over_limit':'Keep target intact, truncate earlier context to 40960; overlong targets use windows and sum projected gradients before factorization'},
        'board_training_data':'Raw dialogue preview, first 128 published rows',
        'artifacts':artifacts,
    })
    print('PREPARE_COMPLETE',dict(counter, published_rows=nrows),flush=True)


if __name__ == '__main__':
    main()
