"""Which supervised tokens the upstream ColdStart SFT actually trained on, row by row.

    lf_truncation_plan.py plan     -> runs/trajectory-index-32k/truncation-plan.json
    lf_truncation_plan.py verify   -> runs/trajectory-index-32k/truncation-verify.json   (needs the LLaMA-Factory fork)

Upstream training (002 evidence/upstream-32k-base.yaml): mlfoundations/llama-factory@d20b866, template qwen3,
cutoff_len 32768, mask_history false, train_on_prompt false.  SupervisedDatasetProcessor encodes (source, target)
pairs in order; a pair is skipped once 32,768 tokens are used, and the pair that crosses the budget is cut by
infer_seqlen (copied verbatim below).  The qwen3 ReasoningTemplate prefixes '<think>\\n\\n</think>\\n\\n' (4 tokens,
supervised) to every target that contains neither '<think>\\n' nor '\\n</think>\\n\\n' -- true for all 205,393
assistant turns of this dataset -- so each upstream target is 4 tokens longer than in the index rendering.

The trajectory index renders rows with qwen3_nothink pairs (runs/prepare: same slots, no empty think).  The plan
applies the upstream lengths (target + 4) to decide what is kept, then maps the kept part back to the index
rendering: kept source = source[:s]; kept target = target[:max(0, t' - 4)] (the 4 empty-think tokens come first).
`verify` runs the real processor with template qwen3 on sampled rows and checks input_ids and labels token for
token against the simulated upstream sequence.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, now, put, run_path, sha  # noqa: E402

CUT = 32768
EMPTY_LEN = 4
RUN = 'trajectory-index-32k'
MODEL = 'assets/hub/models--open-thoughts--OpenThinkerAgent-8B-ColdStartSFTForRL/snapshots/5f497cf74a99f67265ef41a4a91698b3e505c660'


def infer_seqlen(source_len, target_len, cutoff_len):
    """mlfoundations/llama-factory@d20b866 src/llamafactory/data/processor/processor_utils.py"""
    if target_len * 2 < cutoff_len:  # truncate source
        max_target_len = cutoff_len
    elif source_len * 2 < cutoff_len:  # truncate target
        max_target_len = cutoff_len - source_len
    else:  # truncate both
        max_target_len = int(cutoff_len * (target_len / (source_len + target_len)))
    new_target_len = min(max_target_len, target_len)
    max_source_len = max(cutoff_len - new_target_len, 0)
    new_source_len = min(max_source_len, source_len)
    return new_source_len, new_target_len


def pairs_of(spans, n_ids):
    """(src_start, src_len, tgt_start, tgt_len) per assistant turn of the index rendering."""
    out, prev = [], 0
    for a, b in spans:
        assert prev <= a < b, (prev, a, b)
        out.append((prev, a - prev, a, b - a))
        prev = b
    assert prev == n_ids, (prev, n_ids)
    return out


def simulate(pairs, extra=EMPTY_LEN, cutoff=CUT):
    """Upstream-length truncation. Returns per kept pair (k, s, t_upstream)."""
    total, kept = 0, []
    for k, (_, src, _, tgt) in enumerate(pairs):
        if total >= cutoff:
            break
        s, t = infer_seqlen(src, tgt + extra, cutoff - total)
        total += s + t
        kept.append((k, s, t))
    return kept


def load():
    t = pa.ipc.open_file(pa.memory_map(str(run_path('prepare') / 'rows.arrow'), 'r')).read_all()
    n = []
    for ch in t['ids'].chunks:
        o = ch.offsets.to_pylist()
        n.extend(o[i + 1] - o[i] for i in range(len(o) - 1))
    spans = defaultdict(list)
    for line in open(run_path('prepare') / 'turns.jsonl'):
        x = json.loads(line)
        assert x['encoding'] == 'qwen3_nothink'
        spans[x['row']].append((x['start'], x['end']))
    return t, n, {r: sorted(v) for r, v in spans.items()}


def row_plan(r, n_ids, spans):
    pairs = pairs_of(spans, n_ids)
    kept = simulate(pairs)
    full = len(kept) == len(pairs) and all(s == p[1] and t == p[3] + EMPTY_LEN for (_, s, t), p in zip(kept, pairs))
    segs, new_spans, pos = [], [], 0
    for k, s, t in kept:
        a, src, b, tgt = pairs[k]
        segs.append((a, a + s))
        pos += s
        tk = max(0, t - EMPTY_LEN)
        if tk:
            segs.append((b, b + tk))
            new_spans.append((pos, pos + tk))
            pos += tk
    return {'row': r, 'affected': not full, 'pairs': len(pairs), 'kept_pairs': len(kept),
            'upstream_tokens': sum(p[1] + p[3] + EMPTY_LEN for p in pairs),
            'upstream_kept_tokens': sum(s + t for _, s, t in kept),
            'index_tokens': n_ids, 'new_tokens': pos,
            'target_tokens': sum(p[3] for p in pairs), 'kept_target_tokens': sum(b - a for a, b in new_spans),
            'boundary': None if full else {'k': kept[-1][0], 's': kept[-1][1], 'src_len': pairs[kept[-1][0]][1],
                                           't_upstream': kept[-1][2], 'tgt_len_upstream': pairs[kept[-1][0]][3] + EMPTY_LEN},
            'segments': None if full else segs, 'spans': None if full else new_spans}


def plan():
    _, n, spans = load()
    rows = [row_plan(r, n[r], spans[r]) for r in range(len(n))]
    aff = [x for x in rows if x['affected']]
    tgt = sum(x['target_tokens'] for x in rows)
    kept = sum(x['kept_target_tokens'] if x['affected'] else x['target_tokens'] for x in rows)
    summary = {'rows': len(rows), 'affected_rows': len(aff),
               'affected_rows_index_len_le_32768': sum(x['index_tokens'] <= CUT for x in aff),
               'boundary_source_truncated': sum(x['boundary']['s'] < x['boundary']['src_len'] for x in aff),
               'boundary_target_partly_kept': sum(0 < x['boundary']['t_upstream'] < x['boundary']['tgt_len_upstream'] for x in aff),
               'target_tokens': tgt, 'kept_target_tokens': kept, 'kept_share': kept / tgt,
               'max_new_tokens': max(x['new_tokens'] for x in rows if x['affected']) if aff else 0}
    put(run_path(RUN) / 'truncation-plan.json', {
        'at': now(), 'definition': __doc__, 'cutoff': CUT, 'empty_think_tokens_per_target': EMPTY_LEN,
        'rows_arrow_sha256': sha(run_path('prepare') / 'rows.arrow'), 'turns_sha256': sha(run_path('prepare') / 'turns.jsonl'),
        'summary': summary, 'affected': aff})
    print(json.dumps(summary, indent=1))


def verify():
    from transformers import AutoTokenizer
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.data.processor import processor_utils
    from llamafactory.hparams import DataArguments
    from llamafactory.extras.constants import IGNORE_INDEX
    import glob
    import inspect
    import pyarrow.parquet as pq
    assert inspect.getsource(processor_utils.infer_seqlen).split('"""')[-1].split() == \
        inspect.getsource(infer_seqlen).split('"""')[-1].split(), 'infer_seqlen differs from the fork'
    p = json.load(open(run_path(RUN) / 'truncation-plan.json'))
    t, n, spans = load()
    files = sorted(glob.glob(str(ROOT / 'assets/hub/datasets--open-thoughts--OpenThoughts-Agent-SFT-ColdStartForRL-10K/snapshots/*/data/*.parquet')))
    conv = []
    for f in files:
        conv.extend(pq.read_table(f, columns=['conversations']).to_pylist())
    tok = AutoTokenizer.from_pretrained(ROOT / MODEL, local_files_only=True)
    args = DataArguments(template='qwen3', cutoff_len=CUT)
    tpl = get_template_and_fix_tokenizer(tok, args)
    assert type(tpl).__name__ == 'ReasoningTemplate' and tpl.thought_words == ('<think>\n', '\n</think>\n\n')
    proc = SupervisedDatasetProcessor(template=tpl, tokenizer=tok, processor=None, data_args=args)
    empty = tok.encode('<think>\n\n</think>\n\n', add_special_tokens=False)
    assert len(empty) == EMPTY_LEN
    aff = {x['row']: x for x in p['affected']}
    rng = random.Random(20261206)
    src_cut = [r for r, x in aff.items() if x['boundary']['s'] < x['boundary']['src_len']]
    near = [r for r, x in aff.items() if x['index_tokens'] <= CUT]
    sample = sorted(set(rng.sample(sorted(aff), 40) + src_cut[:10] + near[:10] +
                        rng.sample([r for r in range(len(n)) if r not in aff], 10)))
    results, bad = [], 0
    for r in sample:
        ids = t['ids'][r].as_py()
        pairs = pairs_of(spans[r], n[r])
        msgs = [{'role': m['role'], 'content': m['content']} for m in conv[r]['conversations']]
        assert [m['role'] for m in msgs] == ['user', 'assistant'] * (len(msgs) // 2)
        lf_ids, lf_labels = proc._encode_data_example(prompt=msgs[:-1], response=msgs[-1:], system=None, tools=None,
                                                      images=[], videos=[], audios=[])
        sim_ids, sim_labels = [], []
        for k, s, tt in simulate(pairs):
            a, src, b, tgt = pairs[k]
            up_target = empty + ids[b:b + tgt]
            sim_ids += ids[a:a + s] + up_target[:tt]
            sim_labels += [IGNORE_INDEX] * s + up_target[:tt]
        ok_ids, ok_labels = lf_ids == sim_ids, lf_labels == sim_labels
        bad += not (ok_ids and ok_labels)
        results.append({'row': r, 'affected': r in aff, 'lf_len': len(lf_ids), 'sim_len': len(sim_ids),
                        'ids_equal': ok_ids, 'labels_equal': ok_labels,
                        'lf_supervised': sum(x != IGNORE_INDEX for x in lf_labels)})
        print('ROW', r, r in aff, len(lf_ids), len(sim_ids), ok_ids, ok_labels, flush=True)
    put(run_path(RUN) / 'truncation-verify.json', {
        'at': now(), 'template': 'qwen3', 'cutoff_len': CUT, 'llamafactory_file': processor_utils.__file__,
        'sampled_rows': len(sample), 'mismatches': bad, 'boundary_source_cut_rows_checked': len(set(src_cut[:10])),
        'rows': results})
    print('VERIFY', len(sample), 'mismatches', bad)
    assert bad == 0


if __name__ == '__main__':
    {'plan': plan, 'verify': verify}[sys.argv[1]]()
