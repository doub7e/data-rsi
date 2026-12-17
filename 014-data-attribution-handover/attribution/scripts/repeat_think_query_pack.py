"""Freeze behavior labels and per-prefix signed weights before scoring."""
import hashlib
import json
from collections import Counter, defaultdict

from behavior_native_parser_baseline import pinned_parser
from behavior_scale_format import classify_response
from common import CONFIG, ROOT, get, now, put, run_path, sha, state
from repeat_think_sample import AUDIT, RUN as SAMPLED

DEST = run_path(AUDIT)
SOURCE = run_path(SAMPLED)
JOB = 'lorif-think-score-1205'
MARKERS = {151667, 151668}
MIN_SIDE = 2


def register():
    if (DEST/'run.json').exists():
        return
    put(DEST/'run.json',{
        'schema_version':1, 'id':AUDIT, 'title':'LoRIF · 同一失败前缀重复 think 的全库归因',
        'kind':'analysis','status':'planned','created_at':now(),
        'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
        'parameters':{'sampling_run':SAMPLED,'model_revision':CONFIG['model_revision'],
                      'score_pool':'All 19,968 previously committed H200 training turns',
                      'query':'Within exactly identical prefix, natural-termination mean of repeated opens minus single nonempty closed block. Equal prefix weight, full native per-token NLL.',
                      'min_labels_per_prefix_and_panel':MIN_SIDE},
        'sources':{k:f'runs/{AUDIT}/{v}.json' for k,v in
                   [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':label,'path':f'runs/{AUDIT}/{f}'} for label,f in [
            ('实际样本、查询权重与原始 IDs','query-pack.json'),
            ('行为标签与原版解析回执','parser-comparison.json'),
            ('全部投影分数','scores.npz'),
            ('原始召回训练上下文','head-evidence.json'),
            ('样本解释与 split-half','REPORT.md'),
        ]],
    })
    state(AUDIT,'planned','awaiting_fixed_seed_panel')


def intervals(points):
    out = []
    for i in sorted(points):
        if out and out[-1][1] == i:
            out[-1][1] = i+1
        else:
            out.append([i,i+1])
    return out


def ranges(ids, marks):
    assert marks['opening_positions']
    last = marks['closing_positions'][-1] if marks['closing_positions'] else len(ids)
    return {
        'full': [[0,len(ids)]],
        'first_two': [[0,2]],
        'later_tags': intervals(i for i in range(2,len(ids)) if ids[i] in MARKERS),
        'body': intervals(i for i in range(2,last) if ids[i] not in MARKERS),
        'post_thought': intervals(i for i in range(max(2,last+1),len(ids)) if ids[i] not in MARKERS),
    }


def pair_groups(rows):
    pairs = defaultdict(lambda:{True:[],False:[]})
    for row in rows:
        ctx = row['prefix_id']
        label = row['behavior']
        batch = row['panel']
        pairs[batch,ctx][label].append(row)
        if batch=='fresh':
            pairs['fresh_even' if row['repeat_index']%2==0 else 'fresh_odd',ctx][label].append(row)
            primary = 'double_open' if row['shape']['prior_to_first_close']>1 else 'reopened'
            if not label or primary=='double_open':
                pairs['fresh_double_open',ctx][label].append(row)
            if not label or primary=='reopened':
                pairs['fresh_reopened',ctx][label].append(row)
            if label and primary=='double_open':
                pairs['fresh_double_vs_empty_reopen',ctx][True].append(row)
            if label and primary=='reopened' and row['shape']['first_block_empty']:
                pairs['fresh_double_vs_empty_reopen',ctx][False].append(row)
    return pairs


def freeze():
    assert (DEST/'run.json').exists()
    assert (SOURCE/'complete.json').exists()
    sample_evidence = SOURCE/'sample-evidence.json'
    path = DEST/'query-pack.json'
    if path.is_file():
        prior = get(path)
        assert prior['sample_evidence_sha256'] == sha(sample_evidence)
        return prior
    evidence = get(sample_evidence)
    parser = pinned_parser()
    records = []
    parser_counts = defaultdict(Counter)
    prefix_by_context = {}
    for sample in evidence['samples']:
        path = ROOT/sample['artifact']
        assert sha(path)==sample['sha256']
        d = get(path)
        prompt = d['native']['prompt_token_ids']
        ids = d['native']['completion_token_ids']
        assert hashlib.sha256(json.dumps(prompt).encode()).hexdigest() == sample['prompt_ids_sha256']
        context = sample['context']
        if context in prefix_by_context:
            assert prompt==prefix_by_context[context]
        else:
            prefix_by_context[context] = prompt
        marks = sample['shape']
        label = marks['kind']
        parsed = classify_response(parser,{'choices':[{'message':d['message'],
                                                         'finish_reason':marks['finish']}]})
        parser_counts[sample['panel'],context,label][parsed['outcome']] += 1
        if label not in ('repeat','single_nonempty') or marks['finish']!='stop':
            continue
        offsets = ranges(ids, marks)
        records.append({
            'id':f"{sample['panel']}:{context}:{sample['seed']}",
            'prefix_id':context, 'seed':sample['seed'],'behavior':label=='repeat',
            'prompt_token_ids':prompt,'completion_token_ids':ids,
            'local_spans':offsets['body'],'scopes':offsets,
            'panel':sample['panel'],'repeat_index':sample['repeat_index'],'task':sample['task'],
            'shape':marks,'parser':parsed,'source':sample['artifact'],'source_sha256':sample['sha256'],
        })
    outcome_counts = [{'panel':k[0],'prefix_id':k[1],'label':k[2],'parser_outcomes':dict(v)}
                      for k,v in sorted(parser_counts.items())]
    put(DEST/'parser-comparison.json',outcome_counts)
    pairs = pair_groups(records)
    prefixes = sorted(prefix_by_context)
    available = {b:{x for x in prefixes if min(len(v) for v in pairs[b,x].values())>=MIN_SIDE}
                 for b in ('fresh','archive','fresh_even','fresh_odd','fresh_double_open','fresh_reopened','fresh_double_vs_empty_reopen')}
    overlapping = available['fresh'] & available['archive']
    halves = available['fresh_even'] & available['fresh_odd']
    groups = {}

    def add(name,batch,wanted):
        if not wanted:
            return
        weights = {}
        for context in sorted(wanted):
            for pol,side in pairs[batch,context].items():
                assert side
                weights.update({x['id']:(1 if pol else -1)/(len(wanted)*len(side)) for x in side})
        assert abs(sum(weights.values()))<1e-10
        groups[name] = {'prefixes':sorted(wanted), 'weights':weights}
    add('fresh', 'fresh', available['fresh'])
    add('archive_overlap', 'archive', overlapping)
    add('fresh_overlap', 'fresh', overlapping)
    add('fresh_even', 'fresh_even', halves)
    add('fresh_odd', 'fresh_odd', halves)
    add('fresh_double_open','fresh_double_open',available['fresh_double_open'])
    add('fresh_reopened','fresh_reopened',available['fresh_reopened'])
    add('fresh_double_vs_empty_reopen','fresh_double_vs_empty_reopen',available['fresh_double_vs_empty_reopen'])
    for context in sorted(available['fresh_double_vs_empty_reopen']):
        add('format:'+context,'fresh_double_vs_empty_reopen',{context})
    for context in sorted(available['fresh']):
        add('one:'+context,'fresh',{context})
    if 'fresh' not in groups:
        raise RuntimeError('No exact prefix with both fresh behavior classes above the preregistered minimum')
    used = set(k for entry in groups.values() for k in entry['weights'])
    pack = {'sample_evidence_sha256':sha(sample_evidence),'rows':[r for r in records if r['id'] in used],
            'groups':groups,'query_scope_description':{'body':'substantive tokens up to the last closing token, excluding opening and closing markers',
            'post_thought':'tokens after last closed marker, or empty if none. Delimiters excluded.',
            'later_tags':'all opening and closing markers at positions >=2',
            'first_two':'first two generated tokens','full':'entire recorded completion under identical native prompt IDs'},
            'counts':[{'panel':b,'prefix_id':x,'with':len(pairs[b,x][True]),'without':len(pairs[b,x][False])}
                      for b in available for x in prefixes]}
    put(DEST/'query-pack.json',pack)
    return pack


if __name__=='__main__':
    import sys
    {'register': register, 'freeze': freeze}[sys.argv[1]]()
