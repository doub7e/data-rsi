"""Export actual benchmark and training evidence for the native-token LoRIF review.

Every transcript is data. This command invokes only the pinned text parser, never any action in a transcript.
"""

from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from behavior_native_parser_baseline import pinned_parser
from behavior_native_tokens import native_token_pair
from behavior_scale_format import classify_response, context_hash
from behavior_scale_rank_review import observed_feedback
from common import ROOT, get, put, run_path, sha

RUN = 'behavior-native-parser-attribution'
SAMPLE_RUN = 'behavior-native-parser-sampling'
BASE_QUERY = 'hard_rejection'
FULL_QUERY = 'full__hard_rejection__mean'
FAILURE_QUERY = 'full__hard_rejection__failure'
RECOVERY_QUERY = 'full__hard_rejection__recovery'
TOP_K = 20


def local_path(relative):
    path = (ROOT / relative).resolve(strict=True)
    path.relative_to(ROOT)
    return path


@lru_cache(maxsize=None)
def file_sha(path):
    return sha(path)


def provenance(path):
    return {'path': str(path.relative_to(ROOT)), 'sha256': file_sha(path)}


def clean_message(msg):
    out = {'role': msg['role'], 'content': msg.get('content')}
    reasoning = msg.get('reasoning') or msg.get('reasoning_content')
    if reasoning is not None:
        out['reasoning'] = reasoning
    return out


def actual_observation(path, call):
    prompt = call['request']['messages']
    message = call['response']['choices'][0]['message'].get('content')
    if not isinstance(message, str) or not message:
        return None

    siblings = sorted(path.parent.glob('call-*.json'))
    position = siblings.index(path)
    if position + 1 < len(siblings):
        later = siblings[position + 1]
        messages = get(later)['request']['messages']
        if (len(messages) == len(prompt) + 2 and messages[:-2] == prompt
                and messages[-2]['role'] == 'assistant'
                and messages[-2].get('content') == message
                and messages[-1]['role'] == 'user'):
            return {
                **provenance(later), 'role': 'user', 'content': messages[-1]['content'],
                'message_index': len(messages) - 1, 'verification': 'next_request_matching_full_prefix_and_reply',
            }

    atif = path.parent.parent / 'trajectory.json'
    if not atif.is_file():
        return None
    matches = []
    for step in get(atif)['steps']:
        if step.get('source') != 'agent' or step.get('is_copied_context'):
            continue
        if (step.get('message') or '').strip() != message.strip():
            continue
        results = (step.get('observation') or {}).get('results') or []
        output = [r['content'] for r in results if isinstance(r.get('content'), str)]
        if output:
            matches.append((step['step_id'], output))
    if len(matches) == 1:
        step_id, output = matches[0]
        return {
            **provenance(atif), 'role': 'tool', 'content': '\n\n'.join(output),
            'observations': output, 'step_id': step_id, 'verification': 'unique_trajectory_reply_match',
        }
    return None


def load_benchmark_replies(plan, token_file, frozen):
    from transformers import AutoTokenizer

    assets = get(run_path('assets') / 'result.json')
    tokenizer = AutoTokenizer.from_pretrained(ROOT / assets['model_path'], local_files_only=True)
    tokenizer_size = len(tokenizer)
    parser = pinned_parser()
    contrast = next(c for c in plan['contrasts'] if c['id'] == BASE_QUERY + '__mean')
    signed_weights = contrast['weights']
    if not signed_weights or any(w == 0 or not math.isfinite(w) for w in signed_weights.values()):
        raise ValueError('Main contrast must contain nonzero finite reply weights')
    for sign in (1, -1):
        if not math.isclose(sum(abs(w) for w in signed_weights.values() if w * sign > 0), 1, abs_tol=1e-10):
            raise ValueError('The main contrast side does not have unit mass')
    tokens = {r['id']: r for r in token_file['queries']}
    queries = sorted((q for q in plan['queries'] if q['id'] in signed_weights),
                     key=lambda q: (q['task'], q['context_id'], signed_weights[q['id']] < 0, q['id']))
    if {q['id'] for q in queries} != set(signed_weights) or len(queries) != len(signed_weights):
        raise ValueError('Frozen query coverage disagrees with the signed weights')
    contexts = {c['id']: c for c in frozen['contexts']}

    replies = []
    prompts = {}
    for q in queries:
        query_id = q['id']
        context_id = q['context_id']
        path = local_path(q['source'])
        if file_sha(path) != q['source_sha256']:
            raise ValueError('Sample changed after freezing: ' + str(path))
        sample = get(path)
        meta, msg = sample['metadata'], sample['message']
        prompt_ids, completion_ids = native_token_pair(sample.get('native'), path)
        stored = tokens[query_id]
        target_boundary = len(prompt_ids)
        if (stored['ids'] != prompt_ids + completion_ids or stored['target_start'] != target_boundary
                or stored['target_end'] != len(stored['ids'])
                or stored['scopes']['full'] != [[target_boundary, len(stored['ids'])]]):
            raise ValueError(f'Raw tokens or full supervision disagree with scored reply: {query_id}')
        if max(completion_ids) >= tokenizer_size:
            raise ValueError(f'Invalid generated token for the pinned tokenizer: {query_id}')
        raw = tokenizer.decode(completion_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        label = classify_response(parser, {'choices': [{'finish_reason': meta['finish_reason'], 'message': msg}]})
        weight = signed_weights[query_id]
        expected = 'repeated_rejection' if weight > 0 else 'recovered'
        if label['outcome'] != expected:
            raise ValueError('Archived Harbor replay disagrees with the frozen contrast: ' + query_id)
        reply = {
            'id': query_id, 'task': q['task'], 'context_id': context_id,
            'outcome': expected, 'weight': weight,
            'content': msg.get('content'), 'reasoning': msg.get('reasoning') or msg.get('reasoning_content'),
            'raw_completion': raw, 'completion_token_ids': completion_ids,
            'finish_reason': meta['finish_reason'], 'seed': meta.get('seed'),
            'parser_feedback': label, 'evaluation_kind': 'parser_replay',
            'prompt_ids_sha256': meta['prompt_ids_sha256'], 'source': provenance(path),
        }
        if context_id not in prompts:
            ctx = contexts[context_id]
            call_path = local_path(ctx['request_path'])
            if file_sha(call_path) != ctx['request_sha256'] or meta['request_path'] != ctx['request_path']:
                raise ValueError('Historical rollout source changed: ' + context_id)
            call = get(call_path)
            prompt = call['request']['messages']
            if context_hash(prompt) != ctx['messages_sha256']:
                raise ValueError('Historical request messages changed: ' + context_id)
            prompts[context_id] = (prompt_ids, meta['request_path'], meta['prompt_ids_sha256'])
            reply['prompt'] = [clean_message(m) for m in prompt]
            reply['prompt_token_ids'] = prompt_ids
            reply['original'] = {
                **provenance(call_path),
                'response': clean_message(call['response']['choices'][0]['message']),
                'following_observation': actual_observation(call_path, call),
                'recorded_outcome': ctx.get('observed_outcome'),
                'evaluation_kind': 'archived_rollout',
            }
        elif prompts[context_id] != (prompt_ids, meta['request_path'], meta['prompt_ids_sha256']):
            raise ValueError('Different token prefixes under the same context: ' + context_id)
        replies.append(reply)
    return replies


def training_records(wanted):
    import pyarrow.parquet as pq

    ledger_path = run_path('prepare') / 'turns.jsonl'
    expected = get(run_path('prepare') / 'result.json')['artifacts']['turns.jsonl']['sha256']
    if file_sha(ledger_path) != expected:
        raise ValueError('Training turn ledger no longer matches the indexed corpus')
    turns = {}
    with ledger_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            turn = row['index']
            if turn in wanted:
                turns[turn] = row
            if len(turns) == len(wanted):
                break
    if set(turns) != wanted:
        raise ValueError('Ranking contains training turns missing in the ledger')
    rows = {t['row'] for t in turns.values()}
    data = {}
    offset = 0
    for item in get(run_path('assets') / 'result.json')['dataset_files']:
        path = local_path(item['path'])
        if file_sha(path) != item['sha256']:
            raise ValueError('Training shard no longer matches the indexed corpus: ' + str(path))
        pfile = pq.ParquetFile(path)
        columns = ['conversations'] + [k for k in ('task', 'trial_name', 'episode', 'run_id')
                                      if k in pfile.schema_arrow.names]
        shard_offset = offset
        for group in range(pfile.num_row_groups):
            count = pfile.metadata.row_group(group).num_rows
            required = [row for row in rows if offset <= row < offset + count]
            if required:
                tab = pfile.read_row_group(group, columns=columns)
                for row in required:
                    original = tab.slice(row - offset, 1).to_pylist()[0]
                    src = {**provenance(path), 'row_in_shard': row - shard_offset, 'row_group': group}
                    data[row] = original, src
            offset += count
        if set(data) == rows:
            break
    if set(data) != rows:
        raise ValueError('Some retrieved training trajectory rows were not read')

    for turn, entry in turns.items():
        original, source = data[entry['row']]
        messages = original['conversations']
        idx = entry['message_index']
        if messages[idx]['role'] != 'assistant':
            raise ValueError(f'Ledger turn {turn} does not point to an assistant message')
        previous = messages[idx - 1] if idx else None
        following = messages[idx + 1] if idx + 1 < len(messages) else None
        prompt = next((m['content'] for m in messages if m['role'] == 'user'), '')
        title_lines = prompt.rsplit('Task Description:', 1)[-1].strip().splitlines()
        title = title_lines[0] if title_lines else ''
        yield turn, {
            'turn': turn, 'published_row': entry['row'], 'message_index': idx,
            'task': entry.get('task') or original.get('task'), 'task_title': title,
            'trial_name': entry.get('trial_name') or original.get('trial_name'),
            'previous': previous['content'] if previous else None,
            'target': messages[idx]['content'], 'following': following['content'] if following else None,
            'previous_status': observed_feedback(previous)[0] if previous else None,
            'following_status': observed_feedback(following)[0] if following else None,
            'conversations': [clean_message(msg) for msg in messages[:idx + 2]],
            'trajectory_message_count': len(messages), 'source': source,
            'target_sha256': hashlib.sha256(messages[idx]['content'].encode()).hexdigest(),
            'ledger_fingerprint': entry['fingerprint'],
        }


def score_views(directory):
    import numpy as np

    with np.load(directory / 'audit-scores.npz', allow_pickle=False) as archive:
        ids = archive['turn_index'].tolist()
        names = archive['query_id'].tolist()
        if len(ids) != len(set(ids)) or len(names) != len(set(names)):
            raise ValueError('Score axes contain duplicate IDs')
        forecast = {}
        for method in ('exact', 'rank128'):
            scores = archive[method].astype(np.float64)
            if scores.shape != (len(names), len(ids)) or not np.isfinite(scores).all():
                raise ValueError('Malformed score matrix for ' + method)
            full, failure, recovery = (scores[names.index(key)] for key in
                                       (FULL_QUERY, FAILURE_QUERY, RECOVERY_QUERY))
            if not np.allclose(full, failure - recovery, rtol=2e-5, atol=1e-5):
                raise ValueError('Failure minus recovery does not reconstruct query: ' + method)
            order = np.argsort(-full, kind='stable')
            ranks = np.empty(len(ids), dtype=np.int64)
            ranks[order] = np.arange(1, len(ids) + 1)
            forecast[method] = {'rank': ranks, 'score': full, 'failure': failure, 'recovery': recovery}
    return ids, forecast


def read_reply_scores(directory, replies, wanted):
    import numpy as np

    path = directory / 'audit-replies.json'
    if not path.is_file():
        return {}
    values = get(path)
    ids = values['reply_ids']
    wanted_reply = {r['id']: r for r in replies}
    if set(ids) != set(wanted_reply) or len(ids) != len(wanted_reply):
        raise ValueError('Per-reply score file does not cover the frozen query')
    candidates = values['candidate_turn_ids']
    matrix = np.asarray(values['score'], dtype=np.float64)
    if (matrix.shape != (len(ids), len(candidates)) or not np.isfinite(matrix).all()
            or len(candidates) != len(set(candidates)) or not wanted <= set(candidates)):
        raise ValueError('Per-reply score matrix does not cover the requested candidates')
    for i in ids:
        if not math.isclose(values['signed_weights'][i], wanted_reply[i]['weight'], abs_tol=1e-12):
            raise ValueError('Per-reply weights differ from frozen contrast')
    return {turn: dict(zip(ids, matrix[:, j].tolist())) for j, turn in enumerate(candidates) if turn in wanted}


def append_reply_scores(case, replies, scores):
    task_sums = defaultdict(lambda: [0.0] * 4)
    reply_scores = []
    side_sum = [0.0, 0.0]
    for r in replies:
        score = scores[r['id']]
        w = r['weight']
        side = int(w < 0)
        totals = task_sums[r['task']]
        totals[side] += abs(w) * score
        totals[2 + side] += abs(w)
        side_sum[side] += abs(w) * score
        reply_scores.append({'id': r['id'], 'score': score, 'weighted_contribution': score * w})
    for side, expected in zip(side_sum, (case['failure_score'], case['recovery_score'])):
        if not math.isclose(side, expected, abs_tol=2e-5, rel_tol=2e-5):
            raise ValueError(f'Per-reply scores do not reconstruct the exact side for turn {case["turn"]}')
    case['reply_scores'] = reply_scores
    case['task_scores'] = [
        {'task': task, 'failure_score': a / wa, 'recovery_score': b / wb,
         'score': a / wa - b / wb, 'weighted_contribution': a - b}
        for task, (a, b, wa, wb) in sorted(task_sums.items())
    ]



def write_training_viewer(directory, cases):
    keys = ('turn', 'published_row', 'message_index', 'task', 'task_title',
            'exact_rank', 'rank128_rank', 'score', 'conversations', 'source')
    with NamedTemporaryFile(dir=directory, prefix='review-training.', suffix='.partial',
                            mode='w', encoding='utf-8', delete=False) as stream:
        pending = Path(stream.name)
        for row in cases:
            stream.write(json.dumps({key: row[key] for key in keys}, ensure_ascii=False) + '\n')
    pending.replace(directory / 'review-training.jsonl')


def main():
    directory = run_path(RUN)
    plan_path = directory / 'query-plan.json'
    plan = get(plan_path)
    token_path = directory / 'query-tokens.json'
    token_file = get(token_path)
    if plan['query_token_source'] != 'vllm' or token_file['query_plan_sha256'] != file_sha(plan_path):
        raise ValueError('Can only export a native-token, frozen query run')
    frozen = get(run_path(SAMPLE_RUN) / 'frozen-contexts.json')
    ids, forecast = score_views(directory)
    if len(ids) != get(directory / 'index-snapshot.json')['examples']:
        raise ValueError('The exported rankings must score every retained training turn')
    positions = [i for i in range(len(ids)) if any(f['rank'][i] <= TOP_K for f in forecast.values())]
    wanted = {ids[i] for i in positions}
    replies = load_benchmark_replies(plan, token_file, frozen)
    per_reply = read_reply_scores(directory, replies, wanted)
    originals = dict(training_records(wanted))
    cases = []
    for i in sorted(positions, key=lambda j: forecast['exact']['rank'][j]):
        case = originals[ids[i]]
        exact, ranked = forecast['exact'], forecast['rank128']
        case.update({
            'rank': int(exact['rank'][i]), 'exact_rank': int(exact['rank'][i]), 'rank128_rank': int(ranked['rank'][i]),
            'score': float(exact['score'][i]), 'rank128_score': float(ranked['score'][i]),
            'failure_score': float(exact['failure'][i]), 'recovery_score': float(exact['recovery'][i]),
            'rank128_failure_score': float(ranked['failure'][i]), 'rank128_recovery_score': float(ranked['recovery'][i]),
            'task_scores': [], 'reply_scores': [],
        })
        if per_reply:
            append_reply_scores(case, replies, per_reply[case['turn']])
        cases.append(case)
    failure_count = sum(r['weight'] > 0 for r in replies)
    write_training_viewer(directory, cases)
    put(directory / 'audit-evidence.json', {
        'summary': {
            'query_label': '回复被拒之后，再次被拒 vs 成功恢复',
            'query_id': FULL_QUERY,
            'corpus_size': len(ids), 'top_k': TOP_K, 'viewed_training_count': len(cases),
            'failure_count': failure_count, 'recovery_count': len(replies) - failure_count,
            'context_count': len({r['context_id'] for r in replies}),
            'task_count': len({r['task'] for r in replies}),
            'conditioning': '同一索引和逐层阻尼的精确解，以及原 rank-128 近似。按原始分数在全库排序，展示各前20名。',
            'chronology': '原始轨迹提供当时的终端输入和可核实的工具反馈。新采样的回复只重放 Harbor 解析器。',
            'query_source': provenance(plan_path), 'token_source': provenance(token_path),
            'score_source': provenance(directory / 'audit-scores.npz'),
        },
        'samples': cases,
        'replies': replies,
    })
    print(f'Prepared {len(cases)} retrieved turns and {len(replies)} native-token replies', flush=True)


if __name__ == '__main__':
    main()

