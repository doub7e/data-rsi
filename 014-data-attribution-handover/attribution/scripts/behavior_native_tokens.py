"""Read the exact vLLM prompt and completion, before reasoning extraction."""

import hashlib
import json

from common import ROOT, get, sha


def native_token_pair(record, source):
    values = []
    for field in ('prompt_token_ids', 'completion_token_ids'):
        ids = record.get(field) if isinstance(record, dict) else None
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(f'{source}: missing or invalid original {field}. Replay to a new sampling directory.')
        values.append(ids)
    return tuple(values)


def native_query_rows(plan, sequence_limit):
    rows = []
    prompts = {}
    for query in plan['queries']:
        path = ROOT / query['source']
        if sha(path) != query['source_sha256']:
            raise ValueError(f'Original sample changed: {path}')
        sample = get(path)
        prompt, completion = native_token_pair(sample.get('native'), path)
        prompt_hash = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
        meta = sample['metadata']
        if (meta['prompt_ids_sha256'] != prompt_hash
                or meta['context'] != query['context_id']
                or prompts.setdefault(query['context_id'], prompt_hash) != prompt_hash):
            raise ValueError(f'Frozen prompt differs across replies: {path}')
        start, end = len(prompt), len(prompt) + len(completion)
        if end > sequence_limit:
            raise ValueError(f'Exact native replay exceeds the model window: {path}')
        rows.append({'id': query['id'], 'ids': prompt + completion,
                     'target_start': start, 'target_end': end, 'prefix_tokens_removed': 0,
                     'scopes': {'full': [[start, end]]}})
    return rows
