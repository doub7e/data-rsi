"""Per-assistant-turn view of the published SFT data (row, assistant ordinal, message index, text, neighbours)."""
import glob, pickle, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'runs/train-text-cache/turns.pkl'

def build():
    import pyarrow.parquet as pq
    files = sorted(glob.glob(str(ROOT / 'assets/hub/datasets--open-thoughts--OpenThoughts-Agent-SFT-ColdStartForRL-10K/snapshots/*/data/*.parquet')))
    rows = []
    for f in files:
        t = pq.read_table(f, columns=['conversations', 'task', 'trial_name']).to_pylist()
        rows.extend(t)
    assert len(rows) == 9437
    turns = []
    for r, row in enumerate(rows):
        conv = row['conversations']; k = 0
        for i, m in enumerate(conv):
            if m['role'] != 'assistant':
                continue
            turns.append({'row': r, 'k': k, 'mi': i, 'n_asst': None, 'text': m['content'],
                          'prev': conv[i - 1]['content'] if i > 0 else '',
                          'next': conv[i + 1]['content'] if i + 1 < len(conv) else ''})
            k += 1
        for t in turns[-k:]:
            t['n_asst'] = k
    meta = [{'task': r['task'], 'trial': r['trial_name'], 'n_msgs': len(r['conversations'])} for r in rows]
    tmp = str(CACHE) + '.tmp'
    with open(tmp, 'wb') as fh:
        pickle.dump({'turns': turns, 'rows': meta}, fh, protocol=5)
    os.replace(tmp, CACHE)

def load():
    with open(CACHE, 'rb') as fh:
        return pickle.load(fh)

if __name__ == '__main__':
    build()
    d = load(); print(len(d['turns']), len(d['rows']))
