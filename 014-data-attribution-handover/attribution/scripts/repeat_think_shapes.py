"""Classify raw saved completion token IDs under unchanged benchmark prefixes."""
import collections
import json
from pathlib import Path

OPEN = 151667
CLOSE = 151668
BLANK = {198, 271}


def shape(tokens, finish):
    opens = [j for j, value in enumerate(tokens) if value == OPEN]
    closes = [j for j, value in enumerate(tokens) if value == CLOSE]
    first_close = closes[0] if closes else len(tokens)
    if len(opens) > 1:
        kind = 'repeat'
    elif (len(opens) == len(closes) == 1 and opens[0] < closes[0]
          and not all(t in BLANK for t in tokens[opens[0] + 1:closes[0]])):
        kind = 'single_nonempty'
    else:
        kind = 'other'
    return {
        'kind': kind, 'opening_positions': opens, 'closing_positions': closes, 'finish': finish,
        'prior_to_first_close': sum(j < first_close for j in opens),
        'opens_after_close': sum(j > first_close for j in opens),
        'first_block_empty': bool(opens and closes and opens[0] < first_close
                                  and all(t in BLANK for t in tokens[opens[0] + 1:first_close])),
    }


def inventory():
    buckets = collections.defaultdict(collections.Counter)
    for path in Path('runs/behavior-native-parser-sampling/samples').glob('*/*.json'):
        row = json.loads(path.read_text())
        result = shape(row['native']['completion_token_ids'], row['metadata']['finish_reason'])
        buckets[path.parent.name][result['kind'], result['finish']] += 1
    for context, counts in sorted(buckets.items()):
        print(context, ', '.join(f'{kind}/{finish}={n}' for (kind, finish), n in sorted(counts.items())))


if __name__ == '__main__':
    inventory()
