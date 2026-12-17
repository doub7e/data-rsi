"""Exact byte locations from the pinned ByteLevel vocabulary."""
from bisect import bisect_left, bisect_right
import json
import re

from common import ROOT, get, run_path, sha

JSON_ACTION = re.compile(rb'"keystrokes"\s*:\s*("(?:[^"\\]|\\.)*")')


def tokenizer_bytes():
    model = ROOT / get(run_path('assets')/'result.json')['model_path']
    path = model/'tokenizer.json'
    cfg = get(path)
    assert cfg['decoder']['type']=='ByteLevel', cfg['decoder']
    by_byte = list(range(33,127))+list(range(161,173))+list(range(174,256))
    by_char = by_byte[:]
    for byte in range(256):
        if byte not in by_byte:
            by_byte.append(byte)
            by_char.append(256+len(by_char)-len(range(33,127))-len(range(161,173))-len(range(174,256)))
    mapping = {chr(c):b for b,c in zip(by_byte,by_char)}
    if len(mapping)!=256:
        raise ValueError('Invalid ByteLevel inverse map')
    pieces = {i:bytes(mapping[ch] for ch in token) for token,i in cfg['model']['vocab'].items()}
    for added in cfg['added_tokens']:
        pieces[added['id']] = added['content'].encode('utf-8')
    return pieces,sha(path)

def span(sample, raw, command, pieces):
    content = raw['message'].get('content')
    if not isinstance(content,str) or not command:
        return None, 'missing_action_content'
    visible = content.encode('utf-8')
    ids = sample['completion_token_ids']
    assert ids == raw['native']['completion_token_ids']
    fragments = [pieces[i] for i in ids]
    byte_array = b''.join(fragments)
    if byte_array.count(visible)!=1:
        return None,'visible_content_not_unique_in_raw_tokens'
    offset = byte_array.index(visible)
    matches = []
    for hit in JSON_ACTION.finditer(visible):
        try:
            literal = json.loads(hit[1])
        except (ValueError, UnicodeDecodeError):
            continue
        if literal == command:
            matches.append((offset+hit.start(1)+1,offset+hit.end(1)-1))
    if len(matches)!=1:
        return None,'parsed_command_not_unique_in_visible_json'
    start,end = matches[0]
    starts = []
    ends = []
    cursor=0
    for token in fragments:
        starts.append(cursor)
        cursor += len(token)
        ends.append(cursor)
    lo,hi = bisect_right(ends,start),bisect_left(starts,end)
    assert lo < hi and starts[lo] <= start and ends[hi-1] >= end
    literal = byte_array[start:end]
    check = b'"'+literal+b'"'
    assert json.loads(check) == command
    return {'local_spans':[[lo,hi]],'byte_interval':[start,end],
            'original_json_literal':literal.decode('utf-8'),
            'keystrokes':command,
            'native_token_ids':ids[lo:hi]},None
