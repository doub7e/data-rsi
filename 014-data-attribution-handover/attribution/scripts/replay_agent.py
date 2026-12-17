"""Terminus-2 that replays recorded model responses for its first calls, then hands over to the served policy.

Used by scripts/keyturn_bon.py (runs/keyturn-bon*).  The replay spec (JSON, path relative to the experiment root)
lists canned responses in call order, each {'source', 'content', 'finish', 'recorded_prompt'}:
  * Harbor's i-th model call returns canned response i, so its commands run again in the fresh sandbox;
  * a canned response with finish 'length' is raised as OutputLengthExceededError carrying the truncated text, the
    way Harbor's LiteLLM wrapper reports a length-capped completion, so Harbor builds the same error turn;
  * calls past the end of the list go to the served policy through ProbeTerminus2 (seed = probe_seed + n for its
    n-th real call, request/response logged under probe-calls/).
Every replayed call writes the prompt Harbor built from the live sandbox next to the prompt recorded in the original
trajectory (replay-calls/), so the analysis can check that the replay reproduced the recorded observations.
"""
import json
from pathlib import Path

from harbor.llms.base import LLMResponse, OutputLengthExceededError
from probe_agent_rec import ProbeTerminus2

ROOT = Path(__file__).resolve().parents[1]


class ReplayTerminus2(ProbeTerminus2):
    def __init__(self, *args, replay_spec: str, **kwargs):
        logs = Path(kwargs.get('logs_dir', args[0] if args else '.'))
        super().__init__(*args, **kwargs)
        canned = json.loads((ROOT / replay_spec).read_text())['responses']
        out = logs / 'replay-calls'
        out.mkdir(parents=True, exist_ok=True)
        policy_call = self._llm.call
        index = [0]

        async def call(*a, **kw):
            i = index[0]
            index[0] += 1
            if i >= len(canned):
                return await policy_call(*a, **kw)
            r = canned[i]
            prompt = kw['prompt'] if 'prompt' in kw else (a[0] if a else None)
            row = {'call_index': i, 'source': r['source'], 'finish': r['finish'],
                   'prompt_matches_recorded': prompt == r['recorded_prompt']}
            (out / f'call-{i:05d}.json').write_text(json.dumps({**row, 'prompt': prompt,
                                                                 'recorded_prompt': r['recorded_prompt']}))
            with (out / 'index.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            if r['finish'] == 'length':
                raise OutputLengthExceededError('replayed length-capped response', truncated_response=r['content'])
            return LLMResponse(content=r['content'], model_name='replay')

        self._llm.call = call
