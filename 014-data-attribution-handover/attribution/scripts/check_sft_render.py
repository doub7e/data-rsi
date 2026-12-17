"""Render the first training example of a loop-sft condition with LLaMA-Factory's qwen3_nothink template."""
import json, sys
from transformers import AutoTokenizer
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments
root = '/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit'
tok = AutoTokenizer.from_pretrained(root + '/assets/hub/models--open-thoughts--OpenThinkerAgent-8B-ColdStartSFTForRL/snapshots/5f497cf74a99f67265ef41a4a91698b3e505c660')
tpl = get_template_and_fix_tokenizer(tok, DataArguments(template='qwen3_nothink'))
ex = json.loads(open(f'{root}/runs/loop-sft/data/{sys.argv[1]}/train.jsonl').readline())
msgs = ex['conversations'][:4]
pairs = tpl.encode_multiturn(tok, msgs)
out = []
for q, a in pairs:
    out.append({'prompt_tail': tok.decode(q[-12:]), 'answer_head': tok.decode(a[:12]), 'answer_tail': tok.decode(a[-6:]),
                'answer_first_ids': a[:6]})
print(json.dumps({'template_class': type(tpl).__name__, 'pairs': out}, indent=1))
json.dump({'template_class': type(tpl).__name__, 'pairs': out}, open(f'{root}/runs/loop-sft/render-check-{sys.argv[1]}.json', 'w'), indent=1)
