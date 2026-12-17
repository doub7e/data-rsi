"""Print how LLaMA-Factory's run_sft sets the collator's pad_to_multiple_of (CPU, SFT image; V2 diagnosis of
runs/sgd-adam-step).  -> stdout only (the job log under runs/sgd-adam-step/attempts/)."""
import inspect
import re

from llamafactory.train.sft import workflow

src = inspect.getsource(workflow.run_sft)
i = src.find('optimal_padding')
print('===== run_sft (start .. collator)')
print(src[:src.find('SFTDataCollatorWith4DAttentionMask(') + 40])
names = set(re.findall(r'(\w+)\(', src[max(0, i - 2000):src.find('SFTDataCollatorWith4DAttentionMask(')]))
for n in sorted(names):
    obj = getattr(workflow, n, None)
    if obj is not None and callable(obj) and getattr(obj, '__module__', '').startswith('llamafactory'):
        try:
            print(f'===== {n} ({inspect.getsourcefile(obj)})')
            print(inspect.getsource(obj))
        except (TypeError, OSError):
            pass
