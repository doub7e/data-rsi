from pathlib import Path
import textwrap
file=Path(__file__).parent/'outcome_quote_fixture.py'
s=file.read_text();a=s.index("r='outcome-quote-outcome'");b=s.index('image=get(',a);k=s.index('wanted=',a)
setup="""import sys
heldout='--heldout' in sys.argv
r='outcome-quote-heldout' if heldout else 'outcome-quote-outcome'
d=run_path(r);t=run_path('tbv2-completion-rollouts')/'tasks/bash-log-processor-fix'
job='lorif-quote-heldout-1203' if heldout else 'lorif-quote-outcome-1203'
if heldout:
    cases=get(d/'model-writes.json')
    assert len(cases)==7 and all(sha(ROOT/c['source'])==c['source_sha256'] for c in cases)
else:
"""
if 'heldout=' not in s:
 value=s[:a]+setup+textwrap.indent(s[k:b],'    ')+s[b:]
 file.write_text(value.replace('len(details)==8','len(details)==2*len(cases)').replace("progress(r,8,8,","progress(r,len(details),len(details),"))
