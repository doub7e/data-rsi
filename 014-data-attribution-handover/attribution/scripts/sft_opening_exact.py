"""Read exact formatting counts from already stored SFT token IDs by index, without retokenizing text."""
import json
from collections import Counter
import pyarrow as pa
from transformers import AutoTokenizer
from common import ROOT,get,put,run_path
def main():
    d=run_path('sft-thought-supervision');tok=AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    table=pa.ipc.open_file(pa.memory_map(str(run_path('prepare')/'rows.arrow'),'r')).read_all()
    openid=tok.convert_tokens_to_ids('<think>')
    hist=Counter();relations=Counter();total=0;old=-1
    with (run_path('prepare')/'turns.jsonl').open() as f:
        for l in f:
            t=json.loads(l);row=t['row'];a,b=t['start'],t['end']
            if old!=row:arr=table['ids'][row].values;old=row
            x=arr.slice(a,min(9,b-a)).to_pylist();total+=1
            if x and x[0]==openid:relations['starts_with_think']+=1
            if openid not in x[:6]:continue
            i=x.index(openid)
            if i+1>=len(x):continue
            code=x[i+1];hist[code]+=1
            if code not in decode_cache:decode_cache[code]=tok.decode([code],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            text=decode_cache[code]
            for k,hit in [('has_opening_tag',True),('linefeed_after_open',text.startswith('\n')),('whitespace_after_open',text[:1].isspace()),
                          ('I_after_open',text=='I'),('exact_linefeed_token_after_open',code==198),
                          ('exact_000_first_two',x[:2]==[271,151667]),('exact_111_first_two',x[:2]==[151667,198])]:
                if hit:relations[k]+=1
    assert total==205393
    put(d/'opening-exact.json',{'training_turns':total,'counts':{k:relations[k] for k in ['starts_with_think','has_opening_tag','linefeed_after_open','whitespace_after_open','I_after_open','exact_linefeed_token_after_open','exact_000_first_two','exact_111_first_two']},
                                'full_next_token_histogram':dict(hist),'rule':'Opening tag within first six frozen supervised IDs; read literal token after it from original stored SFT rows.'})
decode_cache={}
if __name__=='__main__':main()

