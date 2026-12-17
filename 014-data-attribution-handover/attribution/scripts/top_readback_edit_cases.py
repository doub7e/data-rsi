"""Freeze single-field counterfactuals, starting from the raw unconstrained top three."""
import difflib
import hashlib
import json
import re
from common import ROOT,get,put,run_path,sha,now
from behavior_scale_format import load_parser

RUN='top-readback-edits'
D=run_path(RUN)
SOURCE=run_path('behavior-scale-all-draws-attribution')
IDS=[5776,1443,1681]
EDITS={
    5776:{
        'think_rephrase':'I should send well-formed JSON, with nothing outside the object this time.',
        'think_alternative':'I should compare the request-token code to see how the credentials reach the token dictionary.',
        'analysis_rephrase':'The valid response uses create_access_token(request, credentials or {}) and URL-encodes the resulting token dictionary. I can see the AccessTokenEndpoint now. The extra credentials may not be included correctly. I should compare this method with the request-token endpoint.',
        'analysis_generic':'The code I have just read constructs an object and returns an encoded result. An optional input is supplied to the helper during the successful path. I need to check whether its additional values really reach the final result. Looking at the neighboring implementation should clarify how that input is handled.',
        'plan_rephrase':'Read request_token.py to compare credential handling, build a small reproduction, then locate the bug.',
        'marker':"{'oauth_token': value}",
    },
    1443:{
        'think_rephrase':'This time the response should contain valid JSON alone. I will correct it.',
        'think_alternative':'Next I should inspect the exception classes to see how each error maps to a response code.',
        'analysis_rephrase':'The OAuth1Error handler in create_request_token_response currently returns 403. The requested codes differ: 400 for an invalid client key or realm, and 401 for an invalid redirect URI. Reading the error definitions should clarify which cases need distinct mappings.',
        'analysis_generic':'The implementation maps each error it catches to the same output value. The reported behavior requires different values for two sets of invalid inputs. I should examine the error definitions and distinguish these cases before changing that mapping.',
        'plan_rephrase':'Inspect the errors module, write a small reproduction for the incorrect HTTP codes, then correct the mapping.',
        'marker':"{'Content-Type': 'application/x-www-form-urlencoded'}",
    },
    1681:{
        'think_rephrase':'The directory listing shows the oauthlib tree. I should inspect its OAuth2 subdirectories and find the WebApplicationClient implementation.',
        'think_alternative':'I should provide a proper JSON response, with no extra prose before or after the action.',
        'analysis_rephrase':'The source sits in oauthlib. I can use the listing to locate the OAuth2 module and then inspect WebApplicationClient.parse_request_uri_response.',
        'analysis_generic':'The previous directory listing identifies where the source is kept. The next step is to look inside the appropriate package and locate the implementation of the class and its method.',
        'plan_rephrase':'Inspect the oauthlib directory, identify the OAuth2 module, then find WebApplicationClient.',
        'marker':"{'folder': 'oauthlib'}",
    }
}


def change_field(raw,key,value):
    pattern=r'("'+key+r'"\s*:\s*)("(?:\\.|[^"\\])*")'
    hit=re.search(pattern,raw)
    assert hit
    return raw[:hit.start(2)]+json.dumps(value,ensure_ascii=False)+raw[hit.end(2):]

def variants(raw,tid):
    d=EDITS[tid];m=re.match(r'<think>(.*?)</think>',raw,re.S);assert m
    visible=raw[m.end():];obj=json.loads(visible)
    def think(value):return raw[:m.start(1)]+value+raw[m.end(1):]
    cmds=[c['keystrokes'] for c in obj['commands']]
    equivalent=raw
    for c in cmds:
        assert re.match(r'^(cat|ls|find) ',c)
        a=json.dumps(c,ensure_ascii=False)
        assert equivalent.count(a)==1
        equivalent=equivalent.replace(a,json.dumps('command '+c,ensure_ascii=False),1)
    clean_think=m.group(1)
    mark=d['marker']
    matched={}
    if tid in (5776,1443):
        assert 'without any extra text' in clean_think and 'I need to provide' in clean_think
        matched['phrase_rephrase']=think(clean_think.replace('without any extra text','with nothing else included'))
        matched['phrase_control']=think(clean_think.replace('I need to provide','I ought to supply'))
    else:
        matched['phrase_added']=think('I should provide a proper JSON response without any extra text.')
        matched['phrase_rephrase']=think('I should provide a proper JSON response with nothing else included.')
    return {**matched,
       'original':raw,'original_repeat':raw,
       'think_rephrase':think(d['think_rephrase']),
       'think_alternative':think(d['think_alternative']),
       'think_removed':think(''),
       'analysis_rephrase':change_field(raw,'analysis',d['analysis_rephrase']),
       'analysis_generic':change_field(raw,'analysis',d['analysis_generic']),
       'plan_rephrase':change_field(raw,'plan',d['plan_rephrase']),
       'commands_equivalent':equivalent,
       'same_words_format':raw[:m.end()]+json.dumps(obj,ensure_ascii=False,separators=(',',':')),
       'explanation_braces':think(clean_think+' The fragment is '+mark+'.'),
       'explanation_parentheses':think(clean_think+' The fragment is '+mark.replace('{','(').replace('}',')')+'.')}


def main():
    parser=load_parser()
    rawrows=get(run_path('behavior-scale-rank17-audit')/'evidence.json')[:3];assert [x['turn'] for x in rawrows]==IDS
    records=[];export=[]
    for row in rawrows:
        raw=row['target'];tid=row['turn'];assert hashlib.sha256(raw.encode()).hexdigest()==row['target_sha256']
        from top_readback_logic import additional
        mod={**variants(raw,tid),**additional(raw,tid)};original=json.loads(raw.split('</think>',1)[1])
        for mode,text in mod.items():
            is_plain=mode=='same_words_format'
            visible=text.split('</think>',1)[1]
            obj=json.loads(visible)
            if mode.startswith('think_') or mode.startswith('explanation_') or is_plain:assert original==obj
            if mode.startswith(('analysis_','plan_')):assert obj['commands']==original['commands']
            result=parser.parse_response(text)
            records.append({'turn':tid,'rank':row['rank'],'row':row['published_row'],'message_index':row['message_index'],
                'mode':mode,'target':text,'target_sha256':hashlib.sha256(text.encode()).hexdigest(),
                'parser_error':result.error,'commands_parsed':len(result.commands or []),
                'changed_spans':[(tag,a,b,c,d) for tag,a,b,c,d in difflib.SequenceMatcher(None,raw,text,autojunk=False).get_opcodes() if tag!='equal']})
        export.append({'turn':tid,'rank':row['rank'],'training_target':raw,'previous_feedback':row['previous'],'next_feedback':row['following']})
    put(D/'cases.json',{'frozen_before_scores':True,'at':now(),'selection':'First three in original H200 full-pool positive order; fixed identical history; all variants retained',
         'source_query_plan_sha256':sha(SOURCE/'query-plan.json'),'candidates':records,'original_evidence':export})
if __name__=='__main__':main()

