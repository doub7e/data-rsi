"""Thinking/action controls generated after reading the actual top three and their preceding tool outputs."""
import json

def additional(raw,tid):
    pivot=raw.index('</think>')
    def reason(txt):return '<think>'+txt+raw[pivot:]
    if tid in (5776,1443):
        file='the other endpoint' if tid==5776 else 'the error definitions'
        obs='The last tool request was rejected.'
        cmp='The last tool request was accepted.'
        plan='To inspect '+file+', I should send the reading command in proper JSON.'
    else:
        obs='The last directory listing showed the oauthlib package.'
        cmp='The last directory listing showed the urllib3 package.'
        plan='To locate the requested client class, I should inspect that package next.'
    changed=raw
    swaps={5776:[('cat ./oauthlib/oauth1/rfc5849/endpoints/request_token.py\n','cat ./oauthlib/oauth1/rfc5849/endpoints/access_token.py\n')],
           1443:[('cat oauthlib/oauth1/rfc5849/errors.py\n','cat oauthlib/oauth1/rfc5849/endpoints/request_token.py\n')],
           1681:[('ls -la oauthlib/\n','ls -la tests/\n'),("find . -path './oauthlib/oauth2*' -name '*.py'\n","find . -path './tests/oauth2*' -name '*.py'\n")]}[tid]
    for a,b in swaps:
        a,b=json.dumps(a),json.dumps(b);assert changed.count(a)==1;changed=changed.replace(a,b,1)
    return {'reason_grounded':reason(obs+' '+plan),'reason_wrong_observation':reason(cmp+' '+plan),
            'reason_grounded_order':reason(plan+' '+obs),'command_target_switch':changed}

