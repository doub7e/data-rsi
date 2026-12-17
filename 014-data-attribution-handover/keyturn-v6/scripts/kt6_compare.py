"""Compare a localization run with a reference run on the same failed episodes (013 v6 against v5). Read-only on both.

    kt6_compare.py <rid> <ref rid>    -> runs/<rid>/result.json, runs/<rid>/result.txt

Per episode: failure kind, key turn K and the train rule (kt5.train_rule) of both runs (pass 0 of each).
`k_effect` of the new run: the effects of its faults at turn K that have blocks yes or probably (`budget`,
`requirement`, `both`; `none` if no such fault is listed at K).
Change classes of K: same, moved (both give a K, different turns), gained (only the new run gives a K), lost.
Reference noise: the same classes between pass 0 and pass 1 of the reference run, on its repeated episodes.
Audit (after the fact only, never an input of the calls): runs/diag-1/audit/audit.json `cause_turn`; K is `at`,
`before` or `after` it, or there is `no_key_turn`; over the episodes with an audited cause turn.

Loop turn: used only here, to read the result; it is not part of the method. A logged turn whose reply was cut off
(finish_reason length) and whose text repeats itself: at least 0.3 of its sentences or lines longer than 30
characters repeat an earlier one.
Limit turn: also only for reading the result. A logged turn whose reply reached the 16,384-token limit of one reply,
whatever finish_reason the server reported (a reply cut off inside its tool call is reported as tool_calls and the
harness runs an empty command). `marked` episodes have a loop turn or a limit turn; `other` episodes have neither.
How an episode ended: submit, turns (64-turn limit), time (AgentTimeoutError) or context (no submit, fewer than 64
turns), from keyturn.end_reason.
Repeat of the new run: pass 0 against pass 1 on its parameters.localize_repeat.
`checks`: the expectations written into runs/<rid>/run.json before the calls were made (parameters.expectations),
evaluated here; `not_train_why` names the conditions of the train rule an episode fails.
"""
import collections
import re
import sys

import keyturn as kt
import kt5
from common import get, now, put, run_path


def dup(text):
    segs = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', text) if len(s.strip()) > 30]
    seen, rep = set(), 0
    for s in segs:
        rep += s in seen
        seen.add(s)
    return rep / len(segs) if segs else 0.0


def ended(e, turns):
    r = kt.end_reason(e, turns)
    return 'time' if 'AgentTimeout' in r else 'submit' if 'submitted' in r else 'turns' if 'turn budget' in r else 'context'


def change(a, b):
    return 'same' if a == b else 'gained' if a is None else 'lost' if b is None else 'moved'


def k_effect(o):
    k = o['key_turn']
    if k is None:
        return None
    eff = {f['effect'] for f in o['faults'] if f['turn'] == k and f['blocks'] in ('yes', 'probably')}
    return 'both' if len(eff) == 2 else eff.pop() if eff else 'none'


def rel(k, c):
    return 'no_key_turn' if k is None else 'at' if k == c else 'before' if k < c else 'after'


def not_train_why(o):
    return [name for name, bad in (('no_key_turn', o['key_turn'] is None), ('prefix_blockers', bool(o['prefix_blockers'])),
                                   ('alternative', o['alternative'] == 'unlikely'), ('persistence', o['persistence'] == 'unlikely'),
                                   ('rest', o['rest'] == 'low')) if bad]


def cnt(xs):
    return dict(sorted(collections.Counter(xs).items(), key=lambda x: str(x[0])))


def main(rid, ref):
    P, R = kt.KT / rid / 'localize', kt.KT / ref / 'localize'
    eps = {e['ep']: e for e in get(kt.KT / 'episodes.json')['episodes']}
    aud = {x['ep']: x for x in get(run_path('diag-1') / 'audit' / 'audit.json')['episodes']}
    rows, calls = [], []
    for ep, e in sorted(eps.items()):
        fn, fr = P / 'p0' / f'{ep}.json', R / 'p0' / f'{ep}.json'
        if not (fn.exists() and fr.exists()):
            continue
        rec = get(fn)
        n, r = rec['output'], get(fr)['output']
        calls.append((rec['tokens'], rec['wall_s']))
        _, turns = kt.turns_of(e)
        loops = [t['turn'] for t in turns if t['finish'] == 'length' and dup(t['content']) >= 0.3]
        caps = [t['turn'] for t in turns if (t['n_completion'] or 0) >= kt.RESAMPLE['max_tokens']]
        bud = [f for f in n['faults'] if f['effect'] == 'budget']
        tk = turns[n['key_turn'] - 1] if n['key_turn'] else None
        rows.append({
            'ep': ep, 'turns': len(turns), 'ended': ended(e, turns), 'loop_turns': loops, 'limit_turns': caps,
            'k_is_limit_turn': n['key_turn'] in caps,
            'ref_kind': r['failure_kind'], 'ref_k': r['key_turn'], 'ref_train': kt5.train_rule(r),
            'kind': n['failure_kind'], 'k': n['key_turn'], 'train': kt5.train_rule(n), 'k_effect': k_effect(n),
            'k_change': change(r['key_turn'], n['key_turn']), 'k_is_loop_turn': n['key_turn'] in loops,
            'alternative': n['alternative'], 'persistence': n['persistence'], 'rest': n['rest'],
            'prefix_blockers': n['prefix_blockers'], 'not_train_why': not_train_why(n), 'ref_not_train_why': not_train_why(r),
            'k_left_before': kt.budget_left(turns, tk) if tk else None, 'k_is_last_turn': bool(tk) and tk is turns[-1],
            'k_reply': [tk['n_completion'], round(tk['seconds'])] if tk and tk['seconds'] is not None else None,
            'budget_faults': [{'turn': f['turn'], 'blocks': f['blocks'], 'cost': f['cost'], 'is_loop_turn': f['turn'] in loops,
                               'is_limit_turn': f['turn'] in caps,
                               'decision': f['decision']} for f in bud],
            'audit_cause_turn': aud[ep]['cause_turn'], 'audit_class': aud[ep]['cause_class'],
            'ref_vs_cause': None if aud[ep]['cause_turn'] is None else rel(r['key_turn'], aud[ep]['cause_turn']),
            'vs_cause': None if aud[ep]['cause_turn'] is None else rel(n['key_turn'], aud[ep]['cause_turn']),
            'main_cause': n['main_cause']})
    rep = [(get(R / 'p0' / f.name)['output'], get(f)['output']) for f in sorted((R / 'p1').glob('*.json'))]
    own = [(f.stem, get(P / 'p0' / f.name)['output'], get(f)['output']) for f in sorted((P / 'p1').glob('*.json'))
           if (P / 'p0' / f.name).exists()]
    by = {x['ep']: x for x in rows}
    is_bud = lambda x: x['k_effect'] in ('budget', 'both')
    loop = [x for x in rows if x['loop_turns']]
    marked = [x for x in rows if x['loop_turns'] or x['limit_turns']]
    rest = [x for x in rows if not (x['loop_turns'] or x['limit_turns'])]
    cause = [x for x in rows if x['audit_cause_turn'] is not None]
    blocking = lambda x: [f for f in x['budget_faults'] if f['blocks'] in ('yes', 'probably')]
    m = {
        'episodes': len(rows), 'episodes_planned': len(eps),
        'key_turn_given': sum(x['k'] is not None for x in rows), 'ref_key_turn_given': sum(x['ref_k'] is not None for x in rows),
        'train': sum(x['train'] for x in rows), 'ref_train': sum(x['ref_train'] for x in rows),
        'k_same': sum(x['k_change'] == 'same' for x in rows), 'k_moved': sum(x['k_change'] == 'moved' for x in rows),
        'k_gained': sum(x['k_change'] == 'gained' for x in rows), 'k_lost': sum(x['k_change'] == 'lost' for x in rows),
        'k_budget': sum(x['k_effect'] in ('budget', 'both') for x in rows),
        'k_budget_train': sum(x['k_effect'] in ('budget', 'both') and x['train'] for x in rows),
        'episodes_with_blocking_budget_fault': sum(bool(blocking(x)) for x in rows),
        'loop_episodes': len(loop), 'loop_episodes_k_is_loop_turn': sum(x['k_is_loop_turn'] for x in loop),
        'loop_episodes_loop_fault_blocking': sum(any(f['is_loop_turn'] for f in blocking(x)) for x in loop),
        'loop_episodes_k_is_loop_turn_train': sum(x['k_is_loop_turn'] and x['train'] for x in loop),
        'limit_episodes': sum(bool(x['limit_turns']) for x in rows),
        'limit_episodes_k_is_limit_turn': sum(x['k_is_limit_turn'] for x in rows),
        'limit_episodes_limit_fault_blocking': sum(any(f['is_limit_turn'] for f in blocking(x)) for x in rows),
        'marked_episodes': len(marked), 'marked_episodes_k_budget': sum(x['k_effect'] in ('budget', 'both') for x in marked),
        'other_episodes_k_same': sum(x['k_change'] == 'same' for x in rest), 'other_episodes': len(rest),
        'cause_turn_episodes': len(cause), 'k_at_cause': sum(x['vs_cause'] == 'at' for x in cause),
        'ref_k_at_cause': sum(x['ref_vs_cause'] == 'at' for x in cause),
        'ref_repeat_episodes': len(rep), 'ref_repeat_k_same': sum(a['key_turn'] == b['key_turn'] for a, b in rep),
        'ref_repeat_train_same': sum(kt5.train_rule(a) == kt5.train_rule(b) for a, b in rep),
        'repeat_episodes': len(own), 'repeat_k_same': sum(a['key_turn'] == b['key_turn'] for _, a, b in own),
        'repeat_kind_same': sum(a['failure_kind'] == b['failure_kind'] for _, a, b in own),
        'repeat_train_same': sum(kt5.train_rule(a) == kt5.train_rule(b) for _, a, b in own),
        'repeat_k_effect_same': sum(k_effect(a) == k_effect(b) for _, a, b in own),
        'agent_fault_cause_turn_episodes': sum(x['audit_class'].startswith('agent_fault') for x in cause),
        'agent_fault_k_at_cause': sum(x['vs_cause'] == 'at' for x in cause if x['audit_class'].startswith('agent_fault')),
        'agent_fault_ref_k_at_cause': sum(x['ref_vs_cause'] == 'at' for x in cause if x['audit_class'].startswith('agent_fault')),
        'train_added': sum(x['train'] and not x['ref_train'] for x in rows),
        'train_removed': sum(x['ref_train'] and not x['train'] for x in rows),
        'k_changed_not_budget_other_episodes': sum(x['k_change'] != 'same' and not is_bud(x) for x in rest),
        'tokens_mean': round(sum(c[0] for c in calls) / len(calls)) if calls else None,
        'tokens_total': sum(c[0] for c in calls), 'wall_s_median': sorted(c[1] for c in calls)[len(calls) // 2] if calls else None,
    }
    k_of = lambda ep: by[ep]['k'] if ep in by else 'missing'
    checks = {
        'C1_budget_k_in_submit_ended_episodes': [x['ep'] for x in rows if is_bud(x) and x['ended'] == 'submit'],
        'C2_ep074_k_is_turn_59': k_of('ep074') == 59,
        'C3_ep011_k': [by['ep011']['ref_k'], k_of('ep011'), by['ep011']['k_effect']] if 'ep011' in by else None,
        'C3_ep062_k': [by['ep062']['ref_k'], k_of('ep062'), by['ep062']['k_effect']] if 'ep062' in by else None,
        'C4_ep035_k_is_turn_3': k_of('ep035') == 3,
        'C5_loop_episodes_with_budget_k': [x['ep'] for x in loop if is_bud(x)],
        'C5_marked_episodes_with_budget_k': [x['ep'] for x in marked if is_bud(x)],
        'C6_at_cause': [m['ref_k_at_cause'], m['k_at_cause']],
        'C6_lost_at_cause_without_budget_k': [x['ep'] for x in cause if x['ref_vs_cause'] == 'at' and x['vs_cause'] != 'at' and not is_bud(x)],
        'C6_before_cause': [sum(x['ref_vs_cause'] == 'before' for x in cause), sum(x['vs_cause'] == 'before' for x in cause)],
        'C7_k_changed_not_budget_other_episodes': [x['ep'] for x in rest if x['k_change'] != 'same' and not is_bud(x)],
        'C8_train_added': {x['ep']: {'k': x['k'], 'k_effect': x['k_effect'], 'ref_not_train_why': x['ref_not_train_why']}
                           for x in rows if x['train'] and not x['ref_train']},
        'C8_train_removed': {x['ep']: {'k': x['k'], 'ref_k': x['ref_k'], 'not_train_why': x['not_train_why']}
                             for x in rows if x['ref_train'] and not x['train']},
        'C9_repeat': {ep: {'k': [a['key_turn'], b['key_turn']], 'kind': [a['failure_kind'], b['failure_kind']],
                           'k_effect': [k_effect(a), k_effect(b)], 'train': [kt5.train_rule(a), kt5.train_rule(b)]}
                      for ep, a, b in own},
        'budget_k_in_other_exhausted_episodes': [x['ep'] for x in rest if is_bud(x) and x['ended'] != 'submit'],
    }
    out = {'at': now(), 'rule': __doc__.split('\n\n', 2)[2].strip(), 'run': rid, 'reference': ref, 'metrics': m, 'checks': checks,
           'kinds': {'ref': cnt(x['ref_kind'] for x in rows), 'new': cnt(x['kind'] for x in rows)},
           'kind_transitions': cnt(f"{x['ref_kind']} -> {x['kind']}" for x in rows if x['ref_kind'] != x['kind']),
           'k_change_by_ended': {k: cnt(x['k_change'] for x in rows if x['ended'] == k) for k in ('submit', 'turns', 'context', 'time')},
           'k_effect_by_ended': {k: cnt(str(x['k_effect']) for x in rows if x['ended'] == k) for k in ('submit', 'turns', 'context', 'time')},
           'vs_audited_cause_turn': {'ref': cnt(x['ref_vs_cause'] for x in cause), 'new': cnt(x['vs_cause'] for x in cause),
                                     'new_k_budget': cnt(x['vs_cause'] for x in cause if x['k_effect'] in ('budget', 'both'))},
           'train_by_audit_class': {c: {'episodes': sum(x['audit_class'] == c for x in rows),
                                        'ref_train': sum(x['ref_train'] for x in rows if x['audit_class'] == c),
                                        'train': sum(x['train'] for x in rows if x['audit_class'] == c)}
                                    for c in sorted({x['audit_class'] for x in rows})},
           'episodes': rows}
    put(run_path(rid) / 'result.json', out)
    L = [f'{rid} against {ref}: {len(rows)} of {len(eps)} episodes', '']
    L += [f'{k}: {v}' for k, v in m.items()] + ['', f"kinds {out['kinds']}", f"kind transitions {out['kind_transitions']}",
          f"K change by how the episode ended {out['k_change_by_ended']}", f"K effect by how the episode ended {out['k_effect_by_ended']}",
          f"K against the audited cause turn {out['vs_audited_cause_turn']}", f"train by audit class {out['train_by_audit_class']}", '',
          'checks:'] + [f'  {k}: {v}' for k, v in checks.items()] + ['', 'marked episodes (a loop turn or a limit turn):']
    for x in marked:
        L.append(f"  {x['ep']} ({x['turns']} turns, ended: {x['ended']}) loop turns {x['loop_turns']} limit turns {x['limit_turns']} | ref {x['ref_kind']} K {x['ref_k']} "
                 f"train {x['ref_train']} | new {x['kind']} K {x['k']} ({x['k_effect']}) train {x['train']} | alt {x['alternative']} "
                 f"pers {x['persistence']} rest {x['rest']} blockers {x['prefix_blockers']} | before K {x['k_left_before']} reply "
                 f"{x['k_reply']} | audit {x['audit_cause_turn']} {x['audit_class']}")
        for f in x['budget_faults']:
            L.append(f"      budget fault t{f['turn']} blocks {f['blocks']}{' LOOP' if f['is_loop_turn'] else ''}"
                     f"{' LIMIT' if f['is_limit_turn'] else ''} | {f['cost']} | {f['decision'][:150]}")
    L += ['', 'other episodes whose K is a budget fault or whose K changed:']
    for x in rest:
        if x['k_effect'] in ('budget', 'both') or x['k_change'] != 'same':
            L.append(f"  {x['ep']} ({x['turns']} turns, ended: {x['ended']}) ref {x['ref_kind']} K {x['ref_k']} train {x['ref_train']} | new "
                     f"{x['kind']} K {x['k']} ({x['k_effect']}) train {x['train']} | before K {x['k_left_before']} reply "
                     f"{x['k_reply']}{' LAST' if x['k_is_last_turn'] else ''} | audit cause turn {x['audit_cause_turn']} "
                     f"{x['audit_class']} | {x['main_cause'][:170]}")
            for f in x['budget_faults']:
                if f['blocks'] != 'no':
                    L.append(f"      budget fault t{f['turn']} blocks {f['blocks']} | {f['cost']} | {f['decision'][:150]}")
    (run_path(rid) / 'result.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
