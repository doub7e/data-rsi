"""Report of a kt5 run against the continuations that exist (oracle-1, oracle-2) and the audit of diag-1.

Scores. A reply's score is its reward under one scorer: v1 (first version, at the first-version key turn), v4
(keyturn-3, mean of two orders), v4o0 (keyturn-3, order 0 only), v5 (this run, order 0) or v5ref (order 0 of the run
named by parameters.compare_run: the same prompt and replies under another model). Outcomes are the
continuations of that reply (reward 1.0 = pass; a trial without a reward counts as a failure).
- Per trial: Brier = mean (score - passed)^2; AUC of the score for "this continuation passed" (the definitions behind
  the calib_* numbers of keyturn-3).
- Per pair (the two replies one oracle run continued in a group; d = score difference, y = pass-rate difference over
  that run's own trials, both as top minus bottom of the scorer that chose the pair):
  pair_gain = mean(2*d*y - d^2), the improvement in squared error over predicting no difference anywhere (above 0:
  the predicted differences carry information; it punishes exaggerated differences and rewards right ones);
  slope = sum(d*y)/sum(d^2) (1 = the differences are calibrated); cosine = sum(d*y)/sqrt(sum(d^2)*sum(y^2));
  direction: among the pairs with y != 0, how many have d of the same sign, of the other sign, or d = 0.
- Squared advantage of a group = sum over its 8 replies of (score - group mean)^2; total, and shares by kind of group.
Intervals: 95% bootstrap over pairs, one pair per episode within an oracle run (seed 13, 2,000 draws).

Localization. K against the audited cause turn as integers (at / before / after; no_key_turn when v5 gives none), over
the episodes that have an audited cause turn; the train rule (kt5.train_rule) against the audited cause class; and the
realized difference of the pairs already continued, split by the train rule: at the old runs' own key turns (does the
rule screen episodes?) and, separately, only where the v5 key turn is the continued turn.
"""
import collections
import json
import math
import random
import statistics as st

import keyturn as kt
import kt5
from common import get, now, put, run_path

AGENT = ('agent_fault_visible', 'agent_fault_silent')
FIXED = ('unfinished', 'hidden_requirement', 'verifier_or_env')
REPS = 2000


def auc(s, y):
    """probability that a passed trial has the higher score (ties one half), by ranks"""
    n1 = sum(1 for b in y if b)
    n0 = len(y) - n1
    if not n1 or not n0:
        return None
    order = sorted(range(len(s)), key=lambda i: s[i])
    rank, i = [0.0] * len(s), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and s[order[j + 1]] == s[order[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return (sum(r for r, b in zip(rank, y) if b) - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot(items, stat):
    rng = random.Random(13)
    n = len(items)
    b = sorted(x for x in (stat([items[rng.randrange(n)] for _ in range(n)]) for _ in range(REPS)) if x is not None)
    return [round(b[int(0.025 * len(b))], 4), round(b[int(0.975 * len(b)) - 1], 4)] if len(b) > 100 else None


def rnd(x, n=4):
    return None if x is None else round(x, n)


def mean(v):
    v = list(v)
    return rnd(st.mean(v)) if v else None


def rel(k, c):
    return 'no_cause_turn' if c is None else 'no_key_turn' if k is None else 'at' if k == c else 'before' if k < c else 'after'


def v4_rewards(g, orders=(0, 1)):
    fs = [kt.KT / 'keyturn-3' / 'score' / g['ep'] / f't{g["turn"]}' / f'o{o}.json' for o in orders]
    if not all(f.exists() for f in fs):
        return None
    p = []
    for f in fs:
        r = get(f)
        if r['completions_sha1'] != g['completions_sha1']:
            return None
        by = {r['labels'][x['id']]: x['p_pass'] for x in r['output']['replies']}
        p.append([by[j] for j in range(kt.N_SAMPLES)])
    return [sum(x) / (100 * len(p)) for x in zip(*p)]


def load(rid):
    v1 = {e['ep']: e for e in get(kt.KT / 'rewards-resample-1.json')['episodes']}
    aud = {x['ep']: x for x in get(run_path('diag-1') / 'audit' / 'audit.json')['episodes']}
    gs = kt5.groups_of(rid)
    ref = kt5.params(rid).get('compare_run')
    for g in gs:
        g['score'] = {'v5ref': kt5.rewards_of(ref, g, 0) if ref else None, 'v5': kt5.rewards_of(rid, g, 0), 'v5b': kt5.rewards_of(rid, g, 1), 'v4': v4_rewards(g), 'v4o0': v4_rewards(g, (0,)),
                      'v1': v1[g['ep']]['reward'] if g['samples_from'] == 'resample-1' and v1[g['ep']]['key_turn'] == g['turn'] else None}
        g['aud'] = aud[g['ep']]
        g['rel'] = rel(g['turn'], aud[g['ep']]['cause_turn'])
        g['signal_set'] = g['aud']['cause_class'] in AGENT and g['rel'] in ('at', 'after')   # agent fault, turn not before the cause
    return gs, aud


def pairs_of(gs, run, scorers):
    """One row per pair of `run` in the groups that every scorer in `scorers` scored."""
    out = []
    for g in gs:
        if run not in g['pairs'] or any(g['score'][s] is None for s in scorers):
            continue
        pr = g['pairs'][run]
        tr = {arm: [r == 1.0 for t, r in sorted(g['arms'][str(pr[arm])]['trials'].items()) if t.startswith(pr['trials_from'] + '/')]
              for arm in ('top', 'bottom')}
        rate = {arm: sum(tr[arm]) / len(tr[arm]) for arm in tr}
        out.append({'g': g, 'ep': g['ep'], 'top': pr['top'], 'bottom': pr['bottom'], 'trials': tr, 'rate': rate,
                    'd_real': rate['top'] - rate['bottom']})
    return out


def dy(ps, s):
    return [(p['g']['score'][s][p['top']] - p['g']['score'][s][p['bottom']], p['d_real']) for p in ps]


def trials(ps, s):
    return [(p['g']['score'][s][p[arm]], y) for p in ps for arm in ('top', 'bottom') for y in p['trials'][arm]]


STATS = {
    'brier': lambda ps, s: st.mean((x - y) ** 2 for x, y in trials(ps, s)),
    'auc': lambda ps, s: auc(*zip(*trials(ps, s))),
    'pair_gain': lambda ps, s: st.mean(2 * d * y - d * d for d, y in dy(ps, s)),
    'cosine': lambda ps, s: (lambda v: sum(d * y for d, y in v) / math.sqrt(sum(d * d for d, _ in v) * sum(y * y for _, y in v))
                             if any(d for d, _ in v) and any(y for _, y in v) else None)(dy(ps, s)),
    'slope': lambda ps, s: (lambda v: sum(d * y for d, y in v) / sum(d * d for d, _ in v) if any(d for d, _ in v) else None)(dy(ps, s)),
}


def pair_stats(ps, s):
    """statistics of scorer s on the pairs ps (see the module docstring)"""
    v = dy(ps, s)
    tr = trials(ps, s)
    hi = [(x, y) for x, y in tr if x >= 0.5]
    out = {'pairs': len(ps), 'trials': len(tr)}
    for k, f in STATS.items():
        out[k] = rnd(f(ps, s))
        out[f'{k}_ci95'] = boot(ps, lambda sample, f=f: f(sample, s))
    out.update(mean_d_pred=mean(d for d, _ in v), mean_abs_d_pred=mean(abs(d) for d, _ in v), mean_d_real=mean(y for _, y in v),
               pair_mse=mean((d - y) ** 2 for d, y in v), pair_mse_of_no_difference=mean(y * y for _, y in v),
               direction={'pairs_with_real_difference': sum(1 for _, y in v if y), 'same': sum(1 for d, y in v if d * y > 0),
                          'other': sum(1 for d, y in v if d * y < 0), 'predicted_tie': sum(1 for d, y in v if y and d == 0)},
               pairs_predicted_tie=sum(1 for d, _ in v if d == 0),
               mean_score_top=mean(p['g']['score'][s][p['top']] for p in ps), mean_score_bottom=mean(p['g']['score'][s][p['bottom']] for p in ps),
               scored_at_least_half={'trials': len(hi), 'mean_score': mean(x for x, _ in hi), 'pass_rate': mean(y for _, y in hi)})
    return out


def versus(ps, a, b):
    """paired bootstrap over pairs of (scorer a minus scorer b)"""
    def diff(f):
        def g(sample):
            x, y = f(sample, a), f(sample, b)
            return None if x is None or y is None else x - y
        return g
    return {f'{k}_{a}_minus_{b}': {'diff': rnd(diff(f)(ps)), 'ci95': boot(ps, diff(f))} for k, f in STATS.items()}


def advantage(ps, s):
    """where the squared advantages of scorer s lie, over the groups of the pairs ps"""
    ss = lambda p: sum((x - st.mean(p['g']['score'][s])) ** 2 for x in p['g']['score'][s])
    tot = sum(ss(p) for p in ps)
    share = lambda f: {'groups': sum(1 for p in ps if f(p)), 'share': rnd(sum(ss(p) for p in ps if f(p)) / tot) if tot else None}
    dp = lambda p: p['g']['score'][s][p['top']] - p['g']['score'][s][p['bottom']]
    rng = [max(p['g']['score'][s]) - min(p['g']['score'][s]) for p in ps]
    return {'groups': len(ps), 'sum_squared_advantage': rnd(tot), 'mean_squared_advantage_per_group': rnd(tot / len(ps)),
            'mean_score': mean(x for p in ps for x in p['g']['score'][s]), 'range_median': rnd(st.median(rng)), 'range_mean': mean(rng),
            'flat_groups': sum(r == 0 for r in rng),
            'range_mean_agent_fault': mean(x for p, x in zip(ps, rng) if p['g']['aud']['cause_class'] in AGENT),
            'range_mean_unchangeable': mean(x for p, x in zip(ps, rng) if p['g']['aud']['cause_class'] in FIXED),
            'audit_agent_fault_turn_not_before_cause': share(lambda p: p['g']['signal_set']),
            'audit_all_other_groups': share(lambda p: not p['g']['signal_set']),
            'audit_unchangeable': share(lambda p: p['g']['aud']['cause_class'] in FIXED),
            'both_arms_never_passed': share(lambda p: p['rate']['top'] == 0 and p['rate']['bottom'] == 0),
            'equal_pass_rates': share(lambda p: p['d_real'] == 0),
            'real_difference_same_direction': share(lambda p: p['d_real'] * dp(p) > 0),
            'real_difference_other_direction': share(lambda p: p['d_real'] * dp(p) < 0),
            'real_difference_predicted_tie': share(lambda p: p['d_real'] != 0 and dp(p) == 0)}


def gap(rows):
    d = [r['d_real'] for r in rows]
    return {'pairs': len(d), 'top_pass_rate': mean(r['rate']['top'] for r in rows), 'bottom_pass_rate': mean(r['rate']['bottom'] for r in rows),
            'mean_d_real': mean(d), 'ci95': boot(d, st.mean) if len(d) >= 5 else None}


def scoring_report(rid, gs):
    recs = {g['gid']: kt5.score_record(rid, g, 0) for g in gs}
    scored = [g for g in gs if recs[g['gid']]]
    out = {'groups': len(gs), 'groups_scored': len(scored)}
    if not scored:
        return out
    reps = [x for g in scored for x in recs[g['gid']]['by_sample']]
    out['replies'] = {'scored': len(reps), 'with_a_defect': sum(bool(x['defects']) for x in reps),
                      'p_part_above_smallest_p_fixed': sum(1 for x in reps if x['defects'] and x['p_part'] > min(d['p_fixed'] for d in x['defects'])),
                      'p_rest_reply_differs_from_p_rest': sum(1 for g in scored for x in recs[g['gid']]['by_sample'] if x['p_rest_reply'] != recs[g['gid']]['output']['p_rest']),
                      'no_requirement_in_part_K': sum(1 for g in scored if not any(q['part'] == 'K' for q in recs[g['gid']]['output']['requirements']))}
    has_ref = any(g['score']['v5ref'] for g in gs)
    for name, run, scorers in (('oracle1_pairs_v4_v5', 'oracle-1', ('v4', 'v4o0', 'v5')), ('oracle1_pairs_v1_v5', 'oracle-1', ('v1', 'v5')),
                               ('oracle2_pairs_v4_v5', 'oracle-2', ('v4', 'v4o0', 'v5'))):
        scorers += ('v5ref',) if has_ref else ()
        ps = pairs_of(gs, run, scorers)
        ent = {'pairs': len(ps), 'chosen_by': 'v1 scores' if run == 'oracle-1' else 'v4 scores'}
        if len(ps) >= 2:
            for s in scorers:
                ent[s] = pair_stats(ps, s)
                ent[f'advantage_{s}'] = advantage(ps, s)
            if len(ps) >= 20:
                ent['paired'] = {**versus(ps, 'v5', scorers[0]), **(versus(ps, 'v5', 'v4o0') if 'v4o0' in scorers else {}),
                                 **(versus(ps, 'v5', 'v5ref') if has_ref else {})}
            kinds = {'agent_fault_turn_not_before_cause': lambda p: p['g']['signal_set'],
                     'agent_fault_turn_before_cause': lambda p: p['g']['aud']['cause_class'] in AGENT and not p['g']['signal_set'],
                     'unchangeable': lambda p: p['g']['aud']['cause_class'] in FIXED}
            ent['by_audit'] = {k: {'pairs': len(sub), 'mean_d_real': mean(p['d_real'] for p in sub),
                                   **{f'mean_d_pred_{s}': mean(d for d, _ in dy(sub, s)) for s in scorers},
                                   **{f'pair_gain_{s}': mean(2 * d * y - d * d for d, y in dy(sub, s)) for s in scorers},
                                   **{f'mean_score_{s}': mean(x for p in sub for x in p['g']['score'][s]) for s in scorers}}
                               for k, f in kinds.items() for sub in [[p for p in ps if f(p)]]}
        out[name] = ent
    # all continued replies with a v5 score, each with all its trials
    tr = [(g['score']['v5'][int(j)], r == 1.0) for g in scored for j, a in g['arms'].items() for r in a['trials'].values()]
    out['all_continued_replies_v5'] = {'trials': len(tr), 'brier': mean((x - y) ** 2 for x, y in tr), 'auc': rnd(auc(*zip(*tr))),
                                       'mean_score': mean(x for x, _ in tr), 'pass_rate': mean(y for _, y in tr)}
    bins = collections.defaultdict(list)
    for x, y in tr:
        bins[min(int(x * 10), 9)].append((x, y))
    out['calibration_v5'] = [{'bin': f'{b / 10:.1f}-{(b + 1) / 10:.1f}', 'trials': len(v), 'mean_score': mean(x for x, _ in v),
                              'pass_rate': mean(y for _, y in v)} for b, v in sorted(bins.items())]
    # p_rest of the group against the audited class and against whether a continued reply ever passed
    pr = [{'p_rest': recs[g['gid']]['output']['p_rest'], 'class': g['aud']['cause_class'], 'any_pass': any(a['passes'] for a in g['arms'].values()),
           'best_rate': max(a['passes'] / a['n'] for a in g['arms'].values())} for g in scored]
    out['p_rest'] = {'median': st.median(x['p_rest'] for x in pr),
                     'by_audit_class': {c: {'groups': sum(x['class'] == c for x in pr), 'mean_p_rest': mean(x['p_rest'] for x in pr if x['class'] == c)} for c in AGENT + FIXED},
                     'groups_where_a_continued_reply_passed': {'groups': sum(x['any_pass'] for x in pr), 'mean_p_rest': mean(x['p_rest'] for x in pr if x['any_pass'])},
                     'groups_where_none_passed': {'groups': sum(not x['any_pass'] for x in pr), 'mean_p_rest': mean(x['p_rest'] for x in pr if not x['any_pass'])},
                     'spearman_p_rest_vs_best_pass_rate': rnd(kt.spearman([x['p_rest'] for x in pr], [x['best_rate'] for x in pr]))}
    # a second session with another reply order on the same group
    both = [g for g in gs if g['score']['v5'] and g['score']['v5b']]
    if both:
        dev = [(a - st.mean(g['score']['v5']), b - st.mean(g['score']['v5b'])) for g in both for a, b in zip(g['score']['v5'], g['score']['v5b'])]
        sxx, syy, sxy = sum(a * a for a, _ in dev), sum(b * b for _, b in dev), sum(a * b for a, b in dev)
        top = lambda v: max(range(kt.N_SAMPLES), key=lambda j: (v[j], -j))
        out['two_sessions'] = {'groups': len(both), 'within_group_correlation': rnd(sxy / math.sqrt(sxx * syy)) if sxx and syy else None,
                               'mean_abs_difference': mean(abs(a - b) for g in both for a, b in zip(g['score']['v5'], g['score']['v5b'])),
                               'group_mean_spearman': rnd(kt.spearman([st.mean(g['score']['v5']) for g in both], [st.mean(g['score']['v5b']) for g in both])),
                               'same_top_reply': sum(top(g['score']['v5']) == top(g['score']['v5b']) for g in both),
                               'p_rest_mean_abs_difference': mean(abs(recs[g['gid']]['output']['p_rest'] - kt5.score_record(rid, g, 1)['output']['p_rest']) for g in both)}
    # the same prompt and replies under the model of the reference run
    both = [g for g in scored if g['score']['v5ref']]
    if both:
        dev = [(a - st.mean(g['score']['v5']), b - st.mean(g['score']['v5ref'])) for g in both for a, b in zip(g['score']['v5'], g['score']['v5ref'])]
        sxx, syy, sxy = sum(a * a for a, _ in dev), sum(b * b for _, b in dev), sum(a * b for a, b in dev)
        top = lambda v: max(range(kt.N_SAMPLES), key=lambda j: (v[j], -j))
        ref = kt5.params(rid)['compare_run']
        out['versus_reference_run'] = {'run': ref, 'groups': len(both), 'within_group_correlation': rnd(sxy / math.sqrt(sxx * syy)) if sxx and syy else None,
                                       'mean_abs_difference': mean(abs(a - b) for g in both for a, b in zip(g['score']['v5'], g['score']['v5ref'])),
                                       'mean_score_here': mean(x for g in both for x in g['score']['v5']), 'mean_score_reference': mean(x for g in both for x in g['score']['v5ref']),
                                       'range_mean_here': mean(max(g['score']['v5']) - min(g['score']['v5']) for g in both),
                                       'range_mean_reference': mean(max(g['score']['v5ref']) - min(g['score']['v5ref']) for g in both),
                                       'group_mean_spearman': rnd(kt.spearman([st.mean(g['score']['v5']) for g in both], [st.mean(g['score']['v5ref']) for g in both])),
                                       'same_top_reply': sum(top(g['score']['v5']) == top(g['score']['v5ref']) for g in both),
                                       'p_rest_median_here': st.median(recs[g['gid']]['output']['p_rest'] for g in both),
                                       'p_rest_median_reference': st.median(kt5.score_record(ref, g, 0)['output']['p_rest'] for g in both)}
    out['cases'] = {g['gid']: [{'sample': int(j), 'passes': a['passes'], 'n': a['n'],
                                **{s: rnd(g['score'][s][int(j)], 3) for s in ('v1', 'v4', 'v5', 'v5ref') if g['score'][s]}} for j, a in sorted(g['arms'].items())]
                    for g in scored if g['ep'] in ('ep019', 'ep030', 'ep061', 'ep095', 'ep032', 'ep068', 'ep042')}
    return out


def localization_report(rid, gs, aud):
    P = kt.KT / rid / 'localize'
    sha = kt5.prompt_of(kt5.params(rid)['localize_prompt'])[2]
    loc = {}
    for e in kt5.eps_of(rid):
        f = P / 'p0' / f'{e["ep"]}.json'
        if f.exists():
            r = get(f)
            assert r['prompt_sha256'] == sha, f'{e["ep"]}: localized with another prompt'
            loc[e['ep']] = r
    if not loc:
        return {'episodes_localized': 0}
    o = {ep: r['output'] for ep, r in loc.items()}
    train = {ep: kt5.train_rule(x) for ep, x in o.items()}
    k1 = {f.stem: get(f)['output']['key_turn'] for f in (kt.KT / 'localize').glob('ep*.json')}
    k3 = {e['ep']: e['key_turn'] for e in get(kt.KT / 'keyturn-3' / 'selection.json')['episodes']}
    cnt = lambda it: dict(sorted(collections.Counter(it).items()))
    r5 = {ep: rel(o[ep]['key_turn'], aud[ep]['cause_turn']) for ep in o}
    cause = [ep for ep in o if aud[ep]['cause_turn'] is not None]
    agent = [ep for ep in o if aud[ep]['cause_class'] in AGENT]
    fixed = [ep for ep in o if aud[ep]['cause_class'] in FIXED]
    def hit(eps):
        given = [ep for ep in eps if o[ep]['key_turn'] is not None]
        return {'episodes': len(eps), **cnt(r5[ep] for ep in eps), 'key_turn_given': len(given),
                'at_among_given': rnd(sum(r5[ep] == 'at' for ep in given) / len(given)) if given else None,
                'before_among_all': rnd(sum(r5[ep] == 'before' for ep in eps) / len(eps)) if eps else None}
    out = {'episodes_localized': len(o), 'wall_s_median': st.median(r['wall_s'] for r in loc.values()),
           'failure_kind': cnt(x['failure_kind'] for x in o.values()), 'train': cnt(str(t) for t in train.values()),
           'why_not_trained': cnt(w for ep, x in o.items() if not train[ep] for w in (
               ['no key turn'] if x['key_turn'] is None else [n for n, bad in (('prefix_blockers', bool(x['prefix_blockers'])), ('alternative', x['alternative'] == 'unlikely'),
                                                                               ('persistence', x['persistence'] == 'unlikely'), ('rest', x['rest'] == 'low')) if bad])),
           'step5_answers_with_key_turn': {f: cnt(x[f] for x in o.values() if x['key_turn'] is not None) for f in ('alternative', 'persistence', 'rest')},
           'key_turn_vs_audited_cause_turn': {
               'v5_episodes_with_cause_turn': hit(cause), 'v5_train_true': hit([ep for ep in cause if train[ep]]),
               'v5_agent_fault': hit([ep for ep in cause if ep in agent]), 'v5_agent_fault_train_true': hit([ep for ep in cause if ep in agent and train[ep]]),
               'v1': cnt(rel(k1[ep], aud[ep]['cause_turn']) for ep in cause), 'v3_selected': cnt(rel(k3.get(ep), aud[ep]['cause_turn']) for ep in cause),
               'v1_agent_fault': cnt(rel(k1[ep], aud[ep]['cause_turn']) for ep in cause if ep in agent),
               'v3_selected_agent_fault': cnt(rel(k3.get(ep), aud[ep]['cause_turn']) for ep in cause if ep in agent)},
           'failure_kind_by_audit_class': {c: cnt(o[ep]['failure_kind'] for ep in o if aud[ep]['cause_class'] == c) for c in AGENT + FIXED},
           'train_by_audit_class': {c: {'episodes': sum(aud[ep]['cause_class'] == c for ep in o),
                                        'train_true': sum(train[ep] for ep in o if aud[ep]['cause_class'] == c)} for c in AGENT + FIXED},
           'abstention': {'audit_unchangeable': {'episodes': len(fixed), 'not_trained': sum(not train[ep] for ep in fixed)},
                          'audit_agent_fault': {'episodes': len(agent), 'not_trained': sum(not train[ep] for ep in agent)}},
           'same_turn_as': {'v1': sum(o[ep]['key_turn'] == k1[ep] for ep in o), 'v3_selected': sum(o[ep]['key_turn'] == k3.get(ep, -1) for ep in o),
                            'either': sum(o[ep]['key_turn'] is not None and o[ep]['key_turn'] in (k1[ep], k3.get(ep)) for ep in o),
                            'no_key_turn': sum(o[ep]['key_turn'] is None for ep in o)}}
    # (a) screening: the old runs' pairs at their own key turns, by the v5 train rule; (b) only where K_v5 is that turn
    for run in ('oracle-1', 'oracle-2'):
        ps = [p for p in pairs_of(gs, run, ()) if p['ep'] in o]
        sig = [p for p in ps if p['g']['signal_set']]
        out[f'pairs_of_{run}'] = {
            'screening_by_train_rule': {str(t): gap([p for p in ps if train[p['ep']] == t]) for t in (True, False)},
            'screening_by_failure_kind': {k: gap([p for p in ps if o[p['ep']]['failure_kind'] == k])
                                          for k in ('wrong_decision', 'not_finished', 'environment', 'unstated', 'unclear')},
            'screening_within_agent_fault_turn_not_before_cause': {str(t): gap([p for p in sig if train[p['ep']] == t]) for t in (True, False)},
            'screening_within_all_other_groups': {str(t): gap([p for p in ps if not p['g']['signal_set'] and train[p['ep']] == t]) for t in (True, False)},
            'pair_at_the_v5_key_turn': {str(t): gap([p for p in ps if o[p['ep']]['key_turn'] == p['g']['turn'] and train[p['ep']] == t]) for t in (True, False)},
            'pair_at_another_turn_than_v5': {str(t): gap([p for p in ps if o[p['ep']]['key_turn'] not in (None, p['g']['turn']) and train[p['ep']] == t]) for t in (True, False)}}
    two = [(o[ep], get(P / 'p1' / f'{ep}.json')['output']) for ep in o if (P / 'p1' / f'{ep}.json').exists()]
    if two:
        out['two_sessions'] = {'episodes': len(two), 'same_key_turn': sum(a['key_turn'] == b['key_turn'] for a, b in two),
                               'both_give_a_key_turn': sum(a['key_turn'] is not None and b['key_turn'] is not None for a, b in two),
                               'same_train': sum(kt5.train_rule(a) == kt5.train_rule(b) for a, b in two),
                               'same_failure_kind': sum(a['failure_kind'] == b['failure_kind'] for a, b in two)}
    out['episodes'] = [{'ep': ep, 'key_turn': x['key_turn'], 'failure_kind': x['failure_kind'], 'train': train[ep], 'alternative': x['alternative'],
                        'persistence': x['persistence'], 'rest': x['rest'], 'prefix_blockers': x['prefix_blockers'], 'key_turn_v1': k1[ep],
                        'key_turn_v3': k3.get(ep), 'audit_cause_turn': aud[ep]['cause_turn'], 'audit_class': aud[ep]['cause_class'], 'vs_cause': r5[ep]}
                       for ep, x in sorted(o.items())]
    return out


def calls(rid):
    P = kt.KT / rid
    files = [get(f) for f in list(P.glob('score/*/o*.json')) + list(P.glob('localize/p*/ep*.json'))]
    return {'calls_ok': len(files), 'failed_attempts': len(list(P.glob('**/calls/**/*.failed.json'))),
            'refusals': len(list(P.glob('**/calls/**/*.refusal.json'))), 'tokens_total': sum(r['tokens'] or 0 for r in files),
            'wall_s_median': st.median(r['wall_s'] for r in files) if files else None,
            'wall_s_total': sum(r['wall_s'] for r in files)}


def report(rid):
    gs, aud = load(rid)
    out = {'at': now(), 'rule': __doc__, 'calls': calls(rid), 'scoring': scoring_report(rid, gs), 'localization': localization_report(rid, gs, aud)}
    put(run_path(rid) / 'analysis.json', out)
    show = {k: v for k, v in out.items() if k != 'rule'}
    show['localization'] = {k: v for k, v in out['localization'].items() if k != 'episodes'}
    print(json.dumps(show, ensure_ascii=False, indent=1))
