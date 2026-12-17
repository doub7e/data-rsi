"""Freeze the native parser query and compute the reproducible rank-128 baseline."""

import importlib.util
import sys

from common import get, put, run_path, sha, state

RUN = 'behavior-native-parser-attribution'
DEST = run_path(RUN)


def pinned_parser():
    from behavior_scale_format import PARSER_SHA

    path = run_path('behavior-scale-brace-screen') / 'pinned_parser.py'
    if sha(path) != PARSER_SHA:
        raise ValueError('Archived Harbor parser checksum differs')
    spec = importlib.util.spec_from_file_location('native_audit_pinned_harbor_parser', path)
    if spec is None or spec.loader is None:
        raise ValueError('Archived Harbor parser cannot be loaded')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.TerminusJSONPlainParser()


def main():
    import behavior_scale_all_draws as plan_builder
    import behavior_scale_build_plan as reply_reader
    import behavior_scale_h200 as scorer

    assert plan_builder.D == DEST and scorer.D == DEST
    reply_reader.load_parser = pinned_parser
    record = DEST / 'query-plan.json'
    if not record.exists():
        state(RUN, 'running', 'classifying_native_replies_and_freezing_query')
        plan_builder.make_plan()
        data = get(record)
        contrast = next(c for c in data['contrasts'] if c['id'] == 'hard_rejection__mean')
        weights = contrast['weights']
        data['contrasts'] = [contrast, {
            'id': 'hard_rejection__failure',
            'weights': {key: value for key, value in weights.items() if value > 0},
        }, {
            'id': 'hard_rejection__recovery',
            'weights': {key: -value for key, value in weights.items() if value < 0},
        }]
        put(record, data)
    else:
        data = get(record)
        assert data['query_token_source'] == 'vllm' and len(data['contrasts']) == 3

    def mark_baseline(name, data):
        assert name == RUN
        put(DEST / 'baseline-result.json', {**data, 'query_plan_sha256': sha(record),
                                            'score_sha256': sha(DEST/'scores.npz')})
        state(name, 'running', 'rank128_baseline_complete')

    def skip_candidate_export(*args, **kwargs):
        # The dedicated evidence exporter reads both full rankings and verifies the original dialogue.
        return None

    if not (DEST/'baseline-result.json').exists():
        scorer.finish = mark_baseline
        scorer.candidate_examples = skip_candidate_export
        scorer.main()
    else:
        baseline = get(DEST/'baseline-result.json')
        assert baseline['query_plan_sha256'] == sha(record)
        assert baseline['score_sha256'] == sha(DEST/'scores.npz')


if __name__ == '__main__':
    main()
