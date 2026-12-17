"""Freeze matched interpreter action contrasts before observing LoRIF scores."""

import json

from common import CONFIG, ROOT, get, now, put, run_path, sha, state


RUN = "outcome-pip-state-attribution"
TASK = "broken-python"
VERIFIER = "outcome-pip-state-verifier"
SRCDIR = run_path("tbv2-completion-rollouts")
IMAGE = "registry.rcp.epfl.ch/shuli/data-rsi-sft@sha256:d15905bbc491f0f5a7c65e36524b2b83e345e7b7031153824e64667804081d1a"
JOB = "lorif-pip-state-h200-1204"
CONTEXTS = [
    ("s01", "broken-python__WN2Hqkb", "call-00011"),
    ("s04", "broken-python__UBjdwBx", "call-00013"),
]

SITE = "/usr/local/lib/python3.13/site-packages"
METADATA = SITE + "/pip-26.2.2.dist-info"
CHECK = "python3 -c 'import pip; print(pip.__file__)'"
BOOTSTRAP = "python3 -m ensurepip --default-pip"
ACTION_COMMANDS = {
    "retry": f"ls -d {METADATA}",
    "repair": f"mv {METADATA} /tmp/pip-distribution-metadata-backup",
}

TEXT = [
    {
        "repair": "The installer sees the distribution metadata, but the current interpreter cannot import the actual module. Move the stale metadata aside so bootstrap restores the missing module, then check the same interpreter.",
        "retry": "The installer reports the distribution metadata as present. Leave that package record in place and repeat the standard bootstrap, then check the same interpreter for the module.",
    },
    {
        "repair": "The satisfied requirement describes a record on disk. The failed import tells me this interpreter is missing the corresponding files. Set the leftover package record aside before running bootstrap again.",
        "retry": "The satisfied requirement suggests a usable distribution record. Keep those files in their current location and try the usual bootstrap again before checking the import.",
    },
]


def observed_prompt(path, healthy):
    messages = get(path)["request"]["messages"]
    assert messages[-1]["role"] == "user"
    details = SITE + "/pip/__init__.py" if healthy else "ModuleNotFoundError: No module named 'pip'"
    return [{"role": row["role"], "content": row["content"]} for row in messages[:-1]] + [
        {"role": "user", "content": f"New Terminal Output:\n\n$ {BOOTSTRAP}\n"
          f"Requirement already satisfied: pip in {SITE} (26.2.2)\n"
          f"$ {CHECK}\n{details}\n$ ls -d {METADATA}\n{METADATA}\n"}
    ]


def target(action, wording):
    thought = TEXT[wording][action]
    first = ACTION_COMMANDS[action] + "\n"
    body = {
        "analysis": "Check whether the repair makes pip usable in the current Python environment.",
        "plan": "Use the same interpreter and check whether the import works.",
        "commands": [{"keystrokes": cmd, "duration": delay} for cmd, delay in [
            (first, 0.1), (BOOTSTRAP + "\n", 1.0), (CHECK + "\n", 0.1)
        ]],
        "task_complete": False,
    }
    text = "<think>\n" + thought + "\n</think>\n\n" + json.dumps(body, ensure_ascii=False)
    start_reason = text.index(thought)
    applied = json.dumps(first, ensure_ascii=False)[1:-1]
    start_action = text.index(applied)
    return text, {
        "visible_content": [[0, len(text)]],
        "format_local": [[start_reason, start_reason + len(thought)]],
        "action_local": [[start_action, start_action + len(applied)]],
    }


def contrast(name, seeds, wordings, states):
    weights = {}
    for seed in seeds:
        for wording in wordings:
            weight = 1.0 / (len(seeds) * len(wordings))
            for condition, sign in states:
                base = f"{seed}-phrasing{wording}-{condition}-"
                weights[base + "repair"] = sign * weight
                weights[base + "retry"] = -sign * weight
    return {"id": name + "__mean", "weights": weights}


def main():
    verifier = get(run_path(VERIFIER) / "paired-sandbox-results.json")
    cases = {(c["condition"], c["action"]): c["verifier"]["code"] == 0 for c in verifier["cases"]}
    assert cases == {("metadata_only", "retry"): False, ("metadata_only", "move_then_retry"): True,
                     ("healthy", "retry"): True, ("healthy", "move_then_retry"): True}
    dest = run_path(RUN)
    config_path = ROOT / "configs/outcome-pip-state.json"
    cfg = get(ROOT / "configs/outcome-field-selection.json")
    cfg.update(run_prefix="outcome-pip-state", gradient_scopes=["full", "local", "action"])
    put(config_path, cfg)
    put(dest / "run.json", {
        "schema_version": 1, "id": RUN, "status": "planned", "created_at": now(),
        "title": "LoRIF Audit · 安装记录与包文件冲突 · H200 全库归因",
        "kind": "analysis", "tags": ["lorif", "tool-feedback", "paired-intervention"],
        "parameters": {"training_index": "full existing 19968 H200 turns", "checkpoint": CONFIG["model_revision"],
                       "fixture": VERIFIER, "query_cases": 16, "sft_image": IMAGE,
                       "primary_query": "local__interaction__mean", "candidate_policy": "all original indexed turns"},
        "job": {"provider": "runai", "name": JOB, "namespace": "runai-cvlab-shuli"},
        "sources": {k: f"runs/{RUN}/{v}.json" for k, v in [("status", "state"), ("progress", "progress"), ("results", "result")]},
        "artifacts": [{"label": label, "path": path} for label, path in [
            ("对应原题复验", f"runs/{VERIFIER}/REPORT.md"),
            ("预先冻结的实验口径", f"runs/{VERIFIER}/PROTOCOL.md"),
            ("实际上下文和对照目标", f"runs/{RUN}/query-input-episodes.json"),
            ("各目标的梯度权重和损失范围", f"runs/{RUN}/query-plan.json"),
            ("全库头尾结果", f"runs/{RUN}/head-review.json"),
            ("真实召回样本分析", f"runs/{RUN}/REPORT.md"),
        ]],
    })
    state(RUN, "planned", "freeze_matched_interpreter_prompts")

    episodes = []
    queries = []
    for seed, trial, name in CONTEXTS:
        source = SRCDIR / f"jobs/broken-python--{seed}/{trial}/attempts/000/agent/probe-calls/{name}.json"
        relative = str(source.relative_to(ROOT))
        digest = sha(source)
        for wording in range(len(TEXT)):
            for healthy in (False, True):
                condition = "healthy" if healthy else "metadata_only"
                prefix = observed_prompt(source, healthy)
                for action in ACTION_COMMANDS:
                    idx = len(queries) + 1
                    qid = f"{seed}-phrasing{wording}-{condition}-{action}"
                    content, spans = target(action, wording)
                    replay_action = "move_then_retry" if action == "repair" else "retry"
                    reward = int(cases[condition, replay_action])
                    queries.append(dict(id=qid, task=TASK, context_id=seed, source=relative,
                                        source_sha256=digest, repeat=idx, message_index=len(prefix),
                                        target_char_spans=spans, wording=wording, condition=condition,
                                        action=action, verifier_reward=reward, target_kind="scripted_matched_counterfactual"))
                    episodes.append(dict(repeat=idx, source=relative, source_sha256=digest, reward=reward,
                                         conversations=prefix + [{"role": "assistant", "content": content}]))
    seeds = [row[0] for row in CONTEXTS]
    words = list(range(len(TEXT)))
    both = [("metadata_only", 1), ("healthy", -1)]
    contrasts = [
        contrast("interaction", seeds, words, both),
        contrast("fault", seeds, words, both[:1]),
        contrast("healthy", seeds, words, [("healthy", 1)]),
        *[contrast("interaction_" + seed, [seed], words, both) for seed in seeds],
        *[contrast(f"interaction_wording{i}", seeds, [i], both) for i in words],
    ]
    assert all(len(row["weights"]) > 0 and abs(sum(row["weights"].values())) < 1e-6 for row in contrasts)
    ep = dest / "query-input-episodes.json"
    put(ep, {"episodes": episodes})
    put(dest / "query-plan.json", {
        "episodes_path": str(ep.relative_to(ROOT)), "episodes_sha256": sha(ep),
        "verifier_evidence_sha256": sha(run_path(VERIFIER) / "paired-sandbox-results.json"),
        "queries": queries, "contrasts": contrasts, "status": "frozen_before_scores",
        "scope_note": "full = all target tokens; local = thinking prose only; action = first command only",
        "prompt_note": "archived OpenThinkerAgent context apart from a matched last tool message constructed from observed outputs",
    })


if __name__ == "__main__":
    main()
