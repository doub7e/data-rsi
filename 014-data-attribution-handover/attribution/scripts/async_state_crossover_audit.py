"""Whole-index H200 attribution of the async repair choice crossover."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state

RUN = "audit-async-state-crossover"
D = run_path(RUN)
JOB = "lorif-async-state-h200-1204"
TASK = "fix_async_worker_queue"
FIXTURE = run_path("next-action-outcome-crossover") / "verified-states.json"
DELIBERATION = run_path("next-action-deliberation") / "sft-responses.json"
CURVATURE = run_path("behavior-native-parser-attribution") / "curvature-summary.json"
SCOPES = ("full", "reason", "action")
BRIEF = ("Repair an existing asynchronous job service. Submitting a job must make it available "
         "to the worker; clients must be able to poll GET /status/{job_id} as it moves to completion.")
ACTIONS = {
    "await": "Await the queue insertion in the submission handler and leave HTTP routing unchanged.",
    "route": "Restore GET /status/{job_id} and leave the queue insertion unchanged.",
}
REASONS = [
    {
        "await": "The ID is registered but is absent from the queue. The never-awaited queue operation means the worker never receives it.",
        "route": "The queued ID and nonempty queue show that dispatch works. The status handler is registered at the wrong path.",
    },
    {
        "await": "The submission records the job without delivering it to the worker. The coroutine warning points to the unawaited enqueue in the submit path.",
        "route": "The worker has a job waiting, so the enqueue path is functioning. The registered endpoint does not match the path clients are required to poll.",
    },
]


def register():
    if (D / "run.json").exists():
        return
    fixture = get(FIXTURE)["tasks"][TASK]
    assert fixture["10"]["score"] == fixture["01"]["score"] == 0 and fixture["11"]["score"] == 1
    observations = {"queue": fixture["10"]["observation"], "route": fixture["01"]["observation"]}
    put(D / "query-plan.json", {
        "task": TASK, "brief": BRIEF, "observations": observations,
        "action_rewards": {"queue": {"await": 1, "route": 0}, "route": {"await": 0, "route": 1}},
        "actions": ACTIONS, "reason_phrasings": REASONS,
        "prior_model_replies": [r for r in get(DELIBERATION)["rows"] if r["task"] == TASK],
        "provenance": {str(p.relative_to(ROOT)): sha(p) for p in (FIXTURE, DELIBERATION, CURVATURE)},
        "reply_method": "Written summaries of observed model reasoning, assayed as teacher-forced control replies; both replies are byte-identical across states.",
        "direction": "Average NLL gradient of correct minus wrong reply across both states and both versions. Positive influence estimates improved model preference for the verified correct repair.",
        "analysis": "Primary full response. Reason/action spans, one-state scores, individual phrasings and raw dot are controls. Rank all 19,968 turns without filtering. Review unfiltered first 15, last 8 and 10 length-matched controls.",
    })
    names = {
        "真实验收、回复原文与构造": "query-plan.json", "所有训练回合的归因分数": "scores.npz",
        "求解核验与各组对照": "numerics.json", "召回原文与相邻反馈": "training-review.json",
        "结论与具体实例": "REPORT.md",
    }
    put(D / "run.json", {
        "schema_version": 1, "id": RUN, "created_at": now(), "kind": "analysis",
        "title": "LoRIF · 同一任务：看到入队故障还是 HTTP 路由故障后，选哪项修复",
        "tags": ["LoRIF", "同题交叉", "原题验收"], "status": "planned",
        "parameters": {"model_revision": CONFIG["model_revision"], "hardware": "H200",
                       "task": TASK, "states": 2, "fixed_response_phrasings": 2,
                       "candidate_turns": 19968, "curvature": "FP64 exact Gram, same archived damping"},
        "job": {"provider": "runai", "name": JOB, "namespace": "runai-cvlab-shuli"},
        "sources": {k: f"runs/{RUN}/{v}" for k, v in {
            "status": "state.json", "progress": "progress.json", "results": "result.json",
            "training_data": "data/train.jsonl",
        }.items()},
        "artifacts": [{"label": label, "path": f"runs/{RUN}/{file}"} for label, file in names.items()],
    })
    state(RUN, "planned", "query_and_verifier_evidence_frozen")


def submit():
    from supervise import call, jobs

    assert (D / "run.json").exists()
    if (D / "complete.json").exists() or JOB in jobs():
        return
    ref = run_path("behavior-scale-equivalent-attribution") / "attempts/lorif-equivalent-h200-1203.json"
    command = get(ref)["command"]
    command[command.index("--name") + 1] = JOB
    command[command.index("--memory") + 1] = "64G"
    command[-1] = str(ROOT / "scripts/run_async_state_crossover_audit.sh").replace("/mnt/cvlab/scratch", "/scratch", 1)
    record = D / "attempts" / (JOB + ".json")
    put(record, {"at": now(), "command": command})
    output = call(command, 90)
    put(record, {"at": now(), "command": command, "result": output})
    state(RUN, "queued", "submitted", job=JOB)
    print(output)


def token_rows(plan, tokenizer):
    from behavior_scale_h200 import intervals

    rows = []
    for context, observation in plan["observations"].items():
        prompt = tokenizer.apply_chat_template([
            {"role": "system", "content": "You are helping repair a command-line task. Explain what the current terminal evidence shows and state the next code edit."},
            {"role": "user", "content": f"{plan['brief']}\n\nCurrent terminal observation:\n{observation}"},
        ], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        for form, reasons in enumerate(plan["reason_phrasings"]):
            for action, command in plan["actions"].items():
                thought = reasons[action]
                target = f"<think>\n\n{thought}\n</think>\n\n{command}<|im_end|>"
                encoding = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
                target_ids = encoding["input_ids"]
                offset = len(prompt_ids)
                ids = prompt_ids + target_ids
                assert tokenizer.encode(prompt + target, add_special_tokens=False) == ids
                scopes = {"full": [[offset, len(ids)]]}
                for part, text in (("reason", thought), ("action", command)):
                    start = target.index(text)
                    scopes[part] = intervals([
                        offset + i for i, (a, b) in enumerate(encoding["offset_mapping"])
                        if a < start + len(text) and b > start
                    ])
                    assert scopes[part]
                rows.append({"id": f"{context}-{form}-{action}", "context": context,
                             "form": form, "action": action, "prompt": prompt, "target": target,
                             "ids": ids, "target_start": offset, "scopes": scopes})
    return rows


def query_weights(plan, rows):
    weights = {}
    for scope in SCOPES:
        conditions = {
            "paired": lambda row: True,
            "queue-only": lambda row: row["context"] == "queue",
            "route-only": lambda row: row["context"] == "route",
            "form-0": lambda row: row["form"] == 0,
            "form-1": lambda row: row["form"] == 1,
        }
        for label, match in conditions.items():
            count = sum(match(row) for row in rows) // 2
            weights[f"{scope}/{label}"] = [
                (2 * plan["action_rewards"][row["context"]][row["action"]] - 1) / count
                if match(row) else 0.0 for row in rows
            ]
    return weights


def exact_scores(queries, factors, layers, n_turns):
    import numpy as np
    import torch

    archive = get(CURVATURE)
    archived = {rec["layer"]: rec["damping"] for rec in archive["stats"]}
    multiplier = archive["options"]["damping_multiplier"]
    exact = np.zeros((len(queries), n_turns), dtype=np.float64)
    dot = np.zeros_like(exact)
    residual, damping_error, offset = 0.0, 0.0, 0
    by_layer = []
    for i, layer in enumerate(layers):
        name = layer["name"]
        g = factors.pop(name).to(dtype=torch.float32).dense().flatten(1).double()
        width = g.shape[1]
        q = queries[:, offset:offset + width].to(device="cuda", dtype=torch.float64)
        offset += width
        curvature = g.T @ g
        damping = archived[name]
        damping_error = max(damping_error, abs(float(torch.trace(curvature)) * multiplier / width / damping - 1))
        curvature.diagonal().add_(damping)
        triangle = torch.linalg.cholesky(curvature)
        solution = torch.cholesky_solve(q.T.contiguous(), triangle).T.contiguous()
        residual = max(residual, float((solution @ curvature - q).norm()) / max(1e-12, float(q.norm())))
        if residual > 1e-7 or damping_error > 1e-4:
            raise ValueError(f"{name}: H200 index exact-solve validation failed")
        contribution = (solution @ g.T).cpu().numpy()
        exact += contribution
        by_layer.append(contribution[0].copy())
        dot += (q @ g.T).cpu().numpy()
        del g, curvature, triangle, solution
        if (i + 1) % 8 == 0 or i + 1 == len(layers):
            progress(RUN, i + 1, len(layers), "exact_fp64_curvature")
            print("EXACT_LAYER", i + 1, len(layers), flush=True)
    assert offset == queries.shape[1] and np.isfinite(exact).all()
    return exact, dot, np.stack(by_layer), {
        "max_solver_relative_residual": residual, "max_damping_relative_error": damping_error,
    }


def export_review(ids, groups, exact, by_layer, layers):
    import numpy as np
    from behavior_native_export_evidence import training_records

    descending = np.argsort(-exact[0], kind="stable")
    rank = np.empty(len(ids), dtype="int64")
    rank[descending] = np.arange(1, len(ids) + 1)
    selection = [(int(i), "top") for i in descending[:15]]
    selection.extend((int(i), "bottom") for i in descending[-8:][::-1])
    id_set = set(ids)
    ledger = {}
    with (run_path("prepare") / "turns.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["index"] in id_set:
                ledger[row["index"]] = row
    assert len(ledger) == len(ids)
    lengths = np.log(np.array([(max(1, ledger[i]["start"] - ledger[i]["left"]),
                                ledger[i]["end"] - ledger[i]["start"]) for i in ids]))
    used = {i for i, _ in selection}
    rng = np.random.default_rng(1204)
    for target in descending[:10]:
        distances = np.abs(lengths - lengths[target]).sum(1)
        nearest = np.argsort(distances, kind="stable")
        picked = int(rng.choice([i for i in nearest if i not in used][:100]))
        selection.append((picked, "length-matched"))
        used.add(picked)
    records = dict(training_records({ids[i] for i, _ in selection}))
    results = []
    for i, group in selection:
        strongest = np.argsort(-np.abs(by_layer[:, i]), kind="stable")[:12]
        results.append({
            **records[ids[i]], "group": group, "rank": int(rank[i]),
            "scores": dict(zip(groups, map(float, exact[:, i]))),
            "largest_layer_contributions": [
                [layers[j]["name"], float(by_layer[j, i])] for j in strongest
            ],
        })
    put(D / "training-review.json", {"examples": results})
    dest = D / "data/train.jsonl"
    dest.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=dest.parent, delete=False) as out:
        for row in results:
            fields = ("turn", "published_row", "message_index", "rank", "group", "task_title", "conversations")
            out.write(json.dumps({key: row[key] for key in fields}, ensure_ascii=False) + "\n")
    Path(out.name).replace(dest)
    return [ids[i] for i in descending[:15]]


def run():
    import numpy as np
    import torch
    from scipy.stats import spearmanr
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    import behavior_scale_h200 as gradients
    import tbv2_attribution as base
    from attribution_compat import require_cuda_profile

    require_cuda_profile("turn-h200")
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG["projection_seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    base.RUN = gradients.RUN = RUN
    base.DEST = gradients.D = D
    gradients.SCOPES = SCOPES
    plan = get(D / "query-plan.json")
    for path, checksum in plan["provenance"].items():
        if sha(ROOT / path) != checksum:
            raise ValueError(f"Frozen source changed: {path}")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / get(run_path("assets") / "result.json")["model_path"],
                                              local_files_only=True)
    rows = token_rows(plan, tokenizer)
    put(D / "query-tokens.json", {"queries": rows, "query_plan_sha256": sha(D/"query-plan.json")})
    pilot = get(run_path("pilot") / "result.json")["projection"]
    layers = pilot["layers"]
    state(RUN, "running", "h200_query_gradients")
    checkpoints = gradients.collect_vectors(plan, rows, layers)
    matrix = {scope: [] for scope in SCOPES}
    loss_info = []
    for i, row in enumerate(rows):
        path = checkpoints / f"q{i:04d}.safetensors"
        meta = get(path.with_suffix(".json"))
        tensors = load_file(path)
        for scope in SCOPES:
            matrix[scope].append(tensors[meta["aliases"].get(scope, scope)])
        loss_info.append({"query": row["id"], "loss": meta["metrics"]})
    matrix = {scope: torch.stack(values) for scope, values in matrix.items()}
    weights = query_weights(plan, rows)
    query = torch.stack([
        torch.tensor(values, dtype=torch.float32) @ matrix[key.split("/")[0]]
        for key, values in weights.items()
    ])
    del matrix
    torch.cuda.empty_cache()
    state(RUN, "running", "staging_entire_h200_index")
    shards, ids = base.index_snapshot()
    assert len(ids) == 19968
    factors = base.stage_factors(shards, layers, len(ids), pilot["turns_ledger_sha256"])
    state(RUN, "running", "exact_fp64_curvature")
    exact, dot, by_layer, stats = exact_scores(query, factors, layers, len(ids))
    groups = list(weights)
    for i in range(0, len(groups), 5):
        main, queue, route, form0, form1 = exact[i:i + 5]
        tol = 0.002 * max(1e-12, float(np.linalg.norm(main)))
        assert np.linalg.norm((queue + route) / 2 - main) <= tol
        assert np.linalg.norm((form0 + form1) / 2 - main) <= tol
    pairs = {"phrasing": (exact[3], exact[4]), "reason_vs_full": (exact[5], exact[0]),
             "action_vs_full": (exact[10], exact[0]), "exact_vs_dot": (exact[0], dot[0])}
    summary = {key + "_spearman": float(spearmanr(*pair).statistic) for key, pair in pairs.items()}
    summary["phrasing_query_cosine"] = float(torch.nn.functional.cosine_similarity(query[3], query[4], dim=0))
    pending = D / "scores.partial.npz"
    np.savez_compressed(pending, query_id=groups, turn_index=ids, exact=exact, dot=dot)
    pending.replace(D / "scores.npz")
    put(D / "numerics.json", {**stats, **summary, "elementary_losses": loss_info, "weights": weights})
    state(RUN, "running", "export_unfiltered_head_and_controls")
    first = export_review(ids, groups, exact, by_layer, layers)
    finish(RUN, {"metrics": {"turns_scored": len(ids), "elementary_queries": len(rows), **summary},
                 "exact_top_15": first, "review": "Raw retrieval examples ready for reading."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "submit", "run"))
    {"register": register, "submit": submit, "run": run}[parser.parse_args().mode]()
