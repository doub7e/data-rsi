"""Compute all-turn exact and rank-128 interpreter-repair influence on H200."""
import os
from pathlib import Path

os.environ["TBV2_AUDIT_CONFIG"] = "configs/outcome-pip-state.json"

import numpy as np
import pyarrow.parquet as pq
import torch

import behavior_scale_h200 as scoring
import tbv2_attribution as base
from attribution_compat import require_cuda_profile
from common import CONFIG, ROOT, get, finish, progress, put, run_path, sha, state
from lorif.curvature import fit_curvature
from lorif.factors import Factors

RUN = "outcome-pip-state-attribution"
DEST = run_path(RUN)
PRIMARY = "local__interaction__mean"


@torch.no_grad()
def solve(matrices, factors, ids, layers):
    dim = (len(next(iter(matrices.values()))), len(ids))
    scores = {name: np.zeros(dim, np.float64) for name in ("exact", "rank128", "dot")}
    checks = []
    options = base.SETUP["curvature"]
    state(RUN, "running", "exact_and_rank128_full_index")
    for i, layer in enumerate(layers):
        name = layer["name"]
        f = factors.pop(name)

        def batches():
            for left in range(0, len(ids), 4096):
                yield Factors(f.left[left:left + 4096], f.right[left:left + 4096])

        q = matrices.pop(name).flatten(1)
        g = f.to(dtype=torch.float32).dense().flatten(1)
        gd = g.double()
        gram = gd.T @ gd
        damping = float(torch.trace(gram)) * options["damping_multiplier"] / gram.shape[0]
        if damping <= 0:
            raise ValueError(f"{name}: nonpositive damping")
        gram.diagonal().add_(damping)
        estimate = torch.cholesky_solve(q.T.double().contiguous(), torch.linalg.cholesky(gram)).T
        residual = float((estimate @ gram - q).norm() / q.norm().clamp_min(1e-12))
        if residual > 1e-7:
            raise ValueError(f"{name}: exact solve residual {residual}")
        scores["exact"] += (estimate @ gd.T).cpu().numpy()
        del estimate, gram, gd
        curv = fit_curvature(
            batches, f.shape, num_examples=len(ids), rank=options["rank"], oversample=options["oversample"],
            num_power_iterations=options["num_power_iterations"], damping_multiplier=options["damping_multiplier"],
            mode=options["mode"], seed=options["seed"], device="cuda:0", dtype=torch.float32,
        )
        relative_damping = abs(damping / curv.damping - 1)
        if relative_damping > 1e-4:
            raise ValueError(f"{name}: rank approximation and exact damping differ")
        projected = q @ curv.right_vectors
        preconditioned = (q - projected @ curv.right_vectors.T) / (curv.tail_variance + curv.damping)
        preconditioned += (projected / (curv.singular_values.square() + curv.damping)) @ curv.right_vectors.T
        scores["rank128"] += (preconditioned @ g.T).cpu().numpy()
        scores["dot"] += (q @ g.T).cpu().numpy()
        checks.append(dict(layer=name, damping=damping, damping_relative_error=relative_damping, residual=residual))
        if (i + 1) % 4 == 0 or i + 1 == len(layers):
            progress(RUN, i + 1, len(layers), "exact_and_rank128_full_index")
            print("CURVATURE", i + 1, len(layers), name, flush=True)
        del f, g, q, curv, preconditioned
    assert all(np.isfinite(matrix).all() for matrix in scores.values())
    return scores, checks


def export_heads(scores, ids, names):
    headings = {}
    target = names.index(PRIMARY)
    for method, matrix in scores.items():
        data = matrix[target]
        headings[method] = {
            side: [{"rank": j, "turn": ids[idx], "score": float(data[idx])}
                   for j, idx in enumerate(order[:12], 1)]
            for side, order in [("positive", np.argsort(-data, kind="stable")), ("negative", np.argsort(data, kind="stable"))]
        }
    wanted_turns = {row["turn"] for method in headings.values() for side in method.values() for row in side}
    led = {}
    with (run_path("prepare") / "turns.jsonl").open() as reader:
        import json
        for line in reader:
            row = json.loads(line)
            if row["index"] in wanted_turns:
                led[row["index"]] = row
    assert set(led) == wanted_turns
    source_rows = {row["row"] for row in led.values()}
    source = {}
    offset = 0
    for file in get(run_path("assets") / "result.json")["dataset_files"]:
        path = ROOT / file["path"]
        block = pq.ParquetFile(path)
        for i in range(block.num_row_groups):
            count = block.metadata.row_group(i).num_rows
            matches = sorted(j for j in source_rows if offset <= j < offset + count)
            if matches:
                data = block.read_row_group(i, columns=["conversations"])
                for j in matches:
                    source[j] = {"conversations": data.column(0)[j-offset].as_py(),
                                 "file": file["path"], "sha256": file["sha256"]}
            offset += count
    assert set(source) == source_rows
    sample = {}
    for tid, row in led.items():
        messages = source[row["row"]]["conversations"]
        idx = row["message_index"]
        assert messages[idx]["role"] == "assistant"
        sample[tid] = dict(source_row=row["row"], target_message_index=idx, task=row.get("task"),
                           source_file=source[row["row"]]["file"], source_sha256=source[row["row"]]["sha256"],
                           conversations=messages, all_query_scores={
                               method: {name: float(matrix[j, ids.index(tid)]) for j, name in enumerate(names)}
                               for method, matrix in scores.items()})
    put(DEST / "head-review.json", dict(primary_query=PRIMARY, rankings=headings, examples=sample))


def main():
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG["projection_seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    require_cuda_profile("turn-h200")
    plan = get(DEST / "query-plan.json")
    calibration = get(run_path("pilot") / "result.json")["projection"]
    layers = calibration["layers"]
    state(RUN, "running", "tokenize_frozen_queries")
    rows = scoring.tokenise(plan)
    vectors = scoring.collect_vectors(plan, rows, layers)
    torch.cuda.empty_cache()
    aggregates, matrices = scoring.aggregates_and_gram(vectors, plan, layers)
    names = [r["id"] for r in aggregates]
    snapshot, ids = base.index_snapshot()
    assert len(ids) == 19968 and len(set(ids)) == len(ids)
    factors = base.stage_factors(snapshot, layers, len(ids), calibration["turns_ledger_sha256"])
    scores, checks = solve(matrices, factors, ids, layers)
    output = DEST / "scores.npz"
    partial = output.with_suffix(".partial.npz")
    np.savez_compressed(partial, query_id=names, turn_index=ids, **scores)
    os.replace(partial, output)
    put(DEST / "curvature-summary.json", {"layers": checks, "options": base.SETUP["curvature"],
                                          "score_file_sha256": sha(output)})
    export_heads(scores, ids, names)
    finish(RUN, {"metrics": {"query_replies": len(rows), "indexed_turns": len(ids),
                            "aggregate_gradients": len(aggregates), "projection_layers": len(layers)},
                 "raw_head_archive": "head-review.json"})


if __name__ == "__main__":
    main()
