"""Offline GRPO on whole trajectories. Paths in train-config.json are experiment-relative.

Use A's configuration with trajectory data and a separate out. To reuse a smoke run's
scores, point base_cache_dir at its base_logprobs directory (same base and temperature).
Keep data, seed and accum fixed when resuming an optimizer checkpoint.
"""

import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from traj_grpo_data import content_sha1  # also adds scripts/ to the import path
from keyturn_grpo import (atomic_json, grpo_loss, load_base, load_checkpoint, save_checkpoint,
                          save_merged, trim_metrics, with_lora)


def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def write_state(out, stage, state="running", **fields):
    if rank_world()[0] == 0:
        atomic_json(out / "state.json", dict(state=state, stage=stage, **fields,
                                             updated_at=datetime.now(timezone.utc).isoformat()))


def n_loss(row):
    return sum(b - a for a, b in row["spans"])


def load_trajectories(path, limit=None):
    groups = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            r = json.loads(line)
            ids, spans = r["token_ids"], r["spans"]
            assert r["id"] not in seen and spans, r["id"]
            seen.add(r["id"])
            end = 0
            for a, b in spans:
                assert end <= a and 0 < a < b <= len(ids), r["id"]
                end = b
            assert end == len(ids) and r["content_sha1"] == content_sha1(ids, spans), r["id"]
            groups[r["trajectory"]].append(r)
    keys = sorted(groups)[:limit]
    assert keys, "no usable trajectories"
    for key in keys:
        rows = groups[key]
        denom = sum(map(n_loss, rows))
        assert all(r["n_traj_completion_tokens"] == denom and
                   (r["task"], r["reward"], r["advantage"]) ==
                   (rows[0]["task"], rows[0]["reward"], rows[0]["advantage"]) for r in rows), key
    return {k: groups[k] for k in keys}


def span_logprobs(model, token_ids, spans, temperature, chunk):
    """One causal backbone pass. Index only predictors of action tokens for the LM head."""
    lm = model.get_base_model()
    ids = torch.tensor(token_ids, dtype=torch.long, device=lm.device)
    hidden = lm.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
    pos = torch.cat([torch.arange(a, b, device=ids.device) for a, b in spans])
    features, labels = hidden.index_select(0, pos - 1), ids.index_select(0, pos)

    def score(x, y):
        lp = (lm.lm_head(x).float() / temperature).log_softmax(-1)
        return lp.gather(-1, y[:, None]).squeeze(-1)

    pieces = []
    for x, y in zip(features.split(chunk), labels.split(chunk)):
        pieces.append(checkpoint(score, x, y, use_reentrant=False, preserve_rng_state=False)
                      if torch.is_grad_enabled() else score(x, y))
    return torch.cat(pieces)


def partition(items, costs, size):
    """Longest first to the least loaded rank. Preserve step order within a rank."""
    if size == 1:
        return [items]
    bins, loads = [[] for _ in range(size)], [0] * size
    for i in sorted(range(len(items)), key=costs.__getitem__, reverse=True):
        rank = min(range(size), key=loads.__getitem__)
        bins[rank].append(i)
        loads[rank] += costs[i]
    return [[items[i] for i in sorted(indices)] for indices in bins]


@torch.no_grad()
def cache_base_logprobs(model, trajectories, cache_dir, cfg):
    rank, world = rank_world()
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Identical content across different trajectories must have one cache writer.
    unique = {r["content_sha1"]: r for rows in trajectories.values() for r in rows}
    rows = list(unique.values())
    local = partition(rows, [len(r["token_ids"]) for r in rows], world)[rank]
    model.eval()
    written = 0
    with model.disable_adapter():
        for r in local:
            path = cache_dir / (r["content_sha1"] + ".npy")
            shape = (n_loss(r),)
            if path.is_file() and np.load(path, mmap_mode="r", allow_pickle=False).shape == shape:
                continue
            lp = span_logprobs(model, r["token_ids"], r["spans"], cfg["temperature"], cfg["chunk"])
            assert lp.shape == shape
            tmp = path.with_suffix(".npy.tmp")
            with tmp.open("wb") as fp:
                np.save(fp, lp.cpu().numpy(), allow_pickle=False)
            tmp.replace(path)
            written += 1
    print(f"rank {rank}: base_logprobs {len(local)} checked, {written} written", flush=True)
    if world > 1:
        dist.barrier()


def segment_objective(model, row, cache_dir, cfg, group_size):
    lp = span_logprobs(model, row["token_ids"], row["spans"], cfg["temperature"], cfg["chunk"])
    old = np.load(cache_dir / (row["content_sha1"] + ".npy"), allow_pickle=False)
    assert old.shape == lp.shape == (n_loss(row),), row["id"]
    mean, pg, kl, ratio = grpo_loss(lp, torch.from_numpy(old).to(lp.device), row["advantage"],
                                    cfg["clip_eps"], cfg["kl_beta"])
    # grpo_loss averages tokens in this segment. Undo that mean before normalizing.
    weight = lp.numel() / (row["n_traj_completion_tokens"] * group_size)
    return mean * weight, pg.mean() * weight, kl, ratio


def segment_position(spans, offset):
    """Convert an offset in concatenated loss tokens to an absolute segment position."""
    for a, b in spans:
        if offset < b - a:
            return a + offset
        offset -= b - a
    raise AssertionError("loss-token offset outside spans")


def train_step(model, optimizer, trainable, trajectories, group, cache_dir, cfg):
    """rank_tokens and tokens_per_s count complete forward inputs; n_tokens counts loss tokens.

    kl_max_pos is the zero-based position in kl_max_row's original token_ids.
    """
    rank, world = rank_world()
    device = trainable[0].device
    t0 = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    costs = [sum(len(r["token_ids"]) for r in trajectories[k]) for k in group]
    bins = partition(group, costs, world)
    cost = dict(zip(group, costs))
    rank_tokens = [sum(cost[k] for k in keys) for keys in bins]
    rank_loss_tokens = [sum(trajectories[k][0]["n_traj_completion_tokens"] for k in keys) for keys in bins]
    loss_sum = pg_sum = kl_sum = ratio_sum = 0.0
    n_clipped = n_tokens = n_segments = 0
    rmax, rmin = -math.inf, math.inf
    top = None
    eps = cfg["clip_eps"]
    for k in bins[rank]:
        for r in trajectories[k]:
            loss, pg, kl, ratio = segment_objective(model, r, cache_dir, cfg, len(group))
            loss.backward()  # frees this segment's graph before starting the next
            loss_sum += loss.item()
            pg_sum += pg.item()
            kl_sum += kl.sum().item()
            ratio_sum += ratio.sum().item()
            n_clipped += ((ratio < 1 - eps) | (ratio > 1 + eps)).sum().item()
            rmax = max(rmax, ratio.max().item())
            rmin = min(rmin, ratio.min().item())
            val, i = kl.max(0)
            pos = segment_position(r["spans"], int(i.item()))
            # Negative value allows deterministic tie-breaking by segment id / position.
            candidate = (-val.item(), r["id"], pos, r["token_ids"][pos])
            top = min(top, candidate) if top is not None else candidate
            n_tokens += kl.numel()
            n_segments += 1

    if world > 1:
        for p in trainable:
            if p.grad is None:  # empty rank in a short final group
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
    norm = torch.nn.utils.clip_grad_norm_(trainable, cfg["max_grad_norm"], error_if_nonfinite=True)
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    sums = torch.tensor([loss_sum, pg_sum, kl_sum, ratio_sum, n_clipped, n_tokens, n_segments],
                        device=device, dtype=torch.float64)
    maxima = torch.tensor([rmax, -rmin, time.monotonic() - t0], device=device, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(sums)
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        tops = [None] * world
        dist.all_gather_object(tops, top)
        top = min(t for t in tops if t is not None)
    loss_sum, pg_sum, kl_sum, ratio_sum, n_clipped, n_tokens, n_segments = sums.tolist()
    rmax, neg_rmin, wall_s = maxima.tolist()
    assert n_tokens == sum(rank_loss_tokens)
    return dict(loss=loss_sum, pg_loss=pg_sum, kl=kl_sum/n_tokens, clip_frac=n_clipped/n_tokens,
                ratio_mean=ratio_sum/n_tokens, ratio_max=rmax, ratio_min=-neg_rmin, grad_norm=norm.item(),
                lr=optimizer.param_groups[0]["lr"], n_seq=len(group), n_traj=len(group),
                n_segments=int(n_segments), n_tokens=int(n_tokens), rank_tokens=rank_tokens,
                rank_loss_tokens=rank_loss_tokens,
                tokens_per_s=sum(rank_tokens)/wall_s, kl_max=-top[0], kl_max_row=top[1],
                kl_max_pos=top[2], kl_max_token_id=top[3],
                group_sha1=hashlib.sha1("\n".join(group).encode()).hexdigest()[:12])


def run_steps(model, optimizer, trajectories, cache_dir, cfg, out, after_step=None):
    rank, world = rank_world()
    names, trainable = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    order = sorted(trajectories)
    # A live source can change content or group advantages under unchanged trajectory IDs.
    # Bind the optimizer state to the actual rows and their shuffle / accumulation schedule.
    identity = [[k, r["id"], r["content_sha1"], r["advantage"]] for k in order for r in trajectories[k]]
    replay_sha1 = hashlib.sha1(json.dumps([cfg["seed"], cfg["accum"], identity]).encode()).hexdigest()
    done = load_checkpoint(out, model, names, optimizer)
    if done:
        assert done["last_metrics"]["replay_sha1"] == replay_sha1, "resume data, seed or accum changed"
    resume = done["step"] if done else 0
    total = done["total_tokens"] if done else 0
    elapsed0 = done["elapsed_s"] if done else 0.0
    metrics = done["last_metrics"] if done else None
    del done
    if rank == 0:
        trim_metrics(out, resume)
    if world > 1:
        dist.barrier()
    model.train()
    rng = random.Random(cfg["seed"])
    step, t0 = 0, time.monotonic()
    planned = cfg["epochs"] * math.ceil(len(order) / cfg["accum"])
    target = min(cfg.get("max_steps", planned), planned)
    assert 0 <= resume <= target and target > 0, (resume, target)
    write_state(out, "train", step=resume, total_steps=target)
    for epoch in range(1, cfg["epochs"] + 1):
        rng.shuffle(order)  # same evolving list and RNG as A, including skipped epochs
        for offset in range(0, len(order), cfg["accum"]):
            step += 1
            if step <= resume:
                continue
            if step > target:
                break
            group = order[offset:offset + cfg["accum"]]
            metrics = train_step(model, optimizer, trainable, trajectories, group, cache_dir, cfg)
            total += metrics["n_tokens"]
            elapsed = elapsed0 + time.monotonic() - t0
            metrics.update(step=step, epoch=epoch, elapsed_s=elapsed, replay_sha1=replay_sha1)
            if rank == 0:
                line = json.dumps(metrics, allow_nan=False)
                with (out / "metrics.jsonl").open("a", encoding="utf-8") as log:
                    log.write(line + "\n")
                print(line, flush=True)
                write_state(out, "train", step=step, total_steps=target)
                if after_step:
                    after_step(step)
                epoch_end = offset + len(group) == len(order)
                if epoch_end:
                    model.save_pretrained(out / f"adapter-epoch{epoch}", safe_serialization=True)
                if step % 2 == 0 or epoch_end or step == target:
                    save_checkpoint(out, model, names, optimizer, step, total, metrics, elapsed)
        if step >= target:
            break
    return dict(steps=metrics["step"], total_tokens=total, planned_steps=planned,
                resumed_from_step=resume, train_loop_elapsed_s=elapsed0 + time.monotonic() - t0,
                final_metrics=metrics)


def train(config_path):
    root = config_path.resolve().parents[2]
    cfg = json.loads(config_path.read_text())
    cfg.setdefault("chunk", 1024)
    assert min(cfg["accum"], cfg["epochs"], cfg["temperature"], cfg["chunk"]) > 0
    out = root / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    rank, world = rank_world()
    write_state(out, "load")
    try:
        trajectories = load_trajectories(root / cfg["data"], cfg.get("limit_trajectories"))
        torch.manual_seed(cfg["seed"])
        base_dir = root / cfg["model_path"]
        base, attention = load_base(base_dir)
        model = with_lora(base, cfg["lora_r"], cfg["lora_alpha"])
        params = [p for p in model.parameters() if p.requires_grad]
        if world > 1:
            with torch.no_grad():
                for p in params:
                    dist.broadcast(p, src=0)
        cache_dir = root / cfg["base_cache_dir"] if "base_cache_dir" in cfg else out / "base_logprobs"
        write_state(out, "base_logprobs")
        cache_base_logprobs(model, trajectories, cache_dir, cfg)
        optimizer = torch.optim.AdamW(params, lr=cfg["lr"], betas=tuple(cfg["betas"]), eps=1e-8, weight_decay=0)
        summary = run_steps(model, optimizer, trajectories, cache_dir, cfg, out)
        if rank == 0:
            merge = "max_steps" not in cfg
            if merge:
                write_state(out, "merge", step=summary["steps"])
                save_merged(model, base_dir, out / "merged")
            atomic_json(out / "train-summary.json", dict(
                **summary, hyperparameters=cfg, attn_implementation=attention, world_size=world,
                n_trajectories=len(trajectories), n_segments=sum(map(len, trajectories.values())), merged=merge))
            write_state(out, "done", state="succeeded", step=summary["steps"], total_steps=summary["steps"])
        if world > 1:
            dist.barrier()
    except BaseException as exc:
        write_state(out, "failed", state="failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        # A rank with a short shard can wait for a long trajectory or for cache construction.
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
    try:
        train(Path(sys.argv[1]))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
