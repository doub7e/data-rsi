"""Single-GPU offline GRPO on the supplied key-turn completion token IDs."""

import hashlib
import json
import math
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM


def atomic_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_base(path):
    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func  # noqa: F401

        attention = "flash_attention_2"
    except (ImportError, OSError) as exc:
        print(f"FlashAttention 2 import failed ({exc}). Falling back to sdpa.", flush=True)
        attention = "sdpa"
    kwargs = dict(dtype=torch.bfloat16, local_files_only=True)
    try:
        base = AutoModelForCausalLM.from_pretrained(path, attn_implementation=attention, **kwargs)
    except ImportError as exc:
        if attention != "flash_attention_2":
            raise
        print(f"Transformers FlashAttention 2 import failed ({exc}). Falling back to sdpa.", flush=True)
        attention = "sdpa"
        base = AutoModelForCausalLM.from_pretrained(path, attn_implementation=attention, **kwargs)
    print(f"attn_implementation={attention}", flush=True)
    return base.to("cuda"), attention


def with_lora(base, r, alpha):
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=r, lora_alpha=alpha, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    return model


def completion_logprobs(model, prompt, completion, temperature, chunk):
    """Return one fp32 log probability per completion token, including its stop token."""
    lm = model.get_base_model()  # The Qwen3ForCausalLM containing the injected LoRA layers.
    ids = torch.tensor(prompt + completion, dtype=torch.long, device=lm.device).unsqueeze(0)
    hidden = lm.model(input_ids=ids, use_cache=False).last_hidden_state
    # Qwen3Model already applied its final norm. Position P-1 predicts completion[0].
    predictors = hidden[0, len(prompt) - 1 : -1]
    targets = ids[0, len(prompt) :]

    def score_chunk(features, labels):
        logits = lm.lm_head(features).float()
        logp = (logits / temperature).log_softmax(dim=-1)
        return logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    pieces = []
    for features, labels in zip(predictors.split(chunk), targets.split(chunk)):
        if torch.is_grad_enabled():
            # Recompute the vocab-sized activations one chunk at a time in backward.
            part = checkpoint(score_chunk, features, labels, use_reentrant=False, preserve_rng_state=False)
        else:
            part = score_chunk(features, labels)
        pieces.append(part)
    return torch.cat(pieces)


@torch.no_grad()
def cache_base_logprobs(model, rows, cache_dir, cfg):
    model.eval()
    written = 0
    with model.disable_adapter():
        for index, row in enumerate(rows, 1):
            path = cache_dir / (row["id"] + ".npy")
            if not path.is_file():
                lp = completion_logprobs(model, row["prompt_token_ids"], row["completion_token_ids"],
                                         cfg["temperature"], cfg["chunk"])
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".tmp")
                with tmp.open("wb") as fp:
                    np.save(fp, lp.cpu().numpy(), allow_pickle=False)
                tmp.replace(path)
                written += 1
            if index % 25 == 0 or index == len(rows):
                print(f"base_logprobs {index}/{len(rows)}, newly written={written}", flush=True)


def grpo_loss(lp, base_lp, advantage, clip_eps, kl_beta):
    """The same frozen base distribution supplies both old and reference log probabilities."""
    if lp.shape != base_lp.shape:
        raise ValueError(f"Completion and cached logprob shapes differ: {lp.shape}, {base_lp.shape}")
    delta = lp - base_lp
    ratio = delta.exp()
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    pg = -torch.minimum(ratio * advantage, clipped * advantage)
    kl = torch.expm1(-delta) + delta
    loss = (pg + kl_beta * kl).mean()
    return loss, pg.detach(), kl.detach(), ratio.detach()


def train_step(model, optimizer, trainable, group, cache_dir, cfg):
    optimizer.zero_grad(set_to_none=True)
    loss_sum = pg_sum = kl_sum = ratio_sum = ratio_max = 0.0
    ratio_min = math.inf
    kl_top = (-1.0, None, None, None)   # largest per-token k3: value, row id, completion position, token id
    n_tokens = n_clipped = 0
    eps = cfg["clip_eps"]
    for row in group:
        lp = completion_logprobs(model, row["prompt_token_ids"], row["completion_token_ids"],
                                 cfg["temperature"], cfg["chunk"])
        base = np.load(cache_dir / (row["id"] + ".npy"), allow_pickle=False)
        base_lp = torch.from_numpy(base).to(lp.device)
        loss, pg, kl, ratio = grpo_loss(lp, base_lp, row["advantage"], eps, cfg["kl_beta"])
        (loss / len(group)).backward()
        # Objectives are sequence-averaged. Distribution diagnostics count individual tokens.
        loss_sum += loss.item()
        pg_sum += pg.mean().item()
        kl_sum += kl.sum().item()
        n_clipped += ((ratio < 1 - eps) | (ratio > 1 + eps)).sum().item()
        ratio_sum += ratio.sum().item()
        ratio_max = max(ratio_max, ratio.max().item())
        ratio_min = min(ratio_min, ratio.min().item())
        pos = int(kl.argmax().item())
        if kl[pos].item() > kl_top[0]:
            kl_top = (kl[pos].item(), row["id"], pos, int(row["completion_token_ids"][pos]))
        n_tokens += lp.numel()
    norm = torch.nn.utils.clip_grad_norm_(trainable, cfg["max_grad_norm"], error_if_nonfinite=True)
    optimizer.step()
    return {
        "loss": loss_sum / len(group), "pg_loss": pg_sum / len(group), "kl": kl_sum / n_tokens,
        "clip_frac": n_clipped / n_tokens, "ratio_mean": ratio_sum / n_tokens, "ratio_max": ratio_max,
        "grad_norm": norm.item(), "lr": optimizer.param_groups[0]["lr"],
        "n_seq": len(group), "n_tokens": n_tokens, "ratio_min": ratio_min,
        "kl_max": kl_top[0], "kl_max_row": kl_top[1], "kl_max_pos": kl_top[2], "kl_max_token_id": kl_top[3],
        "group_sha1": hashlib.sha1("\n".join(r["id"] for r in group).encode()).hexdigest()[:12],
    }


@torch.no_grad()
def save_merged(model, base_dir, destination):
    model.eval()
    merged = model.merge_and_unload()
    merged.to(dtype=torch.bfloat16)
    merged.save_pretrained(destination, safe_serialization=True, max_shard_size="5GB")
    # Preserve the new model config and shard index. Copy tokenizer / generation metadata verbatim.
    for src in base_dir.rglob("*"):
        relative = src.relative_to(base_dir)
        if relative == Path("config.json") or src.name.endswith(
            (".safetensors", ".safetensors.index.json", ".bin", ".bin.index.json")
        ):
            continue
        if src.is_file():
            dest = destination / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)


def save_checkpoint(out, model, names, optimizer, step, total_tokens, metrics, elapsed_s=0.0):
    """Atomically replace out/ckpt.pt with the trainable weights, the optimizer state and the step counter."""
    params = dict(model.named_parameters())
    blob = {"step": step, "total_tokens": total_tokens, "last_metrics": metrics, "elapsed_s": elapsed_s,
            "weights": {n: params[n].detach().cpu().clone() for n in names},
            "optimizer": optimizer.state_dict()}
    tmp = out / "ckpt.pt.tmp"
    torch.save(blob, tmp)
    tmp.replace(out / "ckpt.pt")
    print(f"checkpoint step={step}", flush=True)


def load_checkpoint(out, model, names, optimizer):
    path = out / "ckpt.pt"
    if not path.is_file():
        return None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    params = dict(model.named_parameters())
    if sorted(blob["weights"]) != sorted(names):
        raise ValueError("Checkpoint parameter names differ from the model's trainable parameters")
    with torch.no_grad():
        for n in names:
            params[n].copy_(blob["weights"][n].to(params[n].device, params[n].dtype))
    optimizer.load_state_dict(blob["optimizer"])
    print(f"resumed from checkpoint step={blob['step']}", flush=True)
    return blob


def trim_metrics(out, resume_step):
    """Keep metric lines of steps the checkpoint contains; set aside lines of steps that will be recomputed.

    A process killed while writing leaves at most one partial line at the end of the file; it is set aside too."""
    path = out / "metrics.jsonl"
    if not path.is_file():
        return
    lines = [x for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]
    keep, drop = [], []
    for i, line in enumerate(lines):
        try:
            step = json.loads(line)["step"]
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            drop.append(line)
            continue
        (keep if step <= resume_step else drop).append(line)
    steps = [json.loads(x)["step"] for x in keep]
    if steps != list(range(1, resume_step + 1)):
        print(f"WARNING: metrics.jsonl holds steps {steps[:3]}..{steps[-3:]} for checkpoint step {resume_step}", flush=True)
    if drop:
        with (out / "metrics-recomputed-after-resume.jsonl").open("a", encoding="utf-8") as fp:
            fp.write("\n".join(drop) + "\n")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(x + "\n" for x in keep), encoding="utf-8")
    tmp.replace(path)


def run_steps(model, optimizer, names, trainable, rows, cache_dir, cfg, out, state, write_state, after_step=None):
    """The training loop. Resumes from out/ckpt.pt when present; returns (last metrics, total tokens, elapsed)."""
    rows = list(rows)
    rng = random.Random(cfg["seed"])
    done = load_checkpoint(out, model, names, optimizer)
    resume_step = done["step"] if done else 0
    total_tokens = done["total_tokens"] if done else 0
    elapsed0 = done.get("elapsed_s", 0.0) if done else 0.0   # cumulative time inside this loop over all attempts
    metrics = done["last_metrics"] if done else None
    if done:
        state["resumed_from_step"] = resume_step
    trim_metrics(out, resume_step)
    state["step"] = resume_step
    every = cfg.get("ckpt_every", 2)
    t0 = time.monotonic()
    with (out / "metrics.jsonl").open("a", encoding="utf-8") as log:
        step = 0
        for epoch in range(1, cfg["epochs"] + 1):
            state["stage"] = "train"
            write_state()
            rng.shuffle(rows)            # replayed on resume, so the data order equals an uninterrupted run
            for offset in range(0, len(rows), cfg["accum"]):
                step += 1
                if step <= resume_step:
                    continue
                group = rows[offset : offset + cfg["accum"]]
                metrics = train_step(model, optimizer, trainable, group, cache_dir, cfg)
                state["step"] = step
                total_tokens += metrics["n_tokens"]
                elapsed = elapsed0 + time.monotonic() - t0
                metrics.update(step=step, epoch=epoch, elapsed_s=elapsed)
                line = json.dumps(metrics, allow_nan=False)
                log.write(line + "\n")
                log.flush()
                write_state()
                print(line, flush=True)
                if after_step:
                    after_step(step)     # tests inject an interruption here
                epoch_end = offset + cfg["accum"] >= len(rows)
                if epoch_end:
                    # Save the epoch adapter before the checkpoint that marks this step as done.
                    state["stage"] = "save_adapter"
                    write_state()
                    model.save_pretrained(out / f"adapter-epoch{epoch}", safe_serialization=True)
                if epoch_end or step % every == 0:
                    save_checkpoint(out, model, names, optimizer, step, total_tokens, metrics, elapsed)
    return metrics, total_tokens, elapsed0 + time.monotonic() - t0


def train(config_path):
    root = config_path.resolve().parents[2]  # <experiment>/runs/<id>/train-config.json
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg.setdefault("chunk", 1024)
    out = root / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    state = {"state": "running", "stage": "load", "step": 0, "total_steps": 0}

    def write_state():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(out / "state.json", state)

    write_state()
    try:
        with (root / cfg["data"]).open(encoding="utf-8") as fp:
            rows = [json.loads(line) for line in fp]
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Training data must contain rows with unique cache IDs")
        if any(not r["prompt_token_ids"] or not r["completion_token_ids"] for r in rows):
            raise ValueError("Each row needs a prompt token and a completion token for next-token scoring")
        if min(cfg["accum"], cfg["epochs"], cfg["temperature"], cfg["chunk"]) <= 0:
            raise ValueError("accum, epochs, temperature and chunk must be positive")
        state["total_steps"] = cfg["epochs"] * math.ceil(len(rows) / cfg["accum"])
        write_state()
        torch.manual_seed(cfg["seed"])
        base_dir = root / cfg["model_path"]
        base, attention = load_base(base_dir)
        model = with_lora(base, cfg["lora_r"], cfg["lora_alpha"])
        model.print_trainable_parameters()
        cache_dir = out / "base_logprobs"
        state["stage"] = "base_logprobs"
        write_state()
        cache_base_logprobs(model, rows, cache_dir, cfg)

        model.train()
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], betas=tuple(cfg["betas"]),
                                      eps=1e-8, weight_decay=0.0)
        metrics, total_tokens, train_elapsed = run_steps(model, optimizer, names, trainable, rows, cache_dir, cfg,
                                                         out, state, write_state)
        state["stage"] = "merge"
        write_state()
        save_merged(model, base_dir, out / "merged")
        atomic_json(out / "train-summary.json", {
            "hyperparameters": cfg, "attn_implementation": attention, "n_rows": len(rows),
            "steps": state["step"], "total_tokens": total_tokens, "train_loop_elapsed_s": train_elapsed,
            "this_attempt_elapsed_s": time.monotonic() - start, "resumed_from_step": state.get("resumed_from_step"),
            "final_metrics": metrics,
        })
        state.update(state="succeeded", stage="done")
        write_state()
    except BaseException as exc:
        state.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        write_state()
        raise


if __name__ == "__main__":
    train(Path(sys.argv[1]))
