"""Build trajectory-GRPO segments from a snapshot of completed trial markers."""

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiment.json").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
from scratch_eval import task_lists


def content_sha1(token_ids, spans):
    payload = json.dumps([token_ids, spans], separators=(",", ":")).encode("ascii")
    return hashlib.sha1(payload).hexdigest()


def read_calls(trial_dir):
    dirs = [p for p in trial_dir.glob("attempts/*/agent/probe-calls") if p.is_dir()]
    assert len(dirs) == 1, (trial_dir, dirs)
    paths = sorted(dirs[0].glob("call-*.json"))
    assert paths, dirs[0]
    for path in paths:
        resp = json.loads(path.read_bytes())["response"]
        choice, = resp["choices"]
        prompt, comp = resp["prompt_token_ids"], choice["token_ids"]
        assert prompt and comp, path
        yield prompt, comp, choice["finish_reason"]


BREAK_TYPES = ("first_2000", "previous_prompt", "previous_completion")


def segment_calls(calls):
    """Keep raw chain ordinals, with empty pairs for chains that have no loss spans."""
    segments, chain = [], []
    breaks = Counter(dict.fromkeys(BREAK_TYPES, 0))
    n_calls = n_length = excluded_length_tokens = n_loss = 0

    def finish():
        kept = [(prompt, comp) for prompt, comp, reason in chain if reason != "length"]
        chain.clear()
        if not kept:
            segments.append(([], []))
            return
        # This real prompt includes any truncated actions before the last retained call.
        # Ending here also removes trailing masked calls and the observations leading to them.
        last_prompt, last_comp = kept[-1]
        ids = last_prompt + last_comp
        spans = []
        for prompt, comp in kept:
            start, end = len(prompt), len(prompt) + len(comp)
            assert 0 < start < end and (not spans or spans[-1][1] <= start)
            assert ids[:start] == prompt and ids[start:end] == comp
            spans.append([start, end])
        segments.append((ids, spans))

    for prompt, comp, reason in calls:
        if chain:
            prev, action, _ = chain[-1]
            full = prev + action
            if prompt[:len(full)] != full:
                common = next((i for i, (a, b) in enumerate(zip(full, prompt)) if a != b),
                              min(len(full), len(prompt)))
                kind = "first_2000" if common < 2000 else (
                    "previous_prompt" if common < len(prev) else "previous_completion")
                breaks[kind] += 1
                finish()
        chain.append((prompt, comp, reason))
        n_calls += 1
        if reason == "length":
            n_length += 1
            excluded_length_tokens += len(comp)
        else:
            n_loss += len(comp)
    assert chain, "trajectory has no recorded model calls"
    finish()
    assert len(segments) == 1 + sum(breaks.values())
    assert sum(len(spans) for _, spans in segments) == n_calls - n_length
    assert sum(b - a for _, spans in segments for a, b in spans) == n_loss
    return segments, n_calls, n_length, excluded_length_tokens, n_loss, breaks


def length_stats(lengths):
    if not lengths:
        return None
    xs = sorted(lengths)
    return dict(min=xs[0], median=statistics.median(xs),
                p90=xs[math.ceil(0.9 * len(xs)) - 1], max=xs[-1])


def summarize(trials):
    lengths = [n for trial in trials for n in trial["lengths"]]
    counts = ("n_pass", "n_calls", "length_calls", "excluded_length_tokens", "loss_tokens")
    return dict(n=len(trials), **{k: sum(t[k] for t in trials) for k in counts},
                n_segments=len(lengths), total_tokens=sum(lengths), segment_lengths=length_stats(lengths),
                trajectory_loss_tokens=length_stats([t["loss_tokens"] for t in trials]),
                breaks={k: sum(t["breaks"][k] for t in trials) for k in BREAK_TYPES})


def write_dataset(src_run, output):
    """Summarize source calls for scored/written trajectories; length_calls counts masked calls."""
    tasks = task_lists()[0]
    groups = {t: [] for t in tasks}
    paths = sorted((ROOT / "runs" / src_run / "trials").glob("*.json"))
    assert paths, src_run
    seen = set()
    for path in paths:
        marker = json.loads(path.read_bytes())
        if marker["task"] in groups:
            assert marker["id"] not in seen, marker["id"]
            seen.add(marker["id"])
            groups[marker["task"]].append(marker)

    per_task, all_trials, written_trials = {}, [], []
    for task, group in groups.items():
        scored = [m for m in group if m["reward"] is not None]
        rewards = [float(m["reward"] == 1.0) for m in scored]
        # The verifier scores the whole trajectory, even if it has no trainable action.
        mixed = len(set(rewards)) == 2
        if mixed:
            mean, std = statistics.mean(rewards), statistics.pstdev(rewards)
        task_trials = []
        for m, reward in zip(scored, rewards):
            segments, n_calls, n_length, excluded, n_loss, breaks = segment_calls(read_calls(ROOT / m["trial_dir"]))
            trial = dict(n_pass=int(reward), n_calls=n_calls, length_calls=n_length,
                         excluded_length_tokens=excluded, loss_tokens=n_loss, breaks=breaks,
                         lengths=[len(ids) for ids, spans in segments if spans])
            task_trials.append(trial)
            if not mixed or n_loss == 0:
                continue
            written_trials.append(trial)
            for i, (ids, spans) in enumerate(segments):
                if not spans:
                    continue
                assert spans[-1][1] == len(ids)
                row = dict(id=f"{m['id']}--seg{i:03d}", trajectory=m["id"], task=task,
                           reward=reward, advantage=(reward - mean) / (std + 1e-4),
                           token_ids=ids, spans=spans, n_traj_completion_tokens=n_loss,
                           content_sha1=content_sha1(ids, spans))
                output.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        all_trials.extend(task_trials)
        n_written = sum(t["loss_tokens"] > 0 for t in task_trials) if mixed else 0
        per_task[task] = dict(**summarize(task_trials), n_markers=len(group), used=n_written > 0,
                              n_written=n_written, dropped_null=len(group) - len(scored),
                              dropped_constant=0 if mixed else len(scored),
                              dropped_no_loss=len(scored) - n_written if mixed else 0)

    stats = list(per_task.values())
    return dict(src_run=src_run, tasks=per_task, n_tasks_used=sum(s["used"] for s in stats),
                dropped_null=sum(s["dropped_null"] for s in stats),
                dropped_constant=sum(s["dropped_constant"] for s in stats),
                dropped_no_loss=sum(s["dropped_no_loss"] for s in stats),
                scored=summarize(all_trials), written=summarize(written_trials))


def build(src_run, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "train.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as output:
        summary = write_dataset(src_run, output)
    tmp.replace(out_dir / "train.jsonl")
    tmp = out_dir / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out_dir / "summary.json")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src_run", help="run ID under runs/")
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.src_run, args.out_dir)["written"]))
