"""Readable view of a trajectory-GRPO segment file (scripts/trajgrpo/traj_grpo_data.py) for the experiment board.

Decodes token_ids with the base model's byte-level BPE (keyturn_grpo_view.load_decoder) and splits ChatML into messages.
A leading note gives the segment id, outcome, advantage and the loss spans. Same rows, same order.
usage: python3 scripts/trajgrpo_view.py runs/<run>/data/train.jsonl   -> writes <dir>/train.view.jsonl
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keyturn_grpo_view import SEG, load_decoder  # noqa: E402


def main(path):
    path = Path(path)
    decode = load_decoder()
    dst = path.with_name("train.view.jsonl")
    tmp = dst.with_suffix(".jsonl.tmp")
    n = 0
    with open(path) as f, open(tmp, "w") as g:
        for line in f:
            row = json.loads(line)
            msgs = [{"role": r, "content": c} for r, c in SEG.findall(decode(row["token_ids"]))]
            loss = sum(b - a for a, b in row["spans"])
            note = (f"[轨迹级 GRPO segment {row['id']}] task={row['task']} reward={row['reward']} "
                    f"advantage={row['advantage']:.3f} loss_spans={len(row['spans'])} loss_tokens={loss} "
                    f"traj_loss_tokens={row['n_traj_completion_tokens']} tokens={len(row['token_ids'])}")
            msgs.insert(0, {"role": "system", "content": note})
            g.write(json.dumps({"id": row["id"], "task": row["task"], "trial_name": row["trajectory"],
                                "reward": row["reward"], "advantage": row["advantage"],
                                "tokens": len(row["token_ids"]), "loss_tokens": loss, "messages": msgs},
                               ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, dst)
    print(dst, n)


if __name__ == "__main__":
    main(sys.argv[1])
