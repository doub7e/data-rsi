"""Readable view of a GRPO token-id training file for the experiment board.

Decodes prompt_token_ids / completion_token_ids with the base model's byte-level
BPE vocab (no tokenizer library needed), splits the ChatML prompt into messages,
and appends the completion as the final assistant message. Same rows, same order.

usage: python3 scripts/keyturn_grpo_view.py runs/keyturn-grpo-a/data/train.jsonl
writes <dir>/train.view.jsonl
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "assets/hub/models--open-thoughts--OpenThinkerAgent-8B-ColdStartSFTForRL/snapshots/5f497cf74a99f67265ef41a4a91698b3e505c660"


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def load_decoder():
    vocab = json.load(open(SNAP / "vocab.json"))
    id2tok = {i: t for t, i in vocab.items()}
    special = {}
    tok = json.load(open(SNAP / "tokenizer.json"))
    for a in tok.get("added_tokens", []):
        special[a["id"]] = a["content"]
    byte_of = bytes_to_unicode()

    def decode(ids):
        out, buf = [], bytearray()
        for i in ids:
            if i in special:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf = bytearray()
                out.append(special[i])
            else:
                buf.extend(byte_of[ch] for ch in id2tok[i])
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)

    return decode


SEG = re.compile(r"<\|im_start\|>(\w+)\n(.*?)(?:<\|im_end\|>\n?|$)", re.S)


def main(path):
    path = Path(path)
    decode = load_decoder()
    dst = path.with_name("train.view.jsonl")
    tmp = dst.with_suffix(".jsonl.tmp")
    n = 0
    with open(path) as f, open(tmp, "w") as g:
        for line in f:
            row = json.loads(line)
            prompt = decode(row["prompt_token_ids"])
            msgs = [{"role": r, "content": c} for r, c in SEG.findall(prompt)]
            if msgs and msgs[-1]["role"] == "assistant" and not msgs[-1]["content"]:
                msgs.pop()  # generation prompt "<|im_start|>assistant\n"; the completion follows
            comp = decode(row["completion_token_ids"])
            note = f"[GRPO 候选 {row['id']}] reward={row['reward']} advantage={row['advantage']:.3f}"
            if "outcome" in row:
                note += f" outcome={row['outcome']}"
            msgs.append({"role": "assistant", "content": note + "\n\n" + comp})
            view = {"id": row["id"], "task": row["context"], "trial_name": row["id"], "reward": row["reward"],
                    "advantage": row["advantage"], "prompt_tokens": len(row["prompt_token_ids"]),
                    "completion_tokens": len(row["completion_token_ids"]), "messages": msgs}
            if "outcome" in row:
                view["outcome"] = row["outcome"]
            g.write(json.dumps(view, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, dst)
    print(dst, n)


if __name__ == "__main__":
    main(sys.argv[1])
