"""CPU correctness tests using the same tiny eager Qwen3 configuration as A."""

import json
import math
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import Qwen3Config, Qwen3ForCausalLM

import traj_grpo as trainer
import traj_grpo_data as data
from keyturn_grpo import completion_logprobs, with_lora

CFG = dict(temperature=0.6, chunk=2, clip_eps=0.2, kl_beta=0.01, max_grad_norm=1.0,
           epochs=3, accum=2, lr=5e-5, betas=[0.9, 0.99], seed=37, lora_r=4, lora_alpha=8)


def base():
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=53, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, attention_dropout=0.0,
        attn_implementation="eager"))


def fresh():
    torch.manual_seed(7)
    model = with_lora(base(), 4, 8)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=CFG["lr"], betas=tuple(CFG["betas"]), weight_decay=0)
    return model, params, optimizer


def weights(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def row(k, i, ids, spans, denom, adv):
    return dict(id=f"{k}--seg{i:03d}", trajectory=k, task="fixture", reward=float(adv > 0),
                advantage=adv, token_ids=ids, spans=spans, n_traj_completion_tokens=denom,
                content_sha1=data.content_sha1(ids, spans))


def fixture():
    return {"a": [row("a", 0, [1, 4, 5, 11, 2], [[1, 2], [3, 5]], 5, 1.2),
                  row("a", 1, [1, 7, 39, 8, 9, 2], [[4, 6]], 5, 1.2)],
            "b": [row("b", 0, [1, 3, 7, 2], [[3, 4]], 1, -0.8)],
            "c": [row("c", 0, [1, 14, 7, 9, 4, 10, 6, 2], [[2, 5], [6, 8]], 5, -0.8)]}


def distributed_worker(rank, tmp, port):
    torch.set_num_threads(1)
    tmp = Path(tmp)
    store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=timedelta(seconds=60))
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        model, params, opt = fresh()
        traj = fixture()
        cache = tmp / "distributed-cache"
        trainer.cache_base_logprobs(model, traj, cache, CFG)
        for rows in traj.values():
            for r in rows:
                np.testing.assert_array_equal(np.load(cache / (r["content_sha1"] + ".npy")),
                                              np.load(tmp / "single-cache" / (r["content_sha1"] + ".npy")))
        model.train()
        for step, group in enumerate([list(traj), ["a"]], 1):
            m = trainer.train_step(model, opt, params, traj, group, cache, CFG)
            expected, metrics = torch.load(tmp / f"single-{step}.pt", weights_only=True)
            torch.testing.assert_close(weights(model), expected, rtol=0, atol=1e-6)
            for k in ("loss", "pg_loss", "kl", "grad_norm", "ratio_mean", "ratio_min", "ratio_max", "clip_frac"):
                assert math.isclose(m[k], metrics[k], rel_tol=1e-5, abs_tol=1e-6), (rank, k, m[k], metrics[k])
            for k in ("group_sha1", "n_tokens", "n_traj", "n_segments"):
                assert m[k] == metrics[k], k
            assert sum(m["rank_tokens"]) == sum(metrics["rank_tokens"]) and m["tokens_per_s"] > 0
            assert (min(m["rank_tokens"]) == 0) == (len(group) == 1)
            # Within a distributed run both ranks must be bit-identical after AdamW.
            for p in params:
                other = p.detach().clone()
                dist.broadcast(other, src=0)
                assert torch.equal(p, other)

        # A fresh model/AdamW on each rank must load the same rank-0 checkpoint.
        out = tmp / "two-rank-loop"
        cfg = dict(CFG, epochs=1)
        for run_cfg in (dict(cfg, max_steps=1), cfg):
            model, _, opt = fresh()
            result = trainer.run_steps(model, opt, traj, cache, run_cfg, out)
            dist.barrier()
        assert (result["resumed_from_step"], result["steps"]) == (1, 2)
        ref = torch.load(tmp / "single-loop/ckpt.pt", weights_only=True)
        torch.testing.assert_close(weights(model), ref["weights"], rtol=0, atol=1e-6)
        def groups(path):
            return [(m["step"], m["group_sha1"]) for m in
                    map(json.loads, (path / "metrics.jsonl").read_text().splitlines())]
        assert groups(out) == groups(tmp / "single-loop")
    finally:
        dist.destroy_process_group()


class TrajectoryGRPOTest(unittest.TestCase):
    def test_segments_reproduce_retained_calls_across_breaks(self):
        long = [5] * 2010
        calls = [([1, 3], [8, 9], "stop"), ([1, 3, 8, 9, 7], [19, 2], "stop"),
                 (long + [7, 8], [9], "stop"), (long + [6], [17, 18, 19], "length"),
                 (long + [6, 17, 22], [44], "stop")]
        segments, nc, nl, excluded, nt, breaks = data.segment_calls(calls)
        self.assertEqual([len(spans) for _, spans in segments], [2, 1, 0, 1])
        self.assertEqual((nc, nl, excluded, nt), (5, 1, 3, 6))
        self.assertEqual(breaks, dict(first_2000=1, previous_prompt=1, previous_completion=1))
        observed = [(ids[:a], ids[a:b]) for ids, spans in segments for a, b in spans]
        self.assertEqual(observed, [(p, c) for p, c, reason in calls if reason != "length"])

    def test_mask_interior_actions_and_trim_multiple_trailing_calls(self):
        calls, prompt = [], [1]
        for comp, reason in [([9, 8], "length"), ([10], "stop"), ([11, 12, 13], "length"),
                             ([14, 15], "stop"), ([16, 17], "length"), ([18], "length")]:
            calls.append((prompt, comp, reason))
            prompt = prompt + comp + [3]
        segments, nc, nl, excluded, nt, breaks = data.segment_calls(calls)
        (ids, spans), = segments
        self.assertEqual((nc, nl, excluded, nt, sum(breaks.values())), (6, 4, 8, 3, 0))
        self.assertEqual(ids, calls[3][0] + calls[3][1])
        self.assertEqual(spans[-1][1], len(ids))
        self.assertEqual([(ids[:a], ids[a:b]) for a, b in spans],
                         [(p, c) for p, c, reason in calls if reason == "stop"])
        for p, c, reason in calls:
            if reason == "length":
                self.assertTrue(all(b <= len(p) or len(p) + len(c) <= a for a, b in spans))

    def test_builder_reward_filter_and_cache_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            markers = root / "runs" / "source" / "trials"
            markers.mkdir(parents=True)
            for i, (task, reward) in enumerate([("t", 1.0), ("t", 0.667), ("t", None),
                                                 ("constant", 1.0), ("heldout", 0.0), ("t", 0.0),
                                                 ("one-sided", 1.0), ("one-sided", 0.0)]):
                trial = f"trial{i}"
                (markers / f"{trial}.json").write_text(json.dumps(dict(
                    id=trial, task=task, reward=reward, repeat=i, trial_dir=trial)))
                if reward is None or task == "heldout":
                    continue
                calls = root / trial / "attempts/0/agent/probe-calls"
                calls.mkdir(parents=True)
                actions = [([1, 3], [5 + i], "length" if i in (5, 7) else "stop")]
                if i == 0:
                    actions.insert(0, ([9], [7, 8], "length"))  # empty seg000 before a retained seg001
                for j, (prompt, comp, reason) in enumerate(actions):
                    (calls / f"call-{j:05d}.json").write_text(json.dumps(dict(request={"messages": []}, response=dict(
                        prompt_token_ids=prompt, choices=[dict(token_ids=comp, finish_reason=reason)]))))
            tasks = ["t", "constant", "one-sided"]
            with patch.object(data, "ROOT", root), patch.object(data, "task_lists", return_value=(tasks,)):
                s = data.build("source", root / "data")
            self.assertEqual(json.loads((root / "data/summary.json").read_text()), s)
            self.assertEqual((s["dropped_null"], s["dropped_constant"], s["dropped_no_loss"]), (1, 1, 2))
            for scope, expected in [("scored", (6, 3, 4)), ("written", (3, 1, 2))]:
                self.assertEqual(tuple(s[scope][k] for k in ("n", "length_calls", "excluded_length_tokens")), expected)
            groups = trainer.load_trajectories(root / "data/train.jsonl")
            self.assertEqual(list(groups), ["trial0", "trial1", "trial6"])
            self.assertEqual(groups["trial0"][0]["id"], "trial0--seg001")
            # The only failure in this group has zero loss tokens but supplies a valid verifier result.
            self.assertAlmostEqual(groups["trial6"][0]["advantage"], 0.5 / 0.5001)
            self.assertEqual(list(trainer.load_trajectories(root / "data/train.jsonl", 1)), ["trial0"])
            for i in (0, 1):
                r, = groups[f"trial{i}"]
                self.assertEqual(r["reward"], 1.0 - i)
                self.assertAlmostEqual(r["advantage"], (r["reward"] - 1/3) / (math.sqrt(2)/3 + 1e-4))
                self.assertNotEqual(r["content_sha1"], data.content_sha1(r["token_ids"], [[1, 3]]))
            extra = root / "trial0/attempts/1/agent/probe-calls"
            extra.mkdir(parents=True)
            with self.assertRaises(AssertionError):
                list(data.read_calls(root / "trial0"))

    @torch.no_grad()
    def test_span_scores_against_separate_calls(self):
        model, _, _ = fresh()
        model.eval()
        calls = [([1], [11, 12], "stop"), ([1, 11, 12, 6], [3, 6], "length"),
                 ([1, 11, 12, 6, 3, 6, 8], [4, 2], "stop"), ([1, 15], [5, 5, 2], "stop")]
        segments, *_ = data.segment_calls(calls)
        expect = torch.cat([completion_logprobs(model, p, c, 0.6, 2) for p, c, reason in calls if reason != "length"])
        for chunk in (1, 4, 16):
            actual = torch.cat([trainer.span_logprobs(model, ids, spans, 0.6, chunk) for ids, spans in segments])
            torch.testing.assert_close(actual, expect, rtol=0, atol=1e-5)

    def test_split_preserves_trajectory_loss_and_gradients(self):
        model, params, _ = fresh()
        ids = [1, 3, 4, 5, 7, 8, 2, 6, 3]
        full = [row("a", 0, ids, [[2, 3], [5, 9]], 5, -0.75)]
        split = [row("a", 0, ids[:3], [[2, 3]], 5, -0.75), row("a", 1, ids, [[5, 9]], 5, -0.75)]
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            trainer.cache_base_logprobs(model, {"full": full, "split": split}, cache, CFG)
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if "lora_B" in name:
                        p.normal_(std=0.015)
            model.train()
            # Independent reference: separately scored calls, one token mean across both calls.
            live, old = [], []
            for r in split:
                a, b = r["spans"][0]
                p, c = r["token_ids"][:a], r["token_ids"][a:b]
                live.append(completion_logprobs(model, p, c, 0.6, 2))
                with model.disable_adapter(), torch.no_grad():
                    old.append(completion_logprobs(model, p, c, 0.6, 2))
            oracle, _, kl, _ = trainer.grpo_loss(torch.cat(live), torch.cat(old), -0.75, 0.2, 0.01)
            self.assertGreater(kl.max().item(), 0)
            oracle.backward()
            expected = [p.grad.clone() for p in params]
            for rows in (full, split):
                model.zero_grad(set_to_none=True)
                total = 0
                for r in rows:
                    loss, *_ = trainer.segment_objective(model, r, cache, CFG, 1)
                    loss.backward()
                    total += loss.item()
                self.assertAlmostEqual(oracle.item(), total, places=6)
                for p, g in zip(params, expected):
                    torch.testing.assert_close(p.grad, g, rtol=0, atol=1e-6)

    def test_cache_reuse_and_replacement(self):
        model, _, _ = fresh()
        rows = fixture()
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            trainer.cache_base_logprobs(model, rows, cache, CFG)
            with patch.object(trainer, "span_logprobs", side_effect=AssertionError("unexpected cache miss")):
                trainer.cache_base_logprobs(model, rows, cache, CFG)
            r = rows["a"][0]
            path = cache / (r["content_sha1"] + ".npy")
            np.save(path, np.zeros(2))
            trainer.cache_base_logprobs(model, rows, cache, CFG)
            self.assertEqual(np.load(path).shape, (3,))
            changed = row("a", 0, [1, 4, 6, 11, 2], r["spans"], 5, 1.2)
            trainer.cache_base_logprobs(model, {"a": [changed]}, cache, CFG)
            self.assertNotEqual(r["content_sha1"], changed["content_sha1"])
            self.assertTrue((cache / (changed["content_sha1"] + ".npy")).is_file())

    def test_two_gloo_ranks_match_single_rank(self):
        trajectories = fixture()
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            model, params, opt = fresh()
            cache = tmp / "single-cache"
            trainer.cache_base_logprobs(model, trajectories, cache, CFG)
            model.train()
            for step, group in enumerate([list(trajectories), ["a"]], 1):
                metrics = trainer.train_step(model, opt, params, trajectories, group, cache, CFG)
                if step == 1:
                    self.assertAlmostEqual(metrics["loss"], -(1.2 - 0.8 - 0.8) / 3, places=6)
                    self.assertEqual((metrics["n_traj"], metrics["n_segments"], metrics["n_tokens"]), (3, 4, 11))
                r, = [r for rows in trajectories.values() for r in rows if r["id"] == metrics["kl_max_row"]]
                pos = metrics["kl_max_pos"]
                self.assertTrue(any(a <= pos < b for a, b in r["spans"]))
                self.assertEqual(metrics["kl_max_token_id"], r["token_ids"][pos])
                torch.save((weights(model), metrics), tmp / f"single-{step}.pt")
            (tmp / "single-loop").mkdir()
            (tmp / "two-rank-loop").mkdir()
            model, _, opt = fresh()
            trainer.run_steps(model, opt, trajectories, cache, dict(CFG, epochs=1), tmp / "single-loop")
            # An ephemeral loopback port avoids file locks on the shared project filesystem.
            store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
            mp.spawn(distributed_worker, args=(d, store.port), nprocs=2)

    def test_resume_replays_order_weights_optimizer_and_metrics(self):
        trajectories = fixture()
        cfg = dict(CFG, epochs=2, accum=1)  # ckpt 2 is inside epoch 1

        class Preempted(Exception):
            pass

        def stop(step):
            if step == 3:
                raise Preempted

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            straight, resumed, cache = tmp / "straight", tmp / "resumed", tmp / "cache"
            straight.mkdir()
            resumed.mkdir()
            model, _, opt = fresh()
            trainer.cache_base_logprobs(model, trajectories, cache, cfg)
            ref = trainer.run_steps(model, opt, trajectories, cache, cfg, straight)
            ref_weights, ref_opt = weights(model), opt.state_dict()
            model, _, opt = fresh()
            with self.assertRaises(Preempted):
                trainer.run_steps(model, opt, trajectories, cache, cfg, resumed, stop)
            with (resumed / "metrics.jsonl").open("a") as f:
                f.write('{"step":')
            model, _, opt = fresh()
            got = trainer.run_steps(model, opt, trajectories, cache, cfg, resumed)
            self.assertEqual((got["resumed_from_step"], got["steps"], ref["steps"]), (2, 6, 6))
            self.assertEqual(ref["total_tokens"], got["total_tokens"])
            torch.testing.assert_close(weights(model), ref_weights, atol=0, rtol=0)
            torch.testing.assert_close(opt.state_dict(), ref_opt, atol=0, rtol=0)
            def order(path):
                return [(r["step"], r["group_sha1"], r["n_tokens"]) for r in
                        map(json.loads, (path / "metrics.jsonl").read_text().splitlines())]
            self.assertEqual(order(straight), order(resumed))
            self.assertEqual([s for s, _, _ in order(resumed)], list(range(1, 7)))
            self.assertEqual(len((resumed / "metrics-recomputed-after-resume.jsonl").read_text().splitlines()), 2)
            for epoch in range(1, cfg["epochs"] + 1):
                self.assertTrue((resumed / f"adapter-epoch{epoch}/adapter_model.safetensors").is_file())
            # Same ID, different source content: these scores/weights cannot replay this run.
            trajectories["b"][0] = row("b", 0, [1, 3, 8, 2], [[3, 4]], 1, -0.8)
            with self.assertRaisesRegex(AssertionError, "resume data"):
                trainer.run_steps(model, opt, trajectories, cache, cfg, resumed)

    def test_max_steps_summary_and_merge(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config = root / "runs/toy/train-config.json"
            config.parent.mkdir(parents=True)
            (root / "model").mkdir()
            (root / "data.jsonl").write_text("".join(json.dumps(r) + "\n"
                for rows in reversed(list(fixture().values())) for r in rows))
            cfg = dict(CFG, data="data.jsonl", out="smoke", model_path="model", base_cache_dir="shared",
                       max_steps=1, limit_trajectories=2, accum=1, epochs=1)
            with patch.object(trainer, "load_base", side_effect=lambda _: (base(), "eager")):
                config.write_text(json.dumps(cfg))
                trainer.train(config)
                s = json.loads((root / "smoke/train-summary.json").read_text())
                self.assertEqual((s["steps"], s["planned_steps"], s["n_trajectories"], s["merged"]), (1, 2, 2, False))
                self.assertFalse((root / "smoke/merged").exists())
                self.assertEqual(torch.load(root / "smoke/ckpt.pt", weights_only=True)["step"], 1)
                cfg.pop("max_steps")
                cfg.pop("limit_trajectories")
                cfg.update(out="full", accum=2)
                config.write_text(json.dumps(cfg))
                trainer.train(config)
                s = json.loads((root / "full/train-summary.json").read_text())
                self.assertEqual((s["steps"], s["n_trajectories"], s["merged"]), (2, 3, True))
                self.assertTrue((root / "full/merged/config.json").is_file())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
