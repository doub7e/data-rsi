"""CPU tests. Run with python test_keyturn_grpo.py inside the SFT image."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from keyturn_grpo import cache_base_logprobs, completion_logprobs, grpo_loss, run_steps, train_step, with_lora


class KeyTurnGRPOTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        config = Qwen3Config(
            vocab_size=53, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
            bos_token_id=1, eos_token_id=2, pad_token_id=0, attention_dropout=0.0,
            attn_implementation="eager",
        )
        self.model = with_lora(Qwen3ForCausalLM(config), r=4, alpha=8)
        self.model.eval()

    @torch.no_grad()
    def test_chunked_scoring_and_causal_positions(self):
        for prompt, completion in [([1], [2]), ([1, 19, 4], [31, 7, 5, 8, 2])]:
            ids = torch.tensor([prompt + completion])
            logits = self.model(input_ids=ids, use_cache=False).logits[0]
            for temperature in [0.65, 1.4]:
                full = (logits.float() / temperature).log_softmax(-1)
                positions = torch.arange(len(completion)) + len(prompt) - 1
                expected = full[positions].gather(1, torch.tensor(completion)[:, None]).squeeze(1)
                for chunk in [1, 2, 16]:
                    with self.subTest(prompt=prompt, temperature=temperature, chunk=chunk):
                        lp = completion_logprobs(self.model, prompt, completion, temperature, chunk)
                        torch.testing.assert_close(lp, expected, rtol=0, atol=1e-6)

                # Independent oracle: the prefix ends immediately before the token being scored.
                for t, target in enumerate(completion):
                    prefix = torch.tensor([prompt + completion[:t]])
                    last = self.model(input_ids=prefix, use_cache=False).logits[0, -1].float()
                    torch.testing.assert_close(expected[t], (last / temperature).log_softmax(0)[target],
                                               rtol=0, atol=1e-6)

    def test_clipping_and_k3_away_from_base(self):
        ratios = torch.tensor([0.5, 1.0, 1.5])
        old = torch.full_like(ratios, -2.0)
        expected_kl = ratios.reciprocal() + ratios.log() - 1
        for advantage, expected_pg in [(2.0, [-1.0, -2.0, -2.4]), (-2.0, [1.6, 2.0, 3.0])]:
            loss, pg, kl, ratio = grpo_loss(old + ratios.log(), old, advantage, 0.2, 0.3)
            torch.testing.assert_close(ratio, ratios)
            torch.testing.assert_close(pg, torch.tensor(expected_pg))
            torch.testing.assert_close(kl, expected_kl)
            torch.testing.assert_close(loss, (torch.tensor(expected_pg) + 0.3 * expected_kl).mean())

    def test_initial_ratio_accumulation_parameter_update_and_merge(self):
        model = self.model
        rows = [
            dict(id="a", prompt_token_ids=[1, 12], completion_token_ids=[26, 2], advantage=1.5),
            dict(id="b", prompt_token_ids=[1, 17, 6], completion_token_ids=[13, 5, 5, 3, 2], advantage=-0.5),
        ]
        cfg = dict(temperature=0.7, chunk=2, clip_eps=0.2, kl_beta=0.1, accum=4, max_grad_norm=1.0)
        trainable = [p for p in model.parameters() if p.requires_grad]
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        for name, p in model.named_parameters():
            self.assertEqual(p.requires_grad, "lora_" in name, name)
            if "lora_B" in name:
                self.assertEqual(p.count_nonzero().item(), 0, name)
        optimizer = torch.optim.AdamW(trainable, lr=0.01, eps=1e-8, weight_decay=0)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            cache_base_logprobs(model, rows, cache_dir, cfg)
            model.train()
            losses = []
            for row in rows:
                old = torch.from_numpy(np.load(cache_dir / (row["id"] + ".npy")))
                self.assertEqual(old.dtype, torch.float32)
                lp = completion_logprobs(model, row["prompt_token_ids"], row["completion_token_ids"],
                                         cfg["temperature"], cfg["chunk"])
                loss, pg, kl, ratio = grpo_loss(lp, old, row["advantage"], cfg["clip_eps"], cfg["kl_beta"])
                torch.testing.assert_close(ratio, torch.ones_like(ratio), rtol=0, atol=1e-6)
                torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=1e-10)
                torch.testing.assert_close(pg, torch.full_like(pg, -row["advantage"]))
                losses.append(loss)
            # A short final group has two unequal-length sequences and configured accum=4.
            expected = torch.stack(losses).mean()
            self.assertAlmostEqual(expected.item(), -(1.5 - 0.5) / 2, places=6)
            expected.backward()
            expected_norm = torch.stack([p.grad.norm() for p in trainable]).norm().item()
            metrics = train_step(model, optimizer, trainable, rows, cache_dir, cfg)
            self.assertAlmostEqual(metrics["pg_loss"], -0.5, places=6)
            self.assertEqual((metrics["n_seq"], metrics["n_tokens"]), (2, 7))
            self.assertGreater(expected_norm, 0)
            self.assertTrue(math.isclose(metrics["grad_norm"], expected_norm, rel_tol=1e-5))

        b_changed = False
        for name, p in model.named_parameters():
            if "lora_B" in name:
                b_changed |= not torch.equal(p, before[name])
            if "lora_" not in name:
                self.assertIsNone(p.grad, name)
                self.assertTrue(torch.equal(p, before[name]), name)
        self.assertTrue(b_changed, "AdamW did not update any LoRA B matrix")
        model.eval()
        with torch.no_grad():
            ids = torch.tensor([[1, 12, 26, 2]])
            adapted = model(input_ids=ids, use_cache=False).logits
            with model.disable_adapter():
                base_logits = model(input_ids=ids, use_cache=False).logits
            self.assertFalse(torch.allclose(base_logits, adapted))
            merged = model.merge_and_unload().eval()
            actual = merged(input_ids=ids, use_cache=False).logits
            torch.testing.assert_close(actual, adapted, rtol=1e-5, atol=1e-6)

    def test_checkpoint_resume_matches_uninterrupted_training(self):
        """The real loop (run_steps), interrupted after step 3 (checkpoint at step 2) and restarted in a fresh
        model/optimizer, must equal an uninterrupted run: data order, steps, tokens, weights and AdamW state."""
        config = self.model.get_base_model().config
        rows = [dict(id=f"r{i}", prompt_token_ids=[1, 3 + i, 9], completion_token_ids=[11 + i, 5, 2][: 2 + i % 2],
                     advantage=(-1.0) ** i * (0.5 + i / 4)) for i in range(8)]
        cfg = dict(temperature=0.7, chunk=2, clip_eps=0.2, kl_beta=0.1, accum=2, max_grad_norm=1.0, epochs=2,
                   seed=5, ckpt_every=2)

        def fresh():
            torch.manual_seed(11)
            model = with_lora(Qwen3ForCausalLM(config), r=4, alpha=8)
            names = [n for n, p in model.named_parameters() if p.requires_grad]
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=0.01, betas=(0.9, 0.99), eps=1e-8, weight_decay=0)
            model.train()
            return model, names, trainable, opt

        class Preempted(Exception):
            pass

        def stop_at(k):
            def hook(step):
                if step == k:
                    raise Preempted
            return hook

        def read(out):
            return [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            model, names, trainable, opt = fresh()
            cache_base_logprobs(model, rows, cache, cfg)
            model.train()
            out1 = Path(tmp) / "straight"
            out1.mkdir()
            _, tok1, _ = run_steps(model, opt, names, trainable, rows, cache, cfg, out1, {}, lambda: None)
            w1 = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            o1 = opt.state_dict()

            out2 = Path(tmp) / "resumed"
            out2.mkdir()
            model, names, trainable, opt = fresh()
            with self.assertRaises(Preempted):
                run_steps(model, opt, names, trainable, rows, cache, cfg, out2, {}, lambda: None, stop_at(3))
            with (out2 / "metrics.jsonl").open("a") as fp:
                fp.write('{"loss": 0.1, "st')                  # killed while writing a line
            model, names, trainable, opt = fresh()              # a new pod after preemption
            state = {}
            _, tok2, _ = run_steps(model, opt, names, trainable, rows, cache, cfg, out2, state, lambda: None)
            self.assertEqual(state["resumed_from_step"], 2)
            m1, m2 = read(out1), read(out2)
            self.assertEqual([m["step"] for m in m2], list(range(1, 9)))
            self.assertEqual([m["group_sha1"] for m in m1], [m["group_sha1"] for m in m2])
            self.assertEqual([m["n_tokens"] for m in m1], [m["n_tokens"] for m in m2])
            self.assertEqual(tok1, tok2)
            self.assertEqual(tok1, sum(len(r["completion_token_ids"]) for r in rows) * 2)
            self.assertEqual(len((out2 / "metrics-recomputed-after-resume.jsonl").read_text().splitlines()), 2)
            for n, p in model.named_parameters():
                if p.requires_grad:
                    torch.testing.assert_close(p, w1[n], rtol=0, atol=1e-7)
            o2 = opt.state_dict()
            for k, st in o1["state"].items():
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(o2["state"][k][key], st[key], rtol=0, atol=1e-9)
            for e in (1, 2):
                self.assertTrue((out2 / f"adapter-epoch{e}" / "adapter_model.safetensors").is_file())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
