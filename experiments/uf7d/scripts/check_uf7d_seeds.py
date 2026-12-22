"""Offline CPU checks with the same TRL, PEFT and Transformers as the GPU job."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config
from safetensors.torch import load_file

import run_uf7d_grpo as grpo


class SeedTests(unittest.TestCase):
    def test_full_plan(self):
        plan = grpo.schedule(2000)
        self.assertEqual(sorted(row["prompt_id"] for row in plan), list(range(2000)))
        self.assertEqual(len({s for row in plan for s in row["seeds"]}), 16000)
        self.assertEqual(grpo.digest(plan), "bd617414230fa16c8f08ca39eccaf1a940530d05dae4d8b40f8c335eac00d96c")
        self.assertEqual(grpo.build_x().shape, (512, 7))

    def test_draws_follow_member_and_ignore_prior_lengths(self):
        seeds = grpo.schedule(4)[0]["seeds"]
        a = grpo.ResponseSampler(seeds, 32, "cpu")
        b = grpo.ResponseSampler(seeds[::-1], 32, "cpu")
        scores = torch.tensor([[0.0, -torch.inf, 0.0]] * 8)
        for _ in range(32):
            result = a(None, scores).argmax(1)
            self.assertTrue(torch.equal(result, b(None, scores).argmax(1).flip(0)))
            self.assertFalse((result == 1).any())
        torch.rand(257)
        c = grpo.ResponseSampler(seeds, 32, "cpu")
        self.assertTrue(torch.equal(a.draws, c.draws))

    def test_manifest_reuse(self):
        prompts = [{"prompt_id": i, "prompt": str(i)} for i in range(8)]
        with tempfile.TemporaryDirectory() as folder, patch.object(grpo, "select_prompts", return_value=prompts):
            root = Path(folder)
            initial = grpo.prepare_schedule(root, 8, False)
            self.assertEqual(initial, grpo.prepare_schedule(root, 8, True))
            prompts[0]["prompt"] = "changed"
            (root / "prompt_manifest.json").write_text(json.dumps(prompts))
            with self.assertRaises(ValueError):
                grpo.prepare_schedule(root, 8, True)
            (root / "schedule.json").unlink()
            with self.assertRaises(ValueError):
                grpo.prepare_schedule(root, 8, False)

    def test_512_sharded_run_records(self):
        prompts = [{"prompt_id": i, "prompt": str(i)} for i in range(2000)]
        records = []

        def capture(record, prompts, plan, reward, out):
            records.append(record)

        def launch(folder, start, end, *args):
            argv = ["runner", "--output-dir", str(folder), "--x-start", str(start),
                    "--x-end", str(end), *args]
            with patch.object(sys, "argv", argv):
                grpo.main()

        with (tempfile.TemporaryDirectory() as folder,
              patch.object(grpo, "select_prompts", return_value=prompts) as selection,
              patch.object(grpo, "Armo7D") as rm,
              patch.object(grpo, "run_x", side_effect=capture),
              patch.object(torch, "use_deterministic_algorithms"),
              patch.dict(grpo.os.environ)):
            assets = Path(folder) / "first"
            rm.return_value.fit.side_effect = lambda _, path: path.write_bytes(b"shared stats")
            launch(assets, 0, 1)
            launch(Path(folder) / "rest", 1, 512, "--assets-dir", str(assets))
            selection.assert_called_once()
            rm.return_value.fit.assert_called_once()
            self.assertEqual(len(records), 512)
            self.assertEqual(len({tuple(r["x"]) for r in records}), 512)
            shared = json.loads((assets / "training_config.json").read_text())
            for i, record in enumerate(records):
                self.assertEqual(record, {**shared, "x_id": i, "x": record["x"]})
            (assets / "reward_normalization.npz").write_bytes(b"other stats")
            with self.assertRaises(ValueError):
                launch(Path(folder) / "bad", 1, 2, "--assets-dir", str(assets))

    def test_two_real_grpo_steps_across_x(self):
        # Exercise the actual sampler, generation hook and adapter save without HF downloads.
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        backend = Tokenizer(models.WordLevel({str(i): i for i in range(32)}, unk_token="2"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="0", eos_token="1", unk_token="2")
        tok.chat_template = "{{ messages[0]['content'] }}"
        prompts = [{"prompt_id": i, "prompt": str(i+3)} for i in range(8)]
        plan = grpo.schedule(8)
        cfg = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                          pad_token_id=0, bos_token_id=2, eos_token_id=1, use_cache=True)
        batches = []

        class Reward:
            def raw(self, original, answers):
                batches.append((list(original), list(answers)))
                return grpo.np.arange(len(answers)) % 8

            def seven(self, raw):
                return grpo.np.stack([raw, -raw] + [raw * 0] * 5, axis=1)

        def cpu_config(**kwargs):
            kwargs.update(use_cpu=True, bf16=False, max_completion_length=5, disable_tqdm=True)
            return original_config(**kwargs)

        from trl import GRPOConfig as original_config

        with (tempfile.TemporaryDirectory() as folder,
              patch("transformers.AutoTokenizer.from_pretrained", return_value=tok),
              patch.object(grpo.SeededQwen3, "from_pretrained", side_effect=lambda *a, **kw: grpo.SeededQwen3(cfg)),
              patch("trl.GRPOConfig", side_effect=cpu_config)):
            weights = []
            for i, x_id in enumerate([0, 1, 0]):
                grpo.seed_all(i + 42)
                record = {"x_id": x_id, "x": grpo.build_x()[x_id].tolist(), "max_steps": 2}
                out = Path(folder) / str(i)
                grpo.run_x(record, prompts, plan, Reward(), out)
                weights.append(load_file(out / "adapter" / "adapter_model.safetensors"))
            self.assertEqual(len(batches), 6)
            self.assertEqual(batches[0], batches[2])
            self.assertEqual(batches[:2], batches[4:])
            self.assertEqual(batches[1][0], batches[3][0])
            self.assertTrue(all(torch.equal(w, weights[2][k]) for k, w in weights[0].items()))
            self.assertTrue(any(not torch.equal(w, weights[1][k]) for k, w in weights[0].items()))


if __name__ == "__main__":
    unittest.main()
