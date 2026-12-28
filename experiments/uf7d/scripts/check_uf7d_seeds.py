"""Offline CPU checks with the same TRL, PEFT and Transformers as the GPU job."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config
from safetensors.torch import load_file

import run_uf7d_grpo as grpo


class SeedTests(unittest.TestCase):
    @staticmethod
    def expected_hash(pool):
        with patch.object(grpo, "eligible_rows", return_value=[dict(row) for row in pool]):
            return grpo.digest(grpo.select_prompts(grpo.SOURCE_QUOTA))

    def test_full_plan(self):
        plan = grpo.schedule(grpo.TRAIN_COUNT)
        self.assertEqual(len(plan) // grpo.PROMPTS_PER_STEP, 100)
        self.assertEqual(sorted(row["prompt_id"] for row in plan), list(range(500)))
        self.assertEqual(grpo.ACCUMULATION, 40)
        self.assertEqual(grpo.digest(plan), "0ce4e1bef18b208309315ed71d2b8fe6dfbd7f50f7ce4409d7c5214bd936efd7")
        self.assertEqual(grpo.build_x().shape, (512, 7))

    def test_reuse_v16(self):
        rows = [dict(source=s, prompt=str(i), completions=["a"]*4, prompt_id=i)
                for i, s in enumerate(s for s in grpo.SOURCES for _ in range(5))]
        with tempfile.TemporaryDirectory() as folder, patch.object(grpo, "PROMPT_HASH", grpo.digest(rows)), \
                patch.object(grpo, "NORMALIZATION_HASH", grpo.hashlib.sha256(b"calibration").hexdigest()):
            root = Path(folder)
            old = dict(protocol="uf7d-v1.6", prompt_hash=grpo.digest(rows),
                       order=[dict(row, seeds=[123]*8) for row in grpo.schedule(20)])
            grpo.freeze_json(root / "schedule.json", old)
            grpo.freeze_json(root / "prompt_manifest.json", rows)
            norm = root / "reward_normalization.npz"
            norm.write_bytes(b"calibration")
            result = grpo.prepare_schedule(root / "new", 20, False, root)
            self.assertEqual(result, grpo.prepare_schedule(root / "new", 20, True))
            self.assertEqual(result[1], grpo.schedule(20))
            self.assertEqual((root / "new/reward_normalization.npz").read_bytes(), norm.read_bytes())
            with self.assertRaises(ValueError):
                grpo.reuse_v16(root, grpo.schedule(20)[::-1])
            norm.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                grpo.reuse_v16(root, grpo.schedule(20))

    def test_manifest_reuse(self):
        prompts = [dict(source=s, prompt=str(i), completions=["a"] * 4)
                   for s in grpo.SOURCES for i in range(5)]
        with tempfile.TemporaryDirectory() as folder, patch.object(grpo, "eligible_rows", return_value=prompts):
            root = Path(folder)
            initial = grpo.prepare_schedule(root, 20, False)
            self.assertEqual(initial, grpo.prepare_schedule(root, 20, True))
            edited = json.loads((root / "prompt_manifest.json").read_text())
            edited[0]["prompt"] = "changed"
            (root / "prompt_manifest.json").write_text(json.dumps(edited))
            with self.assertRaises(ValueError):
                grpo.prepare_schedule(root, 20, True)
            (root / "schedule.json").unlink()
            with self.assertRaises(ValueError):
                grpo.prepare_schedule(root, 20, False)

    def test_normalization(self):
        raw = np.random.default_rng(0).normal(size=(80, 10)).astype(np.float32) * np.arange(1, 11) + 3
        prompts = [dict(prompt=str(i), completions=["a"] * 4) for i in range(20)]
        rm = grpo.Armo7D.__new__(grpo.Armo7D)
        rm.raw = lambda ps, answers: raw
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "norm.npz"
            rm.fit(prompts, path)
            loaded = grpo.Armo7D.__new__(grpo.Armo7D)
            loaded.load_norm(path)
        out = loaded.seven(raw)
        np.testing.assert_allclose(out.mean(axis=0), 0, atol=1e-5)
        np.testing.assert_allclose(out.std(axis=0), 1, atol=1e-4)
        z = (raw - raw.mean(axis=0)) / raw.std(axis=0)
        expected = np.stack([z[:, 0] + z[:, 9], z[:, 1] + z[:, 7], z[:, 6], z[:, 8],
                             z[:, 2], z[:, 3], z[:, 4]], axis=1)
        np.testing.assert_allclose(out, (expected - expected.mean(axis=0)) / expected.std(axis=0), atol=1e-4)
        with self.assertRaises(RuntimeError):
            loaded.seven(raw[:, :9])

    def test_full_run_requires_frozen_prompts(self):
        pool = [dict(source=s, prompt=f"{s} {i}", completions=["a"] * 4)
                for s in grpo.SOURCES for i in range(130)]
        with tempfile.TemporaryDirectory() as folder, patch.object(grpo, "eligible_rows", return_value=pool):
            root = Path(folder) / "new"
            with self.assertRaisesRegex(ValueError, "training prompt hash"):
                grpo.prepare_schedule(root, None, False)
            self.assertFalse(root.exists())

    def test_512_sharded_run_records(self):
        pool = [dict(source=s, prompt=f"{s} {i}", completions=["a"] * 4)
                for s in grpo.SOURCES for i in range(510)]
        records = []

        def capture(record, prompts, plan, reward, out):
            self.assertEqual((len(prompts), len(plan)), (500, 500))
            records.append(record)

        def launch(folder, start, end, *args):
            argv = ["runner", "--output-dir", str(folder), "--x-start", str(start),
                    "--x-end", str(end), *args]
            with patch.object(sys, "argv", argv):
                grpo.main()

        with (tempfile.TemporaryDirectory() as folder,
              patch.object(grpo, "eligible_rows", return_value=pool) as selection,
              patch.object(grpo, "PROMPT_HASH", self.expected_hash(pool)),
              patch.object(grpo, "NORMALIZATION_HASH", grpo.hashlib.sha256(b"shared stats").hexdigest()),
              patch.object(grpo, "Armo7D") as rm,
              patch.object(grpo, "run_x", side_effect=capture),
              patch.object(grpo.gc, "collect"),
              patch.object(torch, "use_deterministic_algorithms"),
              patch.dict(grpo.os.environ)):
            assets = Path(folder) / "first"
            rm.return_value.fit.side_effect = lambda _, path: path.write_bytes(b"shared stats")
            launch(assets, 0, 1)
            launch(Path(folder) / "rest", 1, 512, "--assets-dir", str(assets))
            selection.assert_called_once()
            rm.return_value.fit.assert_called_once()
            calibration = rm.return_value.fit.call_args.args[0]
            self.assertEqual(sum(len(p["completions"]) for p in calibration), 2000)
            training = json.loads((assets / "prompt_manifest.json").read_text())
            self.assertEqual([p["source"] for p in training], [s for s in grpo.SOURCES for _ in range(125)])
            self.assertEqual([p["prompt_id"] for p in training], list(range(500)))
            self.assertEqual(training, calibration)
            self.assertEqual(grpo.PROMPT_SELECTION_SEED, 50042)
            self.assertEqual(len(records), 512)
            self.assertEqual(len({tuple(r["x"]) for r in records}), 512)
            shared = json.loads((assets / "training_config.json").read_text())
            for i, record in enumerate(records):
                self.assertEqual(record, {**shared, "x_id": i, "x": record["x"]})
            settings = json.loads((Path(folder) / "rest" / "training_settings.json").read_text())
            self.assertEqual(settings, json.loads((assets / "training_settings.json").read_text()))
            self.assertEqual(settings["grpo"]["learning_rate"], 1e-6)
            self.assertEqual(settings["packages"]["trl"], "0.17.0")
            with patch.dict(grpo.GRPO_SETTINGS, learning_rate=2e-6):
                with self.assertRaisesRegex(ValueError, "Training settings differ"):
                    launch(Path(folder) / "changed", 1, 2, "--assets-dir", str(assets))
            # Assets built before training_settings.json existed still work.
            (assets / "training_settings.json").unlink()
            launch(Path(folder) / "old_assets", 1, 2, "--assets-dir", str(assets))
            (assets / "reward_normalization.npz").write_bytes(b"other stats")
            with self.assertRaises(ValueError):
                launch(Path(folder) / "bad", 1, 2, "--assets-dir", str(assets))

    def test_two_real_grpo_steps_across_x(self):
        # Exercise native sampling, generation hook and adapter save without HF downloads.
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        backend = Tokenizer(models.WordLevel({str(i): i for i in range(32)}, unk_token="2"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="0", eos_token="1", unk_token="2")
        tok.chat_template = "{{ messages[0]['content'] }}"
        prompts = [{"prompt_id": i, "prompt": str(i+3)} for i in range(10)]
        plan = grpo.schedule(10)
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
              patch.object(grpo.Qwen3ForCausalLM, "from_pretrained", side_effect=lambda *a, **kw: grpo.Qwen3ForCausalLM(cfg)),
              patch("trl.GRPOConfig", side_effect=cpu_config)):
            weights = []
            for i, x_id in enumerate([0, 1, 0]):
                grpo.seed_all(i + 42)
                record = {"x_id": x_id, "x": grpo.build_x()[x_id].tolist(), "max_steps": 2}
                out = Path(folder) / str(i)
                grpo.run_x(record, prompts, plan, Reward(), out)
                weights.append(load_file(out / "adapter" / "adapter_model.safetensors"))
            self.assertEqual(len(batches), 6)
            for prompts_seen, answers in batches:
                self.assertEqual(len(answers), 40)
                self.assertEqual(len(set(prompts_seen)), 5)
                self.assertTrue(all(prompts_seen.count(q) == 8 for q in prompts_seen))
            self.assertEqual(batches[0], batches[2])
            self.assertEqual(batches[:2], batches[4:])
            self.assertEqual(batches[1][0], batches[3][0])
            self.assertTrue(all(torch.equal(w, weights[2][k]) for k, w in weights[0].items()))
            self.assertTrue(any(not torch.equal(w, weights[1][k]) for k, w in weights[0].items()))


if __name__ == "__main__":
    unittest.main()
