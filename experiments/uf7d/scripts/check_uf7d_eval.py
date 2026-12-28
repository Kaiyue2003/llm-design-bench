"""Offline evaluation checks. No model downloads or API calls."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import evaluate_uf7d as ev


class EvaluationTests(unittest.TestCase):
    def test_weight_names_follow_x_columns(self):
        header = (Path(ev.train.__file__).parent.parent / "offline_bbo" / "x.csv").read_text().splitlines()[0]
        self.assertEqual(header.split(","), ["x_id", *ev.WEIGHTS])

    def test_balanced_and_disjoint(self):
        training = [{"prompt": "Ａ\tquestion"}]
        pool = []
        for source in ev.train.SOURCES:
            pool.extend(dict(source=source, prompt=s) for s in
                        ["A  QUESTION", "this is the same long instruction with a small typo!"] +
                        [ev.train.digest([source, j]) for j in range(60)])
        training.append({"prompt": "this is the same long instruction with a small typo?"})
        chosen = ev.select_holdout(training, pool)
        self.assertEqual(chosen, ev.select_holdout(training, pool))
        self.assertEqual([p["source"] for p in chosen], [s for s in ev.train.SOURCES for _ in range(50)])
        self.assertEqual(len({p["prompt"] for p in chosen}), 200)
        self.assertTrue(all(len(p["prompt"]) == 64 for p in chosen))
        with self.assertRaises(ValueError):
            ev.select_holdout(training, pool[:50])

    def test_manifest_reuse_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            output = assets / "eval"
            prompts = [dict(source=s, prompt=f"{s} {j}", prompt_id=i * 125 + j, completions=["a"] * 4)
                       for i, s in enumerate(ev.train.SOURCES) for j in range(125)]
            config = dict(model=ev.train.MODEL_ID, protocol=ev.train.PROTOCOL,
                          sampling="transformers_native", prompts_per_step=5, responses_per_prompt=8,
                          schedule_hash=ev.train.digest(ev.train.schedule(500)),
                          max_steps=100, prompt_hash=ev.train.digest(prompts),
                          prompt_selection_seed=50042, calibration_count=500,
                          calibration_hash=ev.train.digest(prompts), normalization_hash="norm")
            ev.train.freeze_json(assets / "training_config.json", config)
            ev.train.freeze_json(assets / "prompt_manifest.json", prompts)
            pool = prompts + [dict(source=s, prompt=ev.train.digest([s, j]))
                                  for s in ev.train.SOURCES for j in range(50)]
            with patch.object(ev.train, "eligible_rows", return_value=pool):
                with self.assertRaisesRegex(ValueError, "training prompt hash"):
                    ev.prepare(assets, output)
            for target, name, value in ((ev.train, "PROMPT_HASH", ev.train.digest(prompts)),
                                        (ev.train, "NORMALIZATION_HASH", "norm"),
                                        (ev, "HELDOUT_HASH", ev.train.digest(ev.select_holdout(prompts, pool)))):
                patcher = patch.object(target, name, value)
                patcher.start()
                self.addCleanup(patcher.stop)
            with patch.object(ev.train, "eligible_rows", return_value=pool) as rows:
                first = ev.prepare(assets, output)
                self.assertTrue(all(len(p["prompt"]) == 64 for p in first[1]))
                self.assertEqual(first, ev.prepare(assets, output))
                rows.assert_called_once()
            metadata = ev.read(output / "eval_config.json")
            self.assertEqual(metadata["protocol"], "uf7d-v1.8")
            self.assertEqual(metadata["max_new_tokens"], 1024)
            with patch.object(ev, "MAX_NEW_TOKENS", 512):
                with self.assertRaises(ValueError):
                    ev.prepare(assets, output)
            with patch.object(ev, "read", side_effect=[{**config, "max_steps": 500}, prompts]):
                with self.assertRaises(ValueError):
                    ev.prepare(assets, output)
            first[1][0]["prompt"] = "tampered"
            (output / "heldout_200.json").write_text(json.dumps(first[1]))
            with self.assertRaises(ValueError):
                ev.prepare(assets, output)

    def test_generation_and_raw_score(self):
        tok = MagicMock(eos_token_id=9)
        tok.apply_chat_template.return_value = torch.tensor([[1, 2]])
        tok.decode.return_value = "answer"
        model = MagicMock(device="cpu")
        model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
        self.assertEqual(ev.generate(model, tok, "q"), "answer")
        self.assertFalse(tok.apply_chat_template.call_args.kwargs["enable_thinking"])
        self.assertEqual(tok.decode.call_args.args[0].tolist(), [3, 4])
        opts = model.generate.call_args.kwargs
        self.assertEqual((opts["max_new_tokens"], opts["do_sample"], opts["num_beams"]), (1024, False, 1))
        tok.bos_token = "<bos>"
        tok.apply_chat_template.return_value = "<bos>formatted"
        tok.return_value.to.return_value = {}
        model.return_value = SimpleNamespace(logits=torch.tensor([[-2.5]]))
        self.assertEqual(ev.score(model, tok, "q", "answer"), -2.5)
        tok.assert_called_once_with("formatted", return_tensors="pt", return_token_type_ids=False)
        model.return_value.logits = torch.tensor([[float("nan")]])
        with self.assertRaises(ValueError):
            ev.score(model, tok, "q", "answer")

    def test_complete_table(self):
        scores = [dict(eval_id=i, reward=float(i - 100)) for i in range(200)]
        self.assertEqual(ev.mean_reward(scores), -0.5)
        with self.assertRaises(ValueError):
            ev.mean_reward(scores[:-1])
        with self.assertRaises(ValueError):
            ev.mean_reward(scores[::-1])
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            config = dict(seed=102027, order_seed=102027, sampling="transformers_native", prompts_per_step=5)
            for i, x in enumerate(ev.train.build_x()):
                row = dict(evaluation_hash="shared", x_id=i, x=dict(zip(ev.WEIGHTS, x.tolist())),
                           y_mean_reward=-0.5, status="complete", records=scores)
                (target / f"x_{i:04d}.json").write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                ev.collect(target, config, "other")
            ev.collect(target, config, "shared")
            rows = (target / "offline_bbo" / "ultrafeedback_7d_grpo_skywork.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 512)
            self.assertEqual(json.loads(rows[-1])["y_mean_reward"], -0.5)
            self.assertNotIn("records", json.loads(rows[-1]))


if __name__ == "__main__":
    unittest.main()
