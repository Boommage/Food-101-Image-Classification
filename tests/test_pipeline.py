"""Automated checks. Mock-data checks are NOT Food-101 model experiments."""
from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train


class MockFood101:
    """Mimics Food101 interface with synthetic 101-class images; no external download."""
    def __init__(self, root, split="train", download=False, transform=None):
        if split != "train":
            raise AssertionError("Do not read official test partition")
        self.transform = transform
        self._labels = np.repeat(np.arange(101), 750).tolist()
        self.classes = [f"class_{i}" for i in range(101)]

    def __len__(self):
        return len(self._labels)

    def __getitem__(self, index):
        rng = np.random.default_rng(index)
        image = Image.fromarray(rng.integers(0, 255, (40, 40, 3), dtype=np.uint8))
        return self.transform(image), self._labels[index]


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.labels = np.repeat(np.arange(101), 750)

    def test_colab_embeds_current_training_script(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "Food101_Midterm_Run_in_Colab.ipynb").read_text(encoding="utf-8"))
        marker = "%%writefile /content/food101_train.py\n"
        sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        embedded = [source.removeprefix(marker) for source in sources if source.startswith(marker)]
        self.assertEqual(embedded, [(root / "train.py").read_text(encoding="utf-8")])

    def test_full_stratified_split(self):
        tr, va = train.get_split(self.labels, seed=42)
        self.assertEqual((len(tr), len(va)), (60600, 15150))
        self.assertEqual(len(np.intersect1d(tr, va)), 0)
        self.assertTrue(np.all(np.bincount(self.labels[tr]) == 600))
        self.assertTrue(np.all(np.bincount(self.labels[va]) == 150))
        self.assertTrue(np.array_equal(tr, train.get_split(self.labels, 42)[0]))
        with tempfile.TemporaryDirectory() as d:
            split_path = Path(d) / "food101_split.npz"
            np.savez(split_path, train_indices=tr, val_indices=va)
            tr2, va2 = train.get_split(self.labels, 42, str(split_path))
            self.assertTrue(np.array_equal(tr, tr2))
            self.assertTrue(np.array_equal(va, va2))

    def test_balanced_pilot_subset(self):
        tr, va = train.get_split(self.labels, 42)
        t = train.balanced_pilot_indices(tr, self.labels, 2, 42)
        v = train.balanced_pilot_indices(va, self.labels, 1, 43)
        self.assertEqual((len(t), len(v)), (202, 101))
        self.assertTrue(np.all(np.bincount(self.labels[t], minlength=101) == 2))
        self.assertEqual(len(np.intersect1d(t, v)), 0)

    def test_models_forward_backward_and_param_counts(self):
        for model_name, expected in [
            ("cnn", 106725), ("resnet18", 11228325), ("efficientnet_b0", 4136929)
        ]:
            model = train.build_model(model_name, pretrained=False)
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
            model.eval()
            with torch.inference_mode():
                self.assertEqual(tuple(model(torch.rand(1, 3, 224, 224)).shape), (1, 101))
        cnn = train.build_model("cnn", pretrained=False)
        cnn.train()
        images = torch.rand(2, 3, 32, 32)
        y = torch.tensor([0, 100])
        opt = torch.optim.AdamW(cnn.parameters(), lr=1e-3)
        opt.zero_grad()
        loss = torch.nn.CrossEntropyLoss()(cnn(images), y)
        loss.backward()
        opt.step()
        self.assertTrue(np.isfinite(loss.item()))

    def test_evaluate_reports_ranked_hits_across_batches(self):
        scores = torch.arange(101, 0, -1, dtype=torch.float32).repeat(4, 1)
        batches = [
            (scores, torch.tensor([0, 2, 4, 5])),
            (torch.zeros(1, 101), torch.tensor([4])),
        ]
        result = train.evaluate(torch.nn.Identity(), batches, torch.device("cpu"),
                                torch.nn.CrossEntropyLoss(), include_predictions=True)
        self.assertEqual(result["num_examples"], 5)
        self.assertEqual(result["top1_accuracy"], 0.2)
        self.assertEqual(result["top5_accuracy"], 0.8)
        self.assertEqual(result["predictions"], [0] * 5)
        self.assertEqual(result["top5_predictions"], [[0, 1, 2, 3, 4]] * 5)

    def test_end_to_end_mock_training(self):
        resize_train = transforms.Compose([transforms.Resize((32,32)), transforms.ToTensor()])
        stderr = StringIO()
        with tempfile.TemporaryDirectory() as d:
            with patch.object(train.datasets, "Food101", MockFood101), \
                 patch.object(train, "make_transforms", return_value=(resize_train, resize_train)), \
                 redirect_stderr(stderr):
                result = train.main([
                    "--data", d, "--output", d,
                    "--model", "cnn", "--epochs", "1", "--workers", "0",
                    "--max-train-per-class", "1", "--max-val-per-class", "1",
                    "--batch-size", "32", "--print-batches",
                ])
            output_text = stderr.getvalue()
            self.assertIn("cnn | epoch 1/1", output_text)
            self.assertIn("8/8", output_text)
            self.assertEqual(result["train_samples"], 101)
            self.assertEqual(result["validation_samples"], 101)
            self.assertTrue(result["pilot_subset"])
            run_dirs = list(Path(d).glob("cnn_*"))
            self.assertEqual(len(run_dirs), 1)
            for filename in ("metrics.csv", "config.json", "split_indices.npz", "best.pt", "last.pt", "best_result.json"):
                self.assertTrue((run_dirs[0] / filename).exists(), filename)
            assert json.loads((run_dirs[0] / "config.json").read_text())["test_partition_used"] is False

    def test_no_save_streams_results_without_creating_run_files(self):
        resize_train = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "runs"
            stdout = StringIO()
            with patch.object(train.datasets, "Food101", MockFood101), \
                 patch.object(train, "make_transforms", return_value=(resize_train, resize_train)), \
                 redirect_stdout(stdout):
                result = train.main([
                    "--data", d, "--output", str(output), "--no-save",
                    "--model", "cnn", "--epochs", "2", "--workers", "0",
                    "--max-train-per-class", "1", "--max-val-per-class", "1",
                ])
            self.assertFalse(output.exists())
            output_text = stdout.getvalue()
            events = [line.split(" ", 1) for line in output_text.splitlines()]
            configs = [json.loads(value) for event, value in events if event == "RUN_CONFIG"]
            epochs = [json.loads(value) for event, value in events if event == "EPOCH_RESULT"]
            reports = [json.loads(value) for event, value in events if event == "REPORT_RESULT"]
            timings = [json.loads(value) for event, value in events if event == "RUN_TIMING"]
            self.assertEqual(len(configs), 1)
            self.assertEqual(configs[0]["train_samples"], 101)
            self.assertEqual([row["epoch"] for row in epochs], [1, 2])
            self.assertTrue(all(0 <= row["train_top1_accuracy"] <= 1 for row in epochs))
            self.assertEqual(reports, [result])
            self.assertEqual(result["epoch"], max(epochs, key=lambda row: row["val_macro_f1"])["epoch"])
            self.assertNotIn("BATCH_PROGRESS", output_text)
            self.assertEqual([timing["model"] for timing in timings], ["cnn"])
            self.assertAlmostEqual(
                timings[0]["training_seconds"] + timings[0]["validation_seconds"],
                sum(row["seconds"] for row in epochs), delta=0.03,
            )

    def test_resume_matches_uninterrupted_training_and_retains_best_epoch(self):
        train_transform = transforms.Compose([transforms.RandomCrop(32), transforms.ToTensor()])
        val_transform = transforms.Compose([transforms.CenterCrop(32), transforms.ToTensor()])
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(train.datasets, "Food101", MockFood101), \
             patch.object(train, "make_transforms", return_value=(train_transform, val_transform)), \
             patch.object(train, "f1_score", return_value=0.25), \
             patch.object(torch.cuda, "is_available", return_value=False), \
             redirect_stdout(StringIO()):
            root = Path(directory)
            settings = ["--data", directory, "--batch-size", "64", "--seed", "7",
                        "--max-train-per-class", "1", "--max-val-per-class", "1"]
            train.main([*settings, "--output", str(root / "initial"), "--epochs", "2"])
            initial = next((root / "initial").glob("*/last.pt"))
            original_checkpoint = torch.load(initial, weights_only=True)
            original_checkpoint.pop("best_config")
            original_checkpoint["best_result"].pop("val_top5_accuracy")
            original_checkpoint["best_result"].pop("train_top1_accuracy")
            for row in original_checkpoint["history"]:
                row.pop("val_top5_accuracy")
                row.pop("train_top1_accuracy")
            torch.save(original_checkpoint, initial)
            result = train.main(["--data", directory, "--resume", str(initial),
                                 "--output", str(root / "resumed"), "--epochs", "3"])
            train.main([*settings, "--output", str(root / "uninterrupted"), "--epochs", "3"])

            resumed = next((root / "resumed").glob("*/last.pt"))
            uninterrupted = next((root / "uninterrupted").glob("*/last.pt"))
            actual = torch.load(resumed, weights_only=True)
            expected = torch.load(uninterrupted, weights_only=True)
            self.assertEqual(actual["epoch"], 3)
            self.assertEqual(result["epoch"], 1)
            self.assertEqual(torch.load(resumed.with_name("best.pt"), weights_only=True)["epoch"], 1)
            self.assertEqual(torch.load(initial, weights_only=True)["epoch"], 2)
            for name, tensor in expected["state_dict"].items():
                torch.testing.assert_close(actual["state_dict"][name], tensor, rtol=0, atol=0)
            with resumed.with_name("metrics.csv").open(newline="") as metrics:
                rows = list(csv.DictReader(metrics))
            self.assertEqual([int(row["epoch"]) for row in rows], [1, 2, 3])
            self.assertEqual([row["val_top5_accuracy"] for row in rows[:2]], ["", ""])
            self.assertEqual(float(rows[2]["val_top5_accuracy"]), expected["history"][2]["val_top5_accuracy"])
            self.assertEqual([row["train_top1_accuracy"] for row in rows[:2]], ["", ""])
            self.assertEqual(float(rows[2]["train_top1_accuracy"]), expected["history"][2]["train_top1_accuracy"])

            train.main(["--data", directory, "--resume", str(initial), "--lr", "0.0005",
                        "--output", str(root / "lower_lr"), "--epochs", "3"])
            lower_lr_path = next((root / "lower_lr").glob("*/last.pt"))
            lower_lr = torch.load(lower_lr_path, weights_only=True)
            self.assertEqual(lower_lr["config"]["resolved_lr"], 0.0005)
            self.assertEqual(lower_lr["optimizer"]["param_groups"][0]["lr"], 0.0005)
            original_steps = original_checkpoint["optimizer"]["state"][0]["step"].item()
            self.assertEqual(lower_lr["optimizer"]["state"][0]["step"].item(), original_steps + 2)
            old_best = torch.load(lower_lr_path.with_name("best.pt"), weights_only=True)
            self.assertEqual(old_best["config"]["resolved_lr"], 0.001)

            train.main(["--data", directory, "--resume", str(lower_lr_path),
                        "--output", str(root / "continued"), "--epochs", "4"])
            continued = next((root / "continued").glob("*/last.pt"))
            continued_checkpoint = torch.load(continued, weights_only=True)
            self.assertEqual(continued_checkpoint["optimizer"]["param_groups"][0]["lr"], 0.0005)
            self.assertEqual(continued_checkpoint["best_config"]["resolved_lr"], 0.001)

            with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                train.main(["--resume", str(initial), "--epochs", "3", "--batch-size", "32"])
            self.assertIn("--resume requires the saved batch-size setting (64)", errors.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
