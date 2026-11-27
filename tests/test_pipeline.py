"""Automated checks. Mock-data checks are NOT Food-101 model experiments."""
from contextlib import redirect_stdout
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
            ("cnn", 106725), ("resnet18", 11228325)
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

    def test_end_to_end_mock_training(self):
        resize_train = transforms.Compose([transforms.Resize((32,32)), transforms.ToTensor()])
        stdout = StringIO()
        with tempfile.TemporaryDirectory() as d:
            with patch.object(train.datasets, "Food101", MockFood101), \
                 patch.object(train, "make_transforms", return_value=(resize_train, resize_train)), \
                 redirect_stdout(stdout):
                result = train.main([
                    "--data", d, "--output", d,
                    "--model", "cnn", "--epochs", "1", "--workers", "0",
                    "--max-train-per-class", "1", "--max-val-per-class", "1",
                    "--batch-size", "32", "--print-batches",
                ])
            output_text = stdout.getvalue()
            self.assertIn("epoch 1/1 | training: 1/4 batches (25%)", output_text)
            self.assertIn("epoch 1/1 | validation: 4/4 batches (100%)", output_text)
            self.assertIn(" | ETA ", output_text)
            self.assertEqual(result["train_samples"], 101)
            self.assertEqual(result["validation_samples"], 101)
            self.assertTrue(result["pilot_subset"])
            run_dirs = list(Path(d).glob("cnn_*"))
            self.assertEqual(len(run_dirs), 1)
            for filename in ("metrics.csv", "config.json", "split_indices.npz", "best.pt", "best_result.json"):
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
            self.assertEqual(reports, [result])
            self.assertEqual(result["epoch"], max(epochs, key=lambda row: row["val_macro_f1"])["epoch"])
            self.assertNotIn(" batches", output_text)
            self.assertEqual([timing["model"] for timing in timings], ["cnn"])
            self.assertAlmostEqual(
                timings[0]["training_seconds"] + timings[0]["validation_seconds"],
                sum(row["seconds"] for row in epochs), delta=0.03,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
