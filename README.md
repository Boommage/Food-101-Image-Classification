# Food-101 Image Classification

**Team:** Cong Le, DJ Brown, and Victor Perez

**Course:** COSC 50523, Deep Learning, Fall 2026

We classify food photographs into 101 dish categories and compare test accuracy and model size for a compact CNN trained from scratch, a fine-tuned ResNet-18, and a fine-tuned EfficientNet-B0. The pretrained models start with ImageNet weights and are fine-tuned end to end.

[Final IEEE report](final_report.pdf) · [Presentation](Food-101%20Presentation.pptx.pdf) · [Colab notebook](Food101_Midterm_Run_in_Colab.ipynb)

## Dataset and results

The official Food-101 training partition contains 75,750 images. A class-stratified split with seed 42 assigns 60,600 images to training and 15,150 to validation, with 600 and 150 images per class, respectively. Training uses random resized crops to 224 × 224. Validation and test images are resized to 256 pixels on the shorter side, then center-cropped to 224 × 224. All three splits use ImageNet normalization. The official test split contains 25,250 images and is reserved for final evaluation.

| Model | CLI name | Parameters | Run epochs | Selected epoch | Test top-1 | Test top-5 | Test macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact CNN | `cnn` | 106,725 | 65 | 62 | 45.48% | 73.27% | 44.03% |
| ResNet-18 | `resnet18` | 11,228,325 | 20 | 13 | 79.06% | 94.67% | 79.06% |
| EfficientNet-B0 | `efficientnet_b0` | 4,136,929 | 16 | 15 | 85.80% | 97.19% | 85.77% |

Checkpoints were selected by validation macro F1. EfficientNet-B0 scored 6.74 percentage points higher in test top-1 accuracy than ResNet-18 and used 63.2% fewer parameters. The runs used different learning-rate schedules, epoch counts, and tuning budgets, so these results compare the trained configurations. The EfficientNet-B0 row counts the 16 epochs in the selected run. Its two trials and continuation consumed 20 epochs in total.

## Run in Colab

1. [Open the notebook in Colab](https://colab.research.google.com/github/Boommage/Food-101-Image-Classification/blob/final/Food101_Midterm_Run_in_Colab.ipynb), select a GPU runtime, and run the environment and dataset setup cells. Mount your Google Drive when prompted. The setup caches the Food-101 archive in `My Drive/food101_project/` and normally extracts it to the Colab runtime.
2. Run **Prepare the training script** to write the notebook's embedded copy of [`train.py`](train.py).
3. Use **Train or resume Food-101 models** for the compact CNN and ResNet-18. The notebook contains the team's checkpoint paths. For a fresh run, set `RESUME_FROM = {}`, set `MODELS = ('cnn',)` or `('resnet18',)`, and set `EPOCHS` and `LEARNING_RATES` from the schedule below. Leave `TRAIN_PER_CLASS` and `VAL_PER_CLASS` at zero for full training. On continuation, set `RESUME_FROM` to a mapping from the model's CLI name to your last saved `last.pt`, and set `EPOCHS` to the new total epoch target. Keep `SAVE_CHECKPOINTS = True` for later evaluation.
4. In **Evaluate the frozen checkpoints on the official test split**, update `test_runs` with your compact CNN and ResNet-18 run-folder names and the selected epochs recorded in their `best_result.json` files. The cell loads each run's `best.pt` from `My Drive/food101_project/runs/`. Run **Generate figures and statistics for the final report** in the same runtime for learning curves, per-class metrics, and error analysis. The live test predictions are held in memory. Save or copy the outputs you want to keep.
5. For EfficientNet-B0, run the training cell that defines `STEP4_RUN_ID`, then run the evaluation and plotting cells directly below it. Keep that ID to resume an interrupted experiment and change it to start an independent run. The cells save the learning curve, `summary.json`, and the parameter-count comparison plot under the experiment's Drive directory. The comparison plot uses the reported CNN and ResNet-18 scores as shipped. To compare new runs, replace those baseline rows in the evaluation cell with your own scores and checkpoint information before generating the plot.

The repository contains the report, charts, and code. The original trained checkpoints are stored separately. Use your own checkpoints for a fresh evaluation, or read the saved notebook outputs to inspect the reported run.

## Run locally

Clone the `final` branch and run these commands from the repository root with Python 3.11 or 3.12. Full experiments are best run on a CUDA GPU. The trainer uses CPU when CUDA is unavailable.

```bash
git clone --branch final https://github.com/Boommage/Food-101-Image-Classification.git
cd Food-101-Image-Classification
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --help
```

Use `--profile-only` to check the model's 101 outputs and parameter count with a synthetic input, without downloading Food-101 or pretrained weights.

```bash
python train.py --model efficientnet_b0 --profile-only
```

For a short real-data run, limit the number of images per class. The first real-data run downloads Food-101 to `./data` if needed, and the fine-tuned models fetch their ImageNet weights when first used.

```bash
python train.py --model cnn --epochs 1 --max-train-per-class 10 --max-val-per-class 5
```

If you already have an extracted dataset, use `--data /path/to/dataset-root --no-download`. The root should contain `food-101/images/` and `food-101/meta/`. The same data root must be used when resuming or evaluating.

### Full training protocol

Use batch size 32, seed 42, AdamW, and standard cross-entropy. The commands below use those trainer defaults. Omit the per-class limits for full training. If you want to reuse the exact saved partition across fresh runs, pass `--split-file path/to/split_indices.npz`.

| Model | Schedule |
| --- | --- |
| Compact CNN | Train through epoch 35 at `1e-3`, resume through epoch 50 at `5e-4`, then resume through epoch 65 at `2.5e-4`. The report also compares the first 20 epochs with the initial ResNet-18 run. |
| ResNet-18 | Fine-tune for 20 epochs at `1e-4`. |
| EfficientNet-B0 | Run two independent four-epoch trials at `1e-4` and `3e-4`. Continue the higher-rate trial only if its epoch-4 validation macro F1 exceeds the lower-rate trial by more than 0.50 percentage points. Continue the selected trial to epoch 16 at its existing rate. In the reported runs, the 77.65% versus 77.52% result selected `1e-4` for continuation. |

Start the runs with:

```bash
python train.py --model cnn --epochs 35 --lr 1e-3
python train.py --model resnet18 --epochs 20 --lr 1e-4
python train.py --model efficientnet_b0 --epochs 4 --lr 1e-4 --run-name efficientnet-b0-low
python train.py --model efficientnet_b0 --epochs 4 --lr 3e-4 --run-name efficientnet-b0-high
```

For each continuation, replace the example folder below with the `RUN_DIRECTORY` printed by the preceding run. Compare `val_macro_f1` at epoch 4 in the EfficientNet-B0 trials' `metrics.csv` files before picking a checkpoint.

```bash
python train.py --resume runs/cnn-epoch-35/last.pt --epochs 50 --lr 5e-4
python train.py --resume runs/cnn-epoch-50/last.pt --epochs 65 --lr 2.5e-4
python train.py --resume runs/selected-efficientnet-trial/last.pt --epochs 16
```

`--epochs` is the total target, including completed epochs. Resume restores the split, model and optimizer state, and metric history. The trainer writes a new run directory with the combined history. Pass `--lr` to override the stored rate and `--print-batches` for a progress bar. Use `--no-save` for runs whose metrics and checkpoints you do not need to retain.

### Outputs and test evaluation

By default, [`train.py`](train.py) saves each run under `runs/`:

| File | Contents |
| --- | --- |
| `config.json` and `split_indices.npz` | Run settings and training/validation indices |
| `metrics.csv` | Per-epoch loss, accuracy, macro F1, and elapsed time |
| `best_result.json` and `best.pt` | Best validation macro F1 result and its weights |
| `last.pt` | Latest checkpoint with the state required to resume |

The training CLI evaluates the validation partition. Use the Colab notebook for report figures, or evaluate selected checkpoints locally using the same test transforms and metrics. Run this from the repository root after training and substitute the saved run folders. Replace `./data` if you trained with a different data root.

```bash
python - ./data runs/cnn-final/best.pt runs/resnet-final/best.pt runs/efficientnet-final/best.pt <<'PY'
import sys

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import Food101

from train import build_model, evaluate, make_transforms

data_root, *checkpoint_paths = sys.argv[1:]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_, test_transform = make_transforms()
test_set = Food101(data_root, split="test", transform=test_transform)
test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

for path in checkpoint_paths:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["pilot_subset"]:
        raise ValueError(f"Expected a full-data checkpoint: {path}")

    model = build_model(config["model"], pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    metrics = evaluate(model, test_loader, device, criterion)
    print(
        f"{config['model']} (epoch {checkpoint['epoch']}, {metrics['num_examples']:,} images): "
        f"top-1 {metrics['top1_accuracy']:.2%}, top-5 {metrics['top5_accuracy']:.2%}, "
        f"macro F1 {metrics['macro_f1']:.2%}"
    )
PY
```

## Development

Run the software tests with synthetic data. They require the Python dependencies and neither Food-101 nor pretrained weights.

```bash
python -m unittest discover -s tests -v
```

When changing [`train.py`](train.py), update the notebook's **Prepare the training script** code cell to match, preserving the `%%writefile` line. The tests check that both copies agree. The [LaTeX source](final_report.tex) and [figure assets](report-figures/) are included for rebuilding the report.
