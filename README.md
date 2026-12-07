# Food-101 Classification

**Team:** Cong Le, DJ Brown, Victor Perez  
**Course:** COSC 50523 - Deep Learning, Fall 2026

`Food101_Midterm_IEEE.pdf` is the historical midterm submission. Use the evaluation workflow below to generate metrics and figures for the final report.

## Research question

Can transfer learning with a pretrained CNN improve food-classification performance compared with a small CNN trained from scratch under the same evaluation protocol?

The team compares a Compact CNN trained from scratch (`cnn`) with an ImageNet-pretrained ResNet-18 (`resnet18`). Both models use the shared training/validation split, preprocessing, and training pipeline in `train.py`.

## Final report evaluation

In Colab, run the dataset setup and **Prepare the training script** cells, then run **Step 2** and **Step 3**. Step 2 uses the two validation-selected checkpoints listed in `test_runs` and evaluates them on all 25,250 official test images. Update `test_runs` if the final report uses different checkpoints. Training can be skipped when the selected `best.pt` files already exist in Drive.

Step 2 keeps test results in the current Colab runtime. Step 3 displays the plots and copyable tables for the model comparison, per-epoch training and validation metrics, per-class test metrics, and confusion counts. It also charts the five most frequent confusion pairs by combined count and the recall difference for each dish. Report output stays in the notebook. Keep or copy the notebook outputs before closing the runtime.

To reuse a previously exported evaluation, mount Drive and set `REPORT_RUN_ID` in Step 3. The test top-5 results shown in the notebook came from `20261203T012506984921Z`.

Use test top-1 and macro F1 for the main comparison and test top-5 to show how often the correct class appeared in the shortlist.

To check for overfitting, look for training accuracy to rise while validation accuracy stalls or falls, or for training loss to fall while validation loss rises. Training metrics use augmented images during optimization, and validation metrics use fixed preprocessing with the model in evaluation mode. New epochs record training top-1 and validation top-5. Historical runs that lack training accuracy can still produce both loss curves and the validation accuracy curve.

### Step 4 — Evaluate a smaller pretrained model

Can ImageNet-pretrained EfficientNet-B0 retain ResNet-18's Food-101 accuracy with fewer parameters? With 101 output classes, EfficientNet-B0 has 4,136,929 parameters versus ResNet-18's 11,228,325, a 63.2% reduction. The experiment measures the change in test performance for that reduction. The learning-rate trials show how quickly two settings improve validation performance under the same training conditions.

1. In Colab, run the dataset setup and **Prepare the training script**, then run **Step 4**. Step 4 uses the historical Compact CNN and ResNet-18 results, so you can skip Steps 2 and 3 when running this experiment alone.
2. The training cell fine-tunes EfficientNet-B0 at `1e-4` and `3e-4` for four epochs each using AdamW, standard cross-entropy, batch size 32, and the same seed-42 Food-101 split and 224 × 224 preprocessing. It compares validation macro F1 at epoch 4. The `3e-4` run advances if its lead exceeds 0.5 percentage points. Otherwise the `1e-4` run advances. The selected run continues from `last.pt` through epoch 16, for 20 training epochs across both trials.
3. The evaluation cell uses the selected run's highest-validation-macro-F1 checkpoint and evaluates all 25,250 official test images. It reports top-1, top-5, macro F1, and the differences from ResNet-18 alongside parameter counts and each model's training budget. The final EfficientNet-B0 run has 16 epochs versus ResNet-18's 20, which matters when interpreting the comparison.

The training cell saves `efficientnet_validation_learning_curve.png` with both learning-rate trials, the selected run through epoch 16, and the checkpoint used for testing. The final plotting cell reads `summary.json` and saves `test_performance_vs_parameters.png` with test macro F1 and top-1 accuracy against parameter count on a log scale. Rerun the plotting cell to regenerate the test figure from saved results.

Training artifacts, figures, and `summary.json` are saved under `My Drive/food101_project/step4/<STEP4_RUN_ID>/`. After a Colab interruption, rerun setup, preparation, and the Step 4 training cell with the same `STEP4_RUN_ID` to use the latest saved checkpoints. Use a new ID for an independent experiment. The trainer also supports standalone EfficientNet-B0 runs locally with `--model efficientnet_b0`.

## Historical full training and official test results

Both models used the same 60,600 training and 15,150 validation images in a seed-42 stratified split of the official Food-101 training partition. The checkpoint with the highest validation macro F1 for each model was evaluated on all 25,250 images in the official test split.

| Model | Epochs completed | Selected epoch | Validation top-1 | Validation macro F1 | Test top-1 | Test macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Compact scratch CNN | 65 | 62 | 40.69% | 39.44% | 45.48% | 44.03% |
| ImageNet-pretrained ResNet-18 | 20 | 13 | 74.15% | 74.18% | 79.06% | 79.06% |

The initial full-data comparison gave both models 20 epochs on the same split with AdamW. The learning rates were model-specific from the start: 0.001 for the compact CNN and 0.0001 for pretrained ResNet-18. By the end of the initial 20-epoch runs, the best validation macro F1 was 28.35% for the CNN at epoch 17 and 74.18% for ResNet-18 at epoch 13.

After the initial comparison, we continued training the CNN through epoch 65 to see how much further the baseline could improve. The final continuation used a lower learning rate of 0.00025 for epochs 51–65. The CNN's best validation macro F1 rose to 39.44% at epoch 62. The run history shows the improvement across the continuation, but does not isolate the contribution of the lower learning rate from the extra training.

ResNet-18 led by 33.58 percentage points in test top-1 accuracy and 35.03 points in test macro F1. The held-out results compare the two selected configurations after CNN tuning. Food-101's authors manually reviewed the official test images and left the official training partition uncleaned. The difference in label quality may partly explain the roughly five-point test improvement for both models. [Food-101 paper](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/static/bossard_eccv14_food-101.pdf)

The historical test results and top-1 predictions are in the team's Drive at `food101_project/test_evaluations/20261129T065523614539Z/`. Use a fresh Step 2 evaluation to measure test top-5.

## Original Food-101 pilot results

Each model trained for one epoch (seed 42, batch size 32) with 1,010 actual Food-101 training images (10 per class) and was evaluated on 505 validation images (5 per class). The official test partition was not evaluated.

| Model | Train loss | Validation loss | Validation top-1 | Validation macro F1 | Learning rate |
|---|---:|---:|---:|---:|---:|
| Compact scratch CNN | 4.6764 | 4.5794 | 2.38% | 0.74% | 0.001 |
| ImageNet-pretrained ResNet-18 | 4.6728 | 4.3369 | 9.50% | 7.04% | 0.0001 |

These pilot numbers were taken from the Colab-generated Word results supplied by the team. The original training metrics files (`metrics.csv`, `best_result.json`) and checkpoints were not provided, so they have not been independently audited. Retain/export those files for verification when available; do not confuse the software tests run on mock inputs with the real-image pilot.

## How to reproduce the pilot

### Run in Google Colab

1. [Open the Food-101 notebook in Colab](https://colab.research.google.com/github/Boommage/Food-101-Image-Classification/blob/main/Food101_Midterm_Run_in_Colab.ipynb). To open a different branch or a private copy, use:

&emsp;**File → Open notebook → GitHub**

&emsp;Then select the repository, branch, and notebook. For a private repository, enable **Include private repositories** and authorize.

2. If a GPU is available, select it under **Runtime → Change runtime type**. For private repositories, the GitHub sign-in from step 1 is sufficient to open the notebook. The notebook includes the training script, so it needs no separate GitHub token.

3. Run the cells in order and mount Google Drive when prompted. The setup cell saves the compressed Food-101 archive to `My Drive/food101_project/food-101.tar.gz` on the first run. It can save an archive already downloaded in the current runtime. On a new runtime, it copies the cached archive from Drive and extracts it to local Colab storage. If you already have an extracted `food-101` folder in `My Drive/food101_project`, the notebook can also reuse it. The notebook runs the copy of `train.py` included in the branch you opened.

4. Follow the metrics and elapsed time printed after each completed epoch. Set `PRINT_BATCHES = True` in the experiment cell to show one progress bar per epoch. The bar counts completed training and validation batches toward a combined total. The setting defaults to `False`. After both models finish, the notebook prints their total training and validation times separately. These times exclude setup and downloads.

5. Review the run settings, per-epoch metrics, and best epoch for each model in the notebook. Run the optional plot cell to compare validation accuracy and macro F1. Compare the metrics with Table II in `Food101_Midterm_IEEE.pdf`.

By default, Colab writes training run files to `My Drive/food101_project/runs`. Each completed epoch updates `last.pt` with the state needed to resume. Use `best.pt` for evaluation of the epoch with the highest validation macro F1. Set `SAVE_CHECKPOINTS = False` for a metrics-only run and use the notebook tables to review the results.

### Resume training

In Colab, set `EPOCHS` to the **total** epoch target and use `RESUME_FROM` to select the checkpoint. For example, to train only the CNN for five more epochs after epoch 15, set `EPOCHS = 20` and enter `RESUME_FROM = {'cnn': '/content/drive/MyDrive/food101_project/runs/<run>/last.pt'}` in the experiment cell.

For a local run, use `python train.py --resume runs/<run>/last.pt --epochs 20`. Supply `--data` if the dataset lives outside `./data`. Resuming restores the saved training settings, optimizer, split, and metric history. It writes to a new run directory. An interruption during an epoch resumes from the previous completed epoch. Older `best.pt` files can be used for evaluation and lack the state required by `--resume`.

To change only the learning rate on resume, use `LEARNING_RATES = {'cnn': 0.0005}` in Colab or add `--lr 0.0005` to the local resume command. The override is applied after restoring the optimizer state. Omit the override to use the rate stored in `last.pt`.

### Save notebook changes to GitHub

1. In Colab, choose **File → Save a copy in GitHub**. Select the repository and target branch, keep the path `Food101_Midterm_Run_in_Colab.ipynb` to update the existing notebook, and enter a commit message.
2. For team changes, save to a feature branch and open a pull request. Pull the latest branch changes before editing the notebook locally.

When you update `train.py`, copy its contents into the notebook’s **Prepare the training script** code cell below the `%%writefile` line and commit both files together. The unit tests check that they match.

### Run locally

For local runs, use Python 3.11 or 3.12. Install the dependencies, then run the two pilot models from the repository root. The first run downloads Food-101 if it is missing, and ResNet-18 downloads pretrained weights if they are missing. The script saves metrics and checkpoints under `runs/` by default. Add `--no-save` to print results without writing run files. Add `--print-batches` to show a batch progress bar for each epoch.

```bash
python -m pip install -r requirements.txt
python train.py --model cnn --epochs 1 --seed 42 --batch-size 32 --max-train-per-class 10 --max-val-per-class 5
python train.py --model resnet18 --epochs 1 --seed 42 --batch-size 32 --max-train-per-class 10 --max-val-per-class 5
```

Run the software tests with synthetic inputs without downloading Food-101:

```bash
python -m unittest discover -s tests -v
```

These tests check software behavior. The pilot table reports performance on real validation images.
