# Food-101 Midterm Submission - IEEE Conference Format

**Team:** Cong Le, DJ Brown, Victor Perez  
**Course:** COSC 50523 - Deep Learning, Fall 2026

## Submit / review

- `Food101_Midterm_IEEE.pdf` - **current midterm report**. Compiled in the instructor's IEEE conference format, two columns, two pages including references. Contains the one-epoch Food-101 pilot results.
- `train.py`, `requirements.txt`, `tests/test_pipeline.py` - integrated implementation, dependencies, software tests.
- `Food101_Midterm_Run_in_Colab.ipynb` - Colab pilot execution notebook.

## Food-101 pilot results reported in the report

Each model trained for one epoch (seed 42, batch size 32) with 1,010 actual Food-101 training images (10 per class) and was evaluated on 505 validation images (5 per class). The official test partition was not evaluated.

| Model | Train loss | Validation loss | Validation top-1 | Validation macro F1 | Learning rate |
|---|---:|---:|---:|---:|---:|
| Compact scratch CNN | 4.6764 | 4.5794 | 2.38% | 0.74% | 0.001 |
| ImageNet-pretrained ResNet-18 | 4.6728 | 4.3369 | 9.50% | 7.04% | 0.0001 |

These pilot numbers were taken from the Colab-generated Word results supplied by the team. The original training metrics files (`metrics.csv`, `best_result.json`) and checkpoints were not provided, so they have not been independently audited. Retain/export those files for verification when available; do not confuse the software tests run on mock inputs with the real-image pilot.

## Reproduce the pilot

1. Open `Food101_Midterm_Run_in_Colab.ipynb` in Google Colab and connect a GPU runtime if available.
2. Run cells sequentially. The notebook either loads an existing Food-101 dataset or downloads it.
3. Retain the per-run metrics, configuration, split indices and checkpoints saved to Google Drive.
4. Compare recorded validation metrics against Table II in `Food101_Midterm_IEEE.pdf`.

For local runs, use Python 3.11 or 3.12. Install the dependencies, then run the two pilot models from the repository root. The first run downloads Food-101 if it is missing, and ResNet-18 downloads pretrained weights if they are missing. The script saves metrics and checkpoints under `runs/`.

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
