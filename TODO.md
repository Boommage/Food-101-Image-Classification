# Food-101 final report TODO

## 1. Expand the model comparison (partial)

- [ ] Bring at least one of MobileNetV3-Small or EfficientNet-B0 from `originals/train.py` into the active training and Colab evaluation workflow. Run both if time and compute allow.
- [ ] Compare each new model with the Compact CNN and pretrained ResNet-18 using the same Food-101 split and evaluation metrics. Use a comparable training budget for the architecture comparison and record each model's initialization, training settings, and selected epoch.
- [ ] Select checkpoints by validation macro F1, evaluate the selected models on the official test set, and add top-1 accuracy, top-5 accuracy, and macro F1 to the final report. Save the run configurations and metrics alongside the results.

## 2. Compare optimizers and loss settings (partial)

- [ ] Use one of the new models for these experiments if practical, or use an existing model. On the same model and data split, compare AdamW with SGD with momentum and record the learning rate used for each.
- [ ] Compare standard cross-entropy with label-smoothed cross-entropy at a fixed optimizer and learning rate. If the rubric requires distinct loss functions, add a separate loss such as focal loss and compare it with standard cross-entropy.
- [ ] If there is room for another comparison, vary learning rate while holding the architecture, optimizer, loss, and epoch budget fixed. Record all settings and validation results, then summarize the comparisons in the report.

## 3. Add exact model architecture diagrams (missing)

- [ ] Have a team member trace the models from the active training code and Colab notebook. Check the instantiated layers, tensor shapes, and parameter counts against the models used for the reported runs.
- [ ] Draw the Compact CNN and ResNet-18 as implemented, plus any added architecture included in the final comparison. Show the input shape, layer or stage order, channel counts, spatial dimensions, pooling, and the 101-output classifier. Show the residual shortcuts and downsampling paths for ResNet-18.
- [ ] Add the verified diagrams to the final report's methodology section.
