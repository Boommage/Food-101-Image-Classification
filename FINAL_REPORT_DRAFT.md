# Food-101 Classification with a Compact CNN and a Pretrained ResNet-18

Cong Le, DJ Brown, and Victor Perez  
COSC 50523 Deep Learning, Fall 2026

## Abstract

We compared a compact convolutional neural network trained from scratch with an ImageNet-pretrained ResNet-18 fine-tuned for food classification. Both models used the same Food-101 data split and evaluation protocol. On the official test set of 25,250 images, ResNet-18 achieved 79.06% top-1 accuracy, 94.67% top-5 accuracy, and 79.06% macro F1. The compact CNN achieved 45.48% top-1 accuracy, 73.27% top-5 accuracy, and 44.03% macro F1. ResNet-18 led by 33.58 percentage points in top-1 accuracy. The comparison measures the performance of two model configurations that differ in architecture, initialization, and training schedule.

## 1. Introduction

Food classification requires a model to distinguish dishes that may share ingredients, textures, or presentation styles. A dish can also look substantially different across photographs. We asked whether an ImageNet-pretrained ResNet-18 would improve Food-101 classification performance relative to a compact CNN trained from scratch under a shared evaluation protocol. Food-101 provides 101 dish categories and a predefined test split for comparing models. [Food-101 dataset and paper](https://data.vision.ee.ethz.ch/cvl/vision2/datasets_extra/food-101/)

Our follow-up asks how much of ResNet-18's Food-101 performance a smaller pretrained model can retain. EfficientNet-B0 has 4,136,929 parameters with a 101-class output layer, 63.2% fewer than the ResNet-18 configuration. The comparison will quantify the change in test accuracy and macro F1 at that smaller model size. [EfficientNet paper](https://proceedings.mlr.press/v97/tan19a.html)

*[Optional image. Add two visually similar dishes and describe what makes them difficult to distinguish.]*

## 2. Data and methods

Food-101 contains 101,000 images. We split the official training partition into 60,600 training images and 15,150 validation images using a stratified split with seed 42. The official test partition contains 25,250 images. Both models used randomly resized 224 × 224 crops during training. For validation and testing, we resized images to 256 pixels along the shorter side, then took a 224 × 224 center crop. All splits used the same channel normalization.

The compact CNN has three convolution, batch normalization, ReLU, and max-pooling blocks, followed by global average pooling and a 101-class output layer. It has 106,725 parameters. ResNet-18 has 11,228,325 parameters in this configuration. We initialized it with ImageNet weights, replaced its output layer with a 101-class layer, and fine-tuned the network on Food-101. [ResNet paper](https://doi.org/10.1109/CVPR.2016.90)

Both models used AdamW in the initial 20-epoch comparison. The compact CNN started with a learning rate of 0.001, and ResNet-18 used 0.0001. We continued training the compact CNN through epoch 65, using 0.00025 for epochs 51–65. For each model we selected the checkpoint with the highest validation macro F1 and evaluated it on the official test split.

Top-1 accuracy is the share of images for which the highest-scoring class matched the true label. Top-5 accuracy is the share for which the true label appeared among the five highest-scoring classes. Macro F1 averages the F1 score across the 101 classes, giving each class equal weight.

*[Optional diagram. Show the data split, the two training paths, checkpoint selection on validation macro F1, and evaluation on the shared test set.]*

### EfficientNet-B0 follow-up protocol

Notebook Step 4 fine-tunes ImageNet-pretrained EfficientNet-B0 on the same seed-42 training and validation split with the same image preprocessing. Two runs use AdamW, standard cross-entropy, and batch size 32. Only the learning rate differs, at 0.0001 and 0.0003. The higher rate advances if it leads by more than 0.5 percentage points in validation macro F1 after four epochs. Otherwise we continue with 0.0001, the ResNet-18 learning rate. The selected run continues through epoch 16, using 20 training epochs across the two trials. Its highest-validation-macro-F1 checkpoint is evaluated on the same official test set as the historical baselines.

## 3. Results

| Model | Epochs trained | Selected epoch | Validation top-1 | Validation macro F1 | Test top-1 | Test top-5 | Test macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compact CNN | 65 | 62 | 40.69% | 39.44% | 45.48% | 73.27% | 44.03% |
| Pretrained ResNet-18 | 20 | 13 | 74.15% | 74.18% | 79.06% | 94.67% | 79.06% |

On the official test set, ResNet-18 led by 33.58 percentage points in top-1 accuracy, 21.40 points in top-5 accuracy, and 35.03 points in macro F1. For the compact CNN, the correct dish ranked second through fifth on 27.79% of test images. For ResNet-18, it did so on 15.61%. These percentages describe how often the shortlist recovered a missed first prediction.

Within the initial 20-epoch comparison, the compact CNN reached a best validation macro F1 of 28.35% at epoch 17. ResNet-18 reached 74.18% at epoch 13. Extending the compact CNN run improved its best validation macro F1 to 39.44% at epoch 62. The continuation combined additional epochs with a later learning-rate reduction, so their individual effects remain unresolved.

*[Insert Figure 1 from notebook Step 3. Validation top-1 accuracy and macro F1 by epoch, with the selected checkpoint marked for each model.]*

### EfficientNet-B0 follow-up results

*Pending Step 4. Report epoch-4 validation macro F1 at each learning rate, the selected rate and checkpoint epoch, and official test top-1, top-5, and macro F1. Compare the test metrics with the historical ResNet-18 results in percentage points alongside the parameter reduction.*

*[Insert `test_performance_vs_parameters.png` from Step 4. The two panels show official-test macro F1 and top-1 accuracy against parameter count on a log scale. The caption reports the EfficientNet-B0 versus ResNet-18 differences and the 16- and 20-epoch training budgets.]*

*[Insert `efficientnet_validation_learning_curve.png` from Step 4. Both learning rates are shown through epoch 4 and the selected run through epoch 16. The star marks the checkpoint used for the official test evaluation.]*

## 4. Learning curves and error analysis

The compact CNN’s training and validation loss generally declined across the run, with no clear sustained divergence. For ResNet-18, training loss continued to decline while validation loss leveled off and then rose slightly late in training. Validation accuracy stayed near 74%. The ResNet-18 curves suggest mild late-stage overfitting. The original runs support a comparison of training and validation loss and a plot of validation top-1 accuracy. Per-epoch training accuracy and validation top-5 are unavailable for these runs.

*[Insert Figure 2 from notebook Step 3. Training and validation loss by epoch for both models. Add your observation about where each model’s curves begin to flatten.]*

The confusion matrices show which mistakes persisted across the two models. For example, the compact CNN classified 30 chocolate cake images as chocolate mousse, and ResNet-18 made that error on 52 images. The example shows that a model can perform better overall while making more of a particular error.

*[Insert Figure 3 from notebook Step 3. Row-normalized test confusion matrices. Add example images and your observations about what the models may have confused.]*

*[Insert the confusion-pair bar chart or use it on a slide. The five pairs are ranked by their combined count across the two models. Add one observation about an error that persisted across both models.]*

*[Insert the per-class recall difference chart. Use the accompanying table to name classes with the largest gains and losses, and describe how broadly the gains were distributed.]*

## 5. Limitations and follow-up

The two configurations share the data split, preprocessing protocol, checkpoint-selection metric, and official test set. They also differ in architecture, parameter count, weight initialization, learning rate, and total training epochs. A matched comparison of ResNet-18 with random versus ImageNet initialization would help isolate the contribution of pretraining. Repeating that comparison across multiple seeds would show how sensitive the result is to training randomness.

The EfficientNet-B0 follow-up compares trained configurations with different epoch budgets, 16 for the selected EfficientNet-B0 run and 20 for ResNet-18. The four-epoch learning-rate trial measures early validation performance for one seed. Parameter count measures model size in this comparison. Inference latency would require a separate measurement on the target hardware.

*[Add any course-specific limitations, team observations, or experiments you want to pursue.]*

## 6. Conclusion

The pretrained ResNet-18 was the stronger Food-101 classifier in this study. It led the compact CNN on all three reported test metrics, and it reached its selected checkpoint within the original 20-epoch comparison. The results support choosing this ResNet-18 configuration when test accuracy is the priority. A comparison with a randomly initialized ResNet-18 would clarify how much of the improvement came from ImageNet pretraining.

## References

1. L. Bossard, M. Guillaumin, and L. Van Gool, “Food-101 – Mining Discriminative Components with Random Forests,” European Conference on Computer Vision, 2014. [Paper and dataset](https://data.vision.ee.ethz.ch/cvl/vision2/datasets_extra/food-101/)
2. K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” IEEE Conference on Computer Vision and Pattern Recognition, 2016. [Paper](https://doi.org/10.1109/CVPR.2016.90)

## Optional figure ideas for the report and slides

- **Most frequent class confusions.** Use a horizontal grouped bar chart with five true-to-predicted class pairs and counts for both models. Use the same pairs for both sets of bars. The notebook’s full confusion counts supply the data. This is a readable slide companion to the full matrices.
- **Per-class recall gain.** Plot ResNet-18 recall minus compact CNN recall in percentage points for each food class. Sort by difference and include a zero reference line. This shows whether gains span most dishes or cluster in particular classes. Use the notebook’s per-class test table.
- **Accuracy and model size.** If model efficiency is part of the discussion, plot official test top-1 against parameter count on a logarithmic x-axis. Label both model points and report the parameter counts. This figure presents model size alongside accuracy.
