# Handwritten Digit Recognition Using CNN
**Experimental report · DigitVision AI · 5 December 2026**

The training and evaluation measurements below are from the original experiment. Sections 12 and 13 describe the application and checks as of 6 December 2026.

The validation-selected model classified **9,923 of 10,000** official MNIST test images correctly, with **105,866 trainable parameters**. Single-image inference averaged **0.270 ms** on one CPU thread after warm-up. The accuracy and latency refer to two separate measurements described below.

## 1. Introduction

Recognizing isolated handwritten digits is a ten-class image classification task. A classroom demonstration benefits from a network small enough to explain layer by layer and fast enough to run locally. This project combines a controlled MNIST experiment with a browser interface that exposes the input preprocessing and the full score vector.

## 2. Research Objectives

Build a CNN from random initialization with fewer than 150,000 trainable parameters. Target at least 98% accuracy on the official test set. Compare a baseline with a lightly augmented training condition using the same validation examples. Measure classification errors by class and single-image forward latency on CPU.

## 3. Theoretical Background

Convolutions share local weights across spatial positions. ReLU introduces nonlinearity, while max pooling reduces spatial resolution. Cross-entropy penalizes low scores for the true class. The optimizer uses gradients from backpropagation to update weights. During inference, softmax maps logits to ten positive values summing to one. These scores have not been independently calibrated.

## 4. MNIST Dataset

Torchvision downloaded the original MNIST IDX resources. Each of the 70,000 images has one grayscale channel and 28 × 28 pixels. A seeded permutation of the original training indices assigned 54,000 images to training and 6,000 to validation. Both experiments used the same examples in each fold. The official test split retained all 10,000 images. The per-class support in the test set ranged from 892 for digit 5 to 1,135 for digit 1. [Split counts and label distributions](../results/metrics/dataset_statistics.json).

![Figure 1. Examples from the training fold, labeled with their target digits.](../results/figures/dataset_samples.png)

*Figure 1. A grid of labeled training examples. Figure 2 gives the actual counts per digit in each split.* [Figure 2. Class distributions](../results/figures/class_distribution.png).

## 5. Data Preprocessing

For MNIST, pixels were divided by 255 and normalized using mean 0.1307 and standard deviation 0.3081. The augmented condition applied independent small rotations, shifts and scale changes to training samples. Validation and test inputs used deterministic normalization. For web input, image processing also handles transparency, light or dark backgrounds, bounding-box cropping and center-of-mass alignment before normalization. [Figure 3. Worked example of the web preprocessing stages](../results/figures/preprocessing_comparison.png).

## 6. CNN Architecture

| Stage | Output per image | Trainable parameters |
|---|---|---:|
| 3 × 3 convolution, 16 filters, padding 1; ReLU | 16 × 28 × 28 | 160 |
| 2 × 2 max pooling | 16 × 14 × 14 | 0 |
| 3 × 3 convolution, 32 filters, padding 1; ReLU | 32 × 14 × 14 | 4,640 |
| 2 × 2 max pooling and flatten | 1,568 | 0 |
| Dense, ReLU and dropout 0.25 | 64 | 100,416 |
| Dense output | 10 | 650 |
| **Total** | **10 logits** | **105,866** |

*Table 1. Architecture verified from PyTorch layers. Float32 weights occupy 423,464 bytes (413.54 KiB). The selected training checkpoint occupies 1,292,538 bytes (1.23 MiB), including optimizer state and resume metadata.* [Machine-generated model description](../models/model_info.json).

## 7. Training Methodology

Both runs started from the same random seed (42) with batch size 64, Adam learning rate 0.001, and cross-entropy loss. A maximum of ten epochs and early-stopping patience of four were configured. Both candidates completed ten epochs. Each candidate retained the first epoch to attain its highest validation accuracy. The selection between candidates used the same criterion. Training time is the sum of the recorded training and validation epoch durations and excludes setup and artifact export.

## 8. Experimental Setup

Windows build 26200, Intel Core i5-13450HX, 15.63 GiB RAM and an NVIDIA GeForce RTX 4050 Laptop GPU with 6,141 MiB of device memory. Training used Python 3.10.11, PyTorch 2.7.1+cu126, Torchvision 0.22.1+cu126 and CUDA runtime 12.6 with driver 581.29. The evaluation ran on CPU. [Recorded environment and package versions](../results/metrics/training_environment.json).

## 9. Model Evaluation

The chosen checkpoint was switched to evaluation mode and run over all test images with gradients disabled. Accuracy is correct predictions divided by the number of images. Precision is the share of predictions of a class that are correct, while recall is the share of actual members of the class recovered. F1 is their harmonic mean. Macro averages weight the ten class scores equally, while weighted averages use the test support of each class. Test loss is the sample mean of cross-entropy.

Single-image CPU latency used one thread, 32 warm-up forward calls, then 256 individually timed-as-a-group forward calls on already normalized tensors. The elapsed time was divided by 256. Image decoding, preprocessing, HTTP, database access and preview generation were outside this benchmark. The website separately reports per-request preprocessing and model time.

## 10. Experimental Results

| Candidate | Selected epoch / total | Validation accuracy | Validation loss at selected epoch | Training time | Parameters | Best checkpoint |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 9 / 10 | 98.9833% | 0.04327 | 26.89 s | 105,866 | 1,292,602 bytes |
| Light augmentation | 8 / 10 | **99.2333%** | **0.03299** | 34.34 s | 105,866 | 1,292,538 bytes |

*Table 2. Candidate comparison on the common validation fold. Augmentation gained 0.25 percentage points, or 15 additional correct validation predictions, at an additional 7.45 seconds for this run.* [Experiment summary](../results/metrics/experiment_summary.csv).

| Final test metric | Measured value |
|---|---:|
| Accuracy | 99.2300% |
| Correct / incorrect | 9,923 / 77 |
| Test cross-entropy | 0.023773 |
| Macro precision / recall / F1 | 99.2183% / 99.2265% / 99.2210% |
| Weighted precision / recall / F1 | 99.2320% / 99.2300% / 99.2297% |
| Mean single-image CPU forward | 0.2703 ms |

*Table 3. Official test metrics for the augmented epoch-8 checkpoint.* [Evaluation JSON](../results/metrics/evaluation_results.json) · [Per-class precision, recall, F1 and support](../results/metrics/classification_report.csv).

![Figure 4. Training and validation accuracy by epoch for the selected augmented experiment.](../results/figures/training_accuracy.png)

*Figure 4. Validation accuracy peaks at epoch 8. The lowest observed validation loss occurs at epoch 10, which illustrates the effect of using accuracy for selection.* [Figure 5. Cross-entropy by epoch](../results/figures/training_loss.png) · [Epoch measurements](../results/metrics/training_history.csv).

## 11. Error Analysis

![Figure 6. Test confusion matrix with actual labels on rows and predicted labels on columns.](../results/figures/confusion_matrix.png)

*Figure 6. The confusion matrix contains all 10,000 test predictions.* The largest directed off-diagonal counts tied at seven each for 7 → 2 and 9 → 4. Actual 9s also became 5s five times and 8s five times. Digit 9 had the lowest recall at 98.12% (19 misses among 1,009 examples). Digit 5 had the lowest precision at 98.45%. [Figure 7. Per-class classification performance](../results/figures/precision_recall_f1.png).

At test index 1232, a true 9 was classified as 4 with softmax confidence 99.69%. The sample has a narrow upper loop and a long vertical stroke in the displayed image. These visible features suggest a possible source of ambiguity, but the observation alone cannot establish why the network chose that class. At index 883 a true 3 was classified as 5 with only 48.43% confidence. The two cases show why a low-confidence warning can identify only some mistakes. [Figure 8. First 25 misclassifications in test order](../results/figures/misclassified_samples.png) · [All errors with indices and confidence](../results/metrics/misclassifications.csv) · [Figure 9. First 25 test predictions](../results/figures/prediction_samples.png).

## 12. Web Application Implementation

The public GitHub Pages demo runs the exported float32 weights in JavaScript and records prediction metadata in IndexedDB on the user's device. The local FastAPI application loads the same trained model in PyTorch and records metadata in SQLite. Both interfaces accept a drawing or an uploaded PNG/JPEG, scale large images before inference and show the predicted digit, ten class scores and four preprocessing stages. The architecture page displays feature maps and the statistics page displays experiment figures. [System design and data flow](SYSTEM_ARCHITECTURE.md).

## 13. System Testing

The current Pytest suite passed **50 of 50 tests**. Checks cover data partitions, reproducible training, checkpoints, preprocessing, model outputs, API responses, feature maps and SQLite. The large-image API cases exercised 24-megapixel uploads. Ruff passed. With the same 100 normalized input tensors, the JavaScript and PyTorch implementations predicted the same class for every image. [Verification results](../viết%20báo%20cáo/kiem-thu/ket-qua.txt).

A separate headless Chrome check exercised a mouse-drawn 7 and an uploaded official MNIST 7 against the trained service. Both returned 7. The check verified undo, clear, intermediate images, feature maps, history, statistics graphics, local Swagger UI, theme switching and mobile viewport layout. Test-created history entries were removed individually. These two interactions demonstrate integration and do not constitute a handwriting accuracy study.

## 14. Limitations

The experiment used one seed and one validation partition. The training-time difference and accuracy gain describe those runs. Photos with shadows, multiple glyphs, textured backgrounds or unusual strokes can depart from MNIST. No independently labeled collection of student handwriting was supplied, so real-world accuracy remains unmeasured. The classifier has no explicit out-of-distribution class. The CPU latency measurement applies to the stated hardware and timing method.

## 15. Conclusion

The two-block CNN met both project criteria on the held-out MNIST test set, exceeding 98% accuracy and remaining below 150,000 trainable parameters. Validation selected the augmented epoch-8 checkpoint. Both the browser demo and the local application expose intermediate data that students can inspect during a demonstration.

## 16. Future Development

A next experiment could collect balanced, labeled handwriting from new writers and report results separately by writer and capture conditions. Repeated seeds would quantify the stability of the augmentation result. Calibration experiments could evaluate whether to change the interface warning threshold before testing on another independent set.

## 17. References

- Torchvision documents the official dataset loader, train/test flags and raw file layout. [Torchvision MNIST](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html).
- PyTorch documents convolution behavior and the logit input to cross-entropy. [Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) · [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
- Scikit-learn defines precision, recall, F1 and averaging options used by the evaluation script. [Classification report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html).
