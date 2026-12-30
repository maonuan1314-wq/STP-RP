# Data and reproduction map

## Source files

| Output | Files under `data/` | Script or interpretation |
|---|---|---|
| Figure 1, Table 1 | Analytical construction | `figures/draw_fig01.py`, `Fig01_STP_Framework_Final.pdf`, and `stp_rp/projections.py` |
| Table 2 | `dataset_config.csv` | `configs/audio_folds.csv` and `configs/har_subjects.json` |
| Table 3 | `MAIN_RESULTS.csv`, `SUPERVISED_COMPARISON.csv` | Main `d` specified by `dataset_config.csv` (`Identity` uses `D`) |
| Figure 2 | `SVM_COMPRESSION_RESULTS.csv` (`SUPERVISED_CURVES.csv` cross-check) | `figures/draw_fig02.py`, `Fig02_Ratio.pdf` |
| Figure 3, Table 4 | `BLOCK_SUMMARY.csv`, `BLOCK_RESOURCES.csv` | `figures/draw_fig03.py`, `Fig03_Block_Length.pdf` |
| Figure 4 | `MLP_COMPRESSION_RESULTS.csv` (`MLP_MAIN_RESULTS.csv` cross-check) | `figures/draw_fig04.py`, `Fig_MLP_Compression.pdf` |
| Figure 5 | `CPU_B128_SUMMARY.csv`, `CPU_B128_medians.csv`, `CPU_B128_rounds.csv` | `figures/draw_fig05.py`, `Fig04_CPU_Latency.pdf` |
| Figures 6–7, Table 5 | `STM32_RESULTS.csv`, `STM32_deployment.csv` | `figures/draw_fig06.py` and `figures/draw_fig07.py`, `Fig05_STM32_Latency.pdf` and `Fig06_STM32_Flash.pdf` |

## Benchmarks and protocol

Obtain benchmark data from the original distributors under their respective terms. This directory stores aggregate metrics and per-model evaluation records, omitting raw images, audio recordings, sensor samples, and sample-level predictions.

* [Fashion-MNIST, Xiao et al.](https://github.com/zalandoresearch/fashion-mnist) uses row-major grayscale pixels divided by 255. The official 60,000-sample training set is partitioned via class-stratified splitting (seed 42, `configs/fashion_order.npy`) into 54,000 training and 6,000 validation examples, with 10,000 official test examples.
* [AudioMNIST, Becker et al.](https://github.com/soerenab/AudioMNIST) uses the official five speaker-independent folds in `configs/audio_folds.csv` (36 training, 12 validation, and 12 test speakers per fold). Each utterance is represented by 100 consecutive frames of 32-dimensional MFCCs concatenated in temporal order (`D = 3,200`), standardized using training-fold statistics.
* [UCI HAR, Anguita et al.](https://doi.org/10.24432/C54S4K) uses the 561 published time- and frequency-domain features in their original order, split by subject (`configs/har_subjects.json`) under the CC BY 4.0 license from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

For linear SVM experiments, projected features are standardized using training-set statistics and fitted with `liblinear-multicore` (`-s 2 -B 1 -e 0.0001 -m 4`) using the regularization parameter `C` in `dataset_config.csv`. Supervised projections (`Dense-T` and `STP-Trainable`) are initialized from their Gaussian counterparts and optimized with Adam (batch size 128; learning rates `0.0003` for the projection matrix and `0.001` for the classifier) under the one-vs-rest squared hinge loss with L2 penalty scaled by `1 / (2 C N)`. The checkpoint with the earliest strict minimum validation loss is selected, frozen, and refitted uniformly with a fresh training scaler and LIBLINEAR. For the Fashion-MNIST MLP (`d-128-64-10`), hidden layers apply batch normalization, ReLU, and dropout `0.2`, trained end-to-end with cross-entropy loss, AdamW (`weight_decay = 0.001`), and random horizontal flipping (`p = 0.5`), with batch normalization folded at inference.

## Reading the files

* CSV files use UTF-8 encoding with headers. `D` and `d` denote input and output dimensions, `b` denotes block length, and `rho` denotes `D / d`. `B` denotes bytes and `KiB` denotes 1,024 bytes. Accuracies and macro-F1 scores are reported in percent, and differences are in percentage points.
* `replicates/svm.csv` contains 1,232 linear SVM model records across all three datasets and five output dimensions, and `replicates/block.csv` contains 210 block-length sweep records. For AudioMNIST, `replicates/svm.csv` indexes folds as `0–4` and `replicates/block.csv` as `1–5`; seeds are averaged within each fold first, and the five fold means are averaged with equal weight (sample standard deviation computed across fold means). Fashion-MNIST and UCI HAR use seeds `0–4` on their fixed splits, and linear SVM `Identity` uses one deterministic fit per split. `replicates/mlp.csv` contains 180 Fashion-MNIST MLP runs across 36 unique configurations (five seeds each, with `Identity` shared across the five compression-ratio slots).
* For Figure 5 (`batch = 128`), `CPU_B128_rounds.csv` covers the seven projection methods and `replicates/cpu_identity.csv` covers `Identity`. Per-sample latency in microseconds equals `elapsed_ns / inputs / 1000`, summarized by the median over seven timed rounds per model and then the median across models (`Identity` has zero projection time by definition) on a single thread of an AMD Ryzen 7 5800H CPU in FP32.
* For Figures 6–7 and Table 5, `STM32_RESULTS.csv` and `STM32_deployment.csv` merge by `(head, method, board)` across 38 distinct hardware measurements (`replicates/board_models.csv` lists the corresponding ONNX SHA-256 digests). All microcontroller benchmarks use seed 0, FP32 precision, batch size 1, balanced optimization, and split weights in ST Edge AI Core `4.1.0-20732` on `STM32H7S78-DK` (600 MHz) and `NUCLEO-H743ZI2` (480 MHz). Latency and clock cycles are direct on-board graph measurements, and Flash footprint is the compiler estimate.
