# STP-RP

**Random Projection Based on the Semi-Tensor Product: Reducing Computational and Storage Costs**

[Download results, tables and figures](https://github.com/maonuan1314-wq/STP-RP/releases/download/v1.0.0/STP-RP_results.zip) · [Release v1.0.0](https://github.com/maonuan1314-wq/STP-RP/releases/tag/v1.0.0) · [Experiment guide](docs/EXPERIMENTS.md) · [Data sources](data/README.md) · [CPU and STM32](deployment/README.md)

STP-RP partitions a vector into contiguous blocks and applies the same projection to every within-block coordinate. For input dimension $D=rb$ and output dimension $d=sb$, reshape each row into $X\in\mathbb{R}^{r\times b}$, compute $K^\top X$ and flatten in row-major order. The shared matrix $K\in\mathbb{R}^{r\times s}$ stores $Dd/b^2$ coefficients and uses $Dd/b$ multiplications per input. The Gaussian variant keeps the matrix fixed. The trainable variant learns it jointly with the classifier.

![Block partition, shared projection and downstream classifier](docs/framework.png)

### Main linear SVM results

| Dataset | D → d | b | Identity accuracy | STP-Gaussian | STP-Trainable | STP-Trainable storage | Saving vs. Identity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fashion-MNIST | 784 → 392 | 28 | 83.69% | 83.13% | 84.01% | 19.95 KiB | 45.78% |
| AudioMNIST | 3,200 → 1,600 | 32 | 94.39% | 94.86% | 95.24% | 94.82 KiB | 36.91% |
| UCI HAR | 561 → 357 | 17 | 95.93% | 96.26% | 96.15% | 13.89 KiB | 20.89% |

[Full precision results](data/MAIN_RESULTS.csv) include the five output sizes for each dataset. STP-Trainable reduced total static storage relative to Identity in all 15 settings. Storage includes the projection, applicable scalers and classifier. The [resource code](stp_rp/complexity.py) counts these separately from compiled Flash on a device.

## Check the paper in two steps

From the repository root or the extracted results directory, run the following commands with Python 3.11.

```sh
python verify.py
python -m pip install -r requirements-figures.txt
python figures/reproduce_all.py
```

The first command uses the standard library. It verifies the data and configuration hashes, checks model-level accuracy and macro-F1, reconstructs CPU medians, checks the board records and writes Tables 2–5 under `build/`. The last command draws all seven figures as vector PDFs. The [results ZIP](https://github.com/maonuan1314-wq/STP-RP/releases/download/v1.0.0/STP-RP_results.zip) includes the rendered PDFs, table CSVs, 14 source tables and five supporting record files. No dataset download or fitting is needed for these checks.

## Run the code

Use the full repository for the examples and training scripts. Install into an isolated Python 3.11 environment.

```sh
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 on Windows or source .venv/bin/activate on Linux.
python -m pip install -r requirements.txt
python examples/demo.py
python experiments/verify_theory.py
python -m unittest discover -v
```

The demo uses three synthetic images and the seed-0 Fashion-MNIST weights in [fashion_svm.npz](examples/fashion_svm.npz). Expected class indices for the stripes, disk and gradient are `4, 4, 8` for Identity and `6, 4, 8` for both STP methods. To score your own row-major array, replace `examples/example.npy` below with an array of shape `(N, 784)` or `(N, 28, 28)`. Use uint8 intensities or normalized floats in [0, 1].

```sh
python examples/stp_batch.py examples/example.npy --output stp.csv
python examples/baseline_batch.py examples/example.npy --output baseline.csv
```

## Obtain the datasets

Download each benchmark from its original distributor under its own terms. Raw benchmark samples are excluded from this repository.

| Data source | Directory passed to `--data-root` | Preparation |
|---|---|---|
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | Folder containing the four IDX files, either plain or gzip | Divide grayscale values by 255. Use [the archived row order](configs/fashion_order.npy) to split the 60,000 training rows. |
| [AudioMNIST](https://github.com/soerenab/AudioMNIST) | Repository root containing `data/01/0_01_0.wav` | Follow the [five speaker folds](configs/audio_folds.csv). Compute 100 × 32 MFCC features with training-only normalization. |
| [UCI HAR](https://doi.org/10.24432/C54S4K) | Extracted `UCI HAR Dataset` directory containing `train/` and `test/` | Use the 561 published features and [subject partitions](configs/har_subjects.json). |

See [Experiment guide](docs/EXPERIMENTS.md) for full sweeps, the archived CUDA training path, configuration filters and output fields. Without a dataset path each training script prints its design. The `--smoke` flag runs a small synthetic check. Use new output directories for each run.

```sh
python experiments/run_svm_compression.py --dataset fashion_mnist --smoke
python experiments/run_svm_block_length.py --dataset audio_mnist --smoke
python experiments/run_mlp_fashion.py --smoke
python experiments/benchmark_cpu_b128.py --check
python -m pip install -r requirements-deployment.txt
python experiments/export_stm32_onnx.py --projections
```

## Paper map

| Paper item | Implementation | Records |
|---|---|---|
| Section 3, Figure 1, Table 1 | [Projection](stp_rp/projections.py), [costs](stp_rp/complexity.py), [controlled spectra](experiments/verify_theory.py) | Analytical costs and deterministic Gaussian draws |
| Table 2 | [Dataset loaders](stp_rp/datasets.py) and [configurations](configs) | [Dataset settings](data/dataset_config.csv) |
| Figure 2, Table 3 | [SVM sweep](experiments/run_svm_compression.py) | [Compression grid](data/SVM_COMPRESSION_RESULTS.csv), [SVM runs](data/replicates/svm.csv) |
| Figure 3, Table 4 | [Block lengths](experiments/run_svm_block_length.py) | [Block summary](data/BLOCK_SUMMARY.csv) |
| Figure 4 | [Fashion-MNIST MLP](experiments/run_mlp_fashion.py) | [MLP results](data/MLP_COMPRESSION_RESULTS.csv) |
| Figure 5 | [CPU timing](experiments/benchmark_cpu_b128.py) | [Batch-128 rounds](data/CPU_B128_rounds.csv) |
| Figures 6–7, Table 5 | [ONNX export](experiments/export_stm32_onnx.py) and [deployment protocol](deployment/README.md) | [Board records](data/STM32_RESULTS.csv), [additional projections](data/STM32_deployment.csv) |

[Validation and provenance](docs/VALIDATION.md) distinguishes the archived measurements from software checks. [CITATION.cff](CITATION.cff) identifies this software release. Questions about permission to redistribute or adapt the code can be raised in the repository. Dataset terms remain with their respective distributors.
