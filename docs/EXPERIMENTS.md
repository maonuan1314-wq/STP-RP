# Run the experiments

Commands assume Python 3.11, the packages from `requirements.txt`, a working directory at the repository root and the [upstream files](../README.md#obtain-the-datasets) in `datasets/`. Install a matching CUDA build of PyTorch for the original GPU training path. The checked host used PyTorch 2.5.1 with CUDA 12.1. LIBLINEAR runs on CPU.

## Projection codes

| CLI code | Label | Parameters |
|---|---|---|
| Identity | Identity | Original features |
| RP | Gaussian RP | Dense Gaussian matrix |
| SRP | SRP | Sparse random matrix in CSR |
| SRHT | SRHT | Sign vector, Walsh–Hadamard transform and sampled coordinates |
| TRP | Gaussian TRP | Two Gaussian factors |
| STPFixed | STP-Gaussian | Shared Gaussian matrix |
| DenseT | Dense-T | Jointly learned dense matrix |
| STPTrainable | STP-Trainable | Jointly learned shared matrix |

## Theory

```sh
python experiments/verify_theory.py --draws 12000
```

The controlled experiment uses 28 × 28 matrices of effective ranks 1, 2, 4, 7, 14, 21 and 28. Each realization applies the same 28 × 14 Gaussian matrix to all seven cases. For the squared norm ratio, the mean is one and the variance is $2/(s E(X))$. The script checks the inner product and squared distance of a pair and prints empirical moments. The final column gives the theoretical variance relative to a dense Gaussian projection at the same output size.

## Linear SVM

Print a plan by omitting `--data-root`. These three full commands cover 1,232 fits, including one Identity fit per split. Add `--device cuda` for joint projection training on a supported GPU. Final SVM fitting uses four threads by default.

```sh
python experiments/run_svm_compression.py --dataset fashion_mnist --data-root datasets/fashion --out runs/svm-fashion --include-test
python experiments/run_svm_compression.py --dataset audio_mnist --data-root datasets/AudioMNIST --out runs/svm-audio --include-test
python experiments/run_svm_compression.py --dataset uci_har --data-root "datasets/UCI HAR Dataset" --out runs/svm-har --include-test
```

Use the same inputs for the 210 block-length records. Each dataset uses three values of b and one main output dimension.

```sh
python experiments/run_svm_block_length.py --dataset fashion_mnist --data-root datasets/fashion --out runs/block-fashion --include-test
python experiments/run_svm_block_length.py --dataset audio_mnist --data-root datasets/AudioMNIST --out runs/block-audio --include-test
python experiments/run_svm_block_length.py --dataset uci_har --data-root "datasets/UCI HAR Dataset" --out runs/block-har --include-test
```

For a smaller training and validation run, use the following command.

```sh
python experiments/run_svm_compression.py --dataset fashion_mnist --data-root datasets/fashion --out runs/pair --methods STPFixed STPTrainable --dimensions 392 --seeds 0
```

Further filters include `--blocks` in the block sweep and `--folds 0 1` for AudioMNIST. Runners use zero-based fold numbers. Identity with SVM always uses seed 0. The final classifier uses standardized features, LIBLINEAR solver 2, regularized bias 1 and tolerance 0.0001. The [protocol notes](../data/README.md) specify the training objective and regularization parameters.

## Fashion-MNIST MLP

The original CUDA Graph training code executes five independent seeds together. Run this command for 36 groups and 180 fits. Use a CUDA-capable host with sufficient memory for all five lanes and the augmented feature cache.

```sh
python experiments/run_mlp_fashion.py --engine archived-cuda --data-root datasets/fashion --out runs/mlp --include-test
```

The default portable engine runs one seed at a time and supports CPU execution. It shares the model and selection rule. Its dropout stream, optimization kernels and floating-point reductions can differ from the parallel schedule.

```sh
python experiments/run_mlp_fashion.py --engine portable --data-root datasets/fashion --out runs/mlp-single --methods STPTrainable --dimensions 392 --seeds 0
```

For both types of joint training the epoch cap is 100, the batch size is 128 and patience is 15. An improvement of 0.0001 controls patience. The earliest strict minimum validation data loss determines the selected epoch. The SVM path freezes the initial projected training scaler through joint optimization, restores the selected projection and fits a new scaler and final LIBLINEAR classifier. The MLP path uses two batch-normalized hidden layers. Batch normalization is folded for deployment.

## Interpreting a run

Every run writes `models.csv`, `summary.csv` and a directory per configuration. Each `model_<seed>.pt` contains the projection and classifier state. Trained projections also have epoch histories. Use these portable bundles for [timing or export](../deployment/README.md). Experiment directories are created exclusively so earlier results are preserved.

With `--include-test`, the loader also prepares the official test partition. Checkpoint selection receives training and validation arrays only. The final model is scored on available splits. Omit the flag to leave test samples unread. The figures and `verify.py` always consume the frozen CSVs. Compare a new run with the matching archived configuration before interpreting any differences. AudioMNIST statistics average seeds within each fold and weight folds equally.
