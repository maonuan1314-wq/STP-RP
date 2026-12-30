# Fashion-MNIST deployment

The CPU and STM32 experiments start from 784 FP32 values for each preprocessed image. Compressed models use d = 392, with b = 28 for STP. The model output is a vector of ten scores. The [configuration](stm32_config.yaml) and [original measurements](../data/README.md) record hardware and compiler settings.

## CPU, batch size 128

```sh
python experiments/benchmark_cpu_b128.py --check
```

This exercises all three scopes using synthetic inputs and the three archived SVM examples. To time models trained by the [experiment scripts](../docs/EXPERIMENTS.md), use their run directories. For example, on a host with logical CPU 14 available, run the main configurations as follows.

```sh
python experiments/run_svm_compression.py --data-root datasets/fashion --dimensions 392 --out runs/cpu-svm
python experiments/run_mlp_fashion.py --engine archived-cuda --data-root datasets/fashion --dimensions 392 --out runs/cpu-mlp
python experiments/benchmark_cpu_b128.py --data-root datasets/fashion --models runs/cpu-svm runs/cpu-mlp --core 14 --out runs/timing
```

Omit `--core` or select an available CPU on other hosts. The archived host used an AMD Ryzen 7 5800H. Run in a fresh process. The harness sets CPU math libraries and PyTorch to a single thread. It preloads the first 1,024 validation inputs, warms each timed scope with ten calls and times seven rounds of eight batches. Classifier inputs are projected outside its timer. Both the classifier and end-to-end scopes include argmax. Identity has zero projection time by convention. Times are normalized per example and summarized by medians over rounds, then models. The released runner rebuilds a local ordering of the requested jobs. Use the archived rounds to reconstruct the paper's numbers.

## Export and check ONNX

```sh
python -m pip install -r requirements-deployment.txt
python experiments/export_stm32_onnx.py --projections --out runs/demo-onnx
python -m unittest tests.test_equivalence.Equivalence.test_board_hashes -v
```

The default example produces three full graphs and two standalone STP graphs. Every graph passes the ONNX checker and runs in ONNX Runtime on eight synthetic inputs. The unit test checks the resulting SHA-256 values against the hardware records. The `validation.csv` file contains the digests, relative L2 errors and maximum absolute differences. Use the following form to export a selected model after fitting.

```sh
python experiments/export_stm32_onnx.py --models runs/cpu-mlp/fold0_STPTrainable_d392_b28/model_0.pt --out runs/mlp-onnx
```

The exporter retains the shared matrix as a single initializer. The SVM graph includes the training mean, scale, weights and intercept. The MLP graph uses three affine maps with folded batch normalization and two ReLU activations. A standalone supervised projection in the board tables uses the corresponding SVM-trained weights. Weights learned with the MLP can differ.

## Hardware protocol

1. Select the seed-0 model and compare its digest with [board_models.csv](../data/replicates/board_models.csv) or [STM32_RESULTS.csv](../data/STM32_RESULTS.csv).
2. Use the graph as an FP32 single-sample model in ST Edge AI Core 4.1.0-20732, with balanced optimization and split weights. Preserve the fixed input shape `[1,784]`, opset 13 and IR version 8.
3. For the STM32H7S78-DK at 600 MHz, measure standalone projections, full SVM graphs and full MLP graphs. For the NUCLEO-H743ZI2 at 480 MHz, measure standalone projections and full SVM graphs.
4. Retain the model hash, environment, measured cycles and graph latency with the estimated compiled Flash. Acquisition, raw data preprocessing and the external argmax are outside the graph timer. Distinguish standalone graph latency from layer time within a complete model.

Export and numerical checks run locally. The scripts do not contact a board service. A fresh device measurement requires access to the corresponding hardware and toolchain.
