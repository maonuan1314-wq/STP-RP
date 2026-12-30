# Release validation

Version 1.0.0 packages the STP-RP operators, experiment pipelines, deployment exporters, and numerical summary tables with portable command-line entry points. The source CSVs under `data/` preserve the reported manuscript metrics. The STM32 hardware records retain the measurement settings, clock cycles, latency, compiled Flash estimates, and ONNX graph hashes. Raw benchmark samples and full checkpoint archives are excluded; instructions for obtaining the three public datasets are provided in [README.md](../README.md#obtain-the-datasets).

## Repository modules

| Directory | Role in reproduction |
|---|---|
| `stp_rp/` | Core `STP-Gaussian` and `STP-Trainable` operators, baseline random projections, classifiers, resource counters, MFCC extraction, and training routines |
| `experiments/` | Command-line runners for controlled effective-rank theory verification, linear SVM compression and block-length sweeps, Fashion-MNIST MLP training, CPU timing, and STM32 ONNX export |
| `deployment/` | Batch-normalization folding, single-sample FP32 ONNX graph construction (`opset 13`, `IR v8`), and ONNX Runtime numerical equivalence checks |
| `data/` | Summary CSVs and replicate tables backing Tables 2–5 and Figures 2–7 |
| `figures/` | Vector PDF plotting scripts reproducing Figures 1–7 from `data/` |
| `examples/` & `tests/` | Self-contained inference examples and unit tests for operator shapes, resource counts, protocols, and ONNX digests |

## Checks available from the public files

Run `python verify.py` and `python -m unittest discover -v` from the repository root. Install `requirements-deployment.txt` to enable ONNX comparisons.

- Validate the experiment coordinates against 1,232 SVM records, 210 block-length records, and 180 MLP records, and recompute the accuracy and macro-F1 summaries for 108, 18, and 36 groups, respectively.
- Check projection and full-model storage and multiplications against the archived resource columns, independently compare STP with a Kronecker-product reference, and verify batch-normalization folding.
- Reconstruct 48 CPU timing groups and reconcile 38 distinct STM32 board measurements across `STM32H7S78-DK` and `NUCLEO-H743ZI2`.
- Compare the full Identity, STP-Gaussian, and STP-Trainable SVM ONNX graphs and both standalone STP projection graphs against the recorded board SHA-256 digests.
- Replay the seven controlled effective-rank spectra and test the empirical first and second moments against Propositions 1 and 2.

## Verification summary

On the release host, `verify.py` confirmed all 183 numeric entries in Tables 2–5, `figures/reproduce_all.py` regenerated all seven vector PDF figures, and all 84,000 controlled squared-norm ratios matched the theoretical effective-rank variance formula. Numerical results from fresh training on different hardware may vary slightly with device, kernel, thread count, and framework version; see [data/README.md](../data/README.md) for the exact solver and training settings.
