# Industrial Acoustic Anomaly Detection

[![Portable verification](https://github.com/abrarzhn/industrial-acoustic-anomaly-detection/actions/workflows/verify.yml/badge.svg)](https://github.com/abrarzhn/industrial-acoustic-anomaly-detection/actions/workflows/verify.yml)

**Normal-only machine learning for predictive maintenance · KAIST AI capstone, 2026**

Mohammad Abrar Zahin | Electrical Engineering & Business and Technology Management

I independently developed a machine-fault detection system that learns normal acoustic behaviour without requiring fault examples for training. I designed the experiments, implemented and evaluated the models, and verified the final inference and scoring pipeline.

## Results

| Historical benchmark | ROC-AUC | Standardized partial AUC (FPR ≤ 0.1) |
|---|---:|---:|
| Development, 23 machine identities | 99.12% | 96.71% |
| Official evaluation, 18 machine identities | 97.83% | 93.65% |

![Historical official benchmark comparing the earlier model and frozen router](assets/benchmark.svg)

The frozen router uses 20 weighted score terms across six machine types. On the same historical official cohort, ROC-AUC rose from 91.78% to 97.83% and partial AUC from 86.63% to 93.65%, gains of 6.05 and 7.02 percentage points respectively. A raw-waveform replay reproduced the archived scores exactly across all 7,103 official-set recordings. These are retrospective benchmark results, not a blind challenge submission.

[Full-precision results](results/aggregate_metrics.csv) · [Frozen routing policy](results/routing.csv) · [Replay verification](results/verification_summary.json) · [Research details](docs/research-notes.md)

## System design

```mermaid
flowchart LR
    A[Machine audio] --> B[Acoustic features and embeddings]
    B --> C[Normal reference banks]
    B --> D[Query embeddings]
    C --> E[Distance and density scoring]
    D --> E
    E --> F[Normal-only calibration]
    F --> G[Machine-type score routing]
    G --> H[Anomaly score]
```

My central design decision was to use complementary representations and machine-specific scoring instead of assuming one model would perform best on every machine type.

- **Representation learning:** masked spectrogram prediction, classification, waveform augmentation, mixture-supervised learning, and learned or pretrained audio embeddings.
- **Inference:** normal-reference distance, Gaussian density, residual aggregation, calibration and machine-aware score routing.
- **Evaluation:** disjoint split controls, checkpoint and manifest hashing, per-ID AUC/pAUC, and exact score replay.
- **Engineering decisions:** controlled tests of augmentation, normal-data coverage, masked reconstruction and temporal sensitivity informed the final design.

| Selected investigation | Observed finding |
|---|---|
| Waveform augmentation | +6.35 AUC points in a controlled short-run experiment |
| Greater normal-data coverage | +4.00 development AUC points at a matched 40,000-update budget |
| Masked reconstruction | 29 residual-scoring variants did not outperform the released reference |
| Mixture supervision | Matched two-seed TFSTgram development AUC: 92.69% ArcFace → 96.14% PerMix |
| Pretrained representation adaptation | Development AUC: 78.77% frozen EAT → 84.78% tail-3 ArcFace → 88.12% tail-3 PerMix |
| Domain shift | Evaluated separate source-target mixing experiments on DCASE 2022 |

The matched runs use a common split and scoring method within each comparison. These results informed a development-set search covering 8,869 candidate score records, ultimately reduced to the frozen routing policy. The historical official labels had been available during the broader project; the official result is therefore retrospective rather than a claim of generalization to an untouched test set.

## Explore the implementation

| Module | What it does |
|---|---|
| [Model and training pipeline](anomaly_detection/train.py) | Masked CNN, features, training, export and temporal scoring |
| [Normal-reference scoring](competitive/scoring.py) | Nearest-neighbour, shrinkage Gaussian and density scores |
| [Frozen policy checks](competitive/policy.py) | Hash verification and policy integrity |
| [Mixture supervision](advanced_research/losses.py) | Mixture-supervised learning objectives |
| [Evaluation and leakage safeguards](anomaly_detection/evaluate.py) | AUC/pAUC, joins and independent checks |
| [Test suite](tests/test_evaluate.py) | Synthetic evaluation, calibration and controlled temporal cases |

## Run the code

For reviewers, the portable CPU suite requires no recordings, model weights or GPU. It exercises the actual scoring, ranking, calibration, policy checks and two clearly labeled synthetic demonstrations. The waveform demonstration runs generated machine-like signals through the original acoustic feature extraction and normal-reference scoring, with separate normal training, calibration and test sets.

```bash
python -m pip install -r requirements.txt
python scripts/verify.py
```

The suite includes 31 regression tests. To run the demonstrations independently:

```bash
python scripts/demo.py         # embedding-level scoring
python scripts/waveform_demo.py # end-to-end synthetic waveforms
```

For full historical experiments, the original authorized recordings, checkpoint assets, normal reference banks and inference manifests are needed. This repository contains selected source, aggregate results and tests; the data and weights are not redistributed.

## Related work

[Engineering Programming Portfolio](https://github.com/abrarzhn/engineering-programming-portfolio) includes my EdgeForm on-device AI system, embedded SmolLM2 deployment, Qualcomm HTP benchmark, measured optical computing, econometrics and semiconductor simulation. [Full programming coursework overview](PROGRAMMING_PORTFOLIO.md).

Research foundations and original workflow details are documented in [research notes](docs/research-notes.md). Development used AI-assisted implementation and experimental verification.
