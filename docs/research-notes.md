# Industrial Acoustic Anomaly Detection

**Machine learning for predictive maintenance | KAIST AI Convergence Capstone Design (EE435 / AIS406), 2026**

Mohammad Abrar Zahin · Electrical Engineering and Business & Technology Management double major

Industrial equipment can develop faults long before it stops working. This project investigates how to detect abnormal machine sounds using models trained on normal operating recordings, without requiring fault examples during training. I independently carried out the technical research, implementation, experiments, evaluation and verification for my KAIST capstone.

## Results at a glance

| Benchmark | Development (23 machine IDs) | Historical official evaluation (18 machine IDs) |
|---|---:|---:|
| Frozen machine-routed system: ROC-AUC | 99.12% | 97.83% |
| Standardized partial AUC (FPR ≤ 0.1) | 96.71% | 93.65% |
| Earlier single-model system: ROC-AUC | 93.14% | 91.78% |

The final system uses the same frozen routing policy on both cohorts. It achieved 97.8319% flat-ID ROC-AUC on 7,103 official-set recordings spanning six machine types. A separate raw-waveform replay matched the archived official scores exactly. The development cohort was used for validation; these are retrospective benchmark results, not a blind challenge submission or an operational deployment.

[Aggregate benchmark evidence](../results/aggregate_metrics.csv) · [Machine-type routing table](../results/routing.csv) · [Selected source code](#technical-implementation) · [Other engineering and analytics projects: actual source code](https://github.com/abrarzhn/engineering-programming-portfolio) · [Full coursework overview](../PROGRAMMING_PORTFOLIO.md)

## Engineering approach

```mermaid
flowchart LR
    A[16 kHz machine audio] --> B[Acoustic features and learned representations]
    B --> C[Normal-only reference banks]
    B --> D[Query embeddings]
    C --> E[Distance, density and classifier scores]
    D --> E
    E --> F[Per-ID calibration]
    F --> G[Fixed machine-type score routing]
    G --> H[Anomaly score]
```

- Normal operating data: constructed disjoint fitting, validation and calibration partitions, verified recording identities, and guarded against unintended overlap.
- Representation learning: investigated masked spectrogram prediction, machine-ID classification, waveform augmentation, attention and mixture-supervised learning. Compared learned and pretrained audio representations.
- Machine-aware inference: combined complementary scores using a frozen, six-type routing policy with 20 weighted terms.
- Evaluation and reliability: implemented AUC/pAUC calculation, chronological controls, score calibration, checkpoint and manifest hashing, and independent score-file checks.

## What the experiments demonstrated

| Investigation | Finding |
|---|---|
| Controlled augmentation and attention | In a two-seed short-run experiment, waveform augmentation improved official AUC by 6.35 percentage points; efficient channel attention added another 0.46 points. |
| Normal-data coverage | At a matched 40,000-update budget, increasing fit examples from 5,232 to 31,383 improved mean development AUC by 4.00 points and official AUC by 0.72 points. The improvement was not uniform across machine types. |
| Masked prediction and residual timing | Normal reconstruction improved substantially, but none of 29 residual-scoring/fusion variants outperformed the released reference. Shuffling temporal order produced nearly identical AUC. |
| Domain shift | A separate DCASE 2022 experiment trained only on its normal data and evaluated source–target mixing. Improvements involved tradeoffs across domains. |

These controls informed the engineering decisions rather than treating every additional model as an improvement.

## Technical implementation

This public portfolio edition contains selected, unchanged components from the research codebase, with synthetic-data tests and aggregate evidence. It does not contain the complete private runner, datasets, weights, clip-level predictions, labels or course materials.

| Code | Purpose |
|---|---|
| [anomaly_detection/](../anomaly_detection/) | Guarded masked CNN, audio feature preparation, fit/split controls, training, export, residual aggregation and evaluation |
| [advanced_research/](../advanced_research/) | Mixture-supervision objective implementation, RMS-matched mixing controls and audio/acoustic diagnostics |
| [competitive/](../competitive/) | Normal-reference distance and density scores, calibration, local score aggregation and policy integrity checks |
| [course_submit/core.py](../course_submit/core.py) | Manifest and score-file validation primitives |
| [tests/](../tests/) | Synthetic cases for calibration, leakage safeguards, label/score joins, ranking metrics and chronological controls |

### Run the portable CPU checks

Python 3.12 is recommended. The scoring and evaluation checks require no recordings or model weights.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m unittest discover -s competitive -p 'test_*.py' -v
```

The original 24 scoring/evaluation tests passed during preparation of this public portfolio. The expanded portable suite additionally tests acoustic features and the new waveform example. The optional audio and neural-network examples require compatible PyTorch and SoundFile installations; those tests are included but were not rerun in the portable preparation environment. After installing those packages, use `python -m unittest discover -s advanced_research -p 'test_*.py' -v`.

Exact reconstruction of the reported benchmark scores requires the original authorized data, frozen encoder/checkpoint assets, normal reference banks and inference manifests. The source excerpts and aggregate results here do not alone reproduce the complete system.

## Attribution and research practice

This work builds on DCASE 2020 Task 2, STgram-MFN, MobileFaceNet, ArcFace, ECA, PerMix, BEATs and EAT, as well as standard nearest-neighbor and density scoring methods. The contribution is their controlled implementation, integration, comparison and verification, not a claim that the published methods are new. My work included AI-assisted coding, experimental orchestration and verification, as disclosed in the original course documentation.

- [DCASE 2020 Task 2](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds)
- [STgram-MFN reference implementation](https://github.com/liuyoude/STgram-MFN)
- [PerMix paper](https://arxiv.org/abs/2610.31434)
- [DCASE 2022 Task 2](https://dcase.community/challenge2022/task-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)

The public edition is for technical and portfolio review. Third-party tools, research methods, data and weights retain their respective terms; those assets are not redistributed here.
