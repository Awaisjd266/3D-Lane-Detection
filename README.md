# Risk-Calibrated Monocular 3D Lane Detection

Executable PyTorch research framework for **Risk-Calibrated Monocular 3D Lane Detection via Lane-Structured Conformal Prediction**. RGB images are the sole neural-network input. Real labeled 3D lanes supervise training; independent driving sequences calibrate geometric intervals after checkpoint selection.

**Status:** CPU software verification completed, including both backbone/head variants and an end-to-end synthetic fixture run. Real datasets, full training, official benchmark scores, CUDA execution, and publication claims have **not** been validated. See [implementation report](docs/IMPLEMENTATION_REPORT.md), [test output](docs/test_results.txt), and [environment](docs/environment.json). Artificial fixtures are isolated software tests, never dataset replacements or performance evidence.

![Implemented architecture](docs/architecture.png)

## Method and provenance

ResNet-34/50 → three-level FPN → learned lane and point queries → self-attention and multiscale deformable image sampling using `grid_sample` → deterministic or Laplace heads. The probabilistic head predicts existence, visibility, three coordinate means and three positive scales per point. Finite-sample conformal order statistics produce point/lane/sequence ablations; the main sequence variant takes the maximum normalized error across all visible, matched coordinates in one sequence. Selective prediction filters by existence and maximum calibrated width.

This is an **independent LATR-inspired baseline, not an exact LATR reproduction**. It omits LATR's segmentation-derived queries, dynamic ground-plane embeddings, original loss/training protocol, and lane-category head. It uses a common camera-centred coordinate frame rather than the original ground representation. The requested ResNet-50/FPN and default 10 queries/20 samples/2 decoder layers are initial engineering settings. Official LATR's inspected configuration uses different settings, including 20 maximum lanes and 25 longitudinal samples. Dataset preparation checks actual query capacity. Use six layers for full-depth ablations. No published score is attributed to this implementation.

ResNet, FPN, attention, Hungarian matching, Laplace regression, split conformal quantiles, and selective prediction are established methods. The proposed research integration is lane-structured/sequence-maximum geometric calibration and its empirical evaluation; novelty and superiority remain research questions. See [references and source audit](docs/REFERENCES.md).

## Install and verify

Use Python 3.10+ (verified here with 3.12). In a new environment:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/check_environment.py --output outputs/environment.json
python -m pytest tests -v
python tools/smoke_test.py --output outputs/SOFTWARE_SMOKE_NEW
```

For RTX 3090 training, install a CUDA-enabled PyTorch/torchvision pair using the [official selector](https://pytorch.org/get-started/locally/) appropriate to your driver, then install the remaining requirements. The current local verification environment uses CPU-only PyTorch and a Quadro P620 (4 GB); no RTX 3090 is present. A 24 GB card is the intended training target, not a measured memory guarantee. CPU smoke uses 64×96 images and ResNet-34; research configuration keeps 720×960 resolution.

Pretrained ImageNet weights are used **only if cached**. Model construction never starts an implicit download; an absent cache produces an explicit random-initialization warning. Before a research run, fetch the appropriate weights deliberately:

```bash
python tools/cache_backbone.py --backbone resnet50
```

Check `outputs/RUN/workload.json` for `pretrained_loaded`. In this workspace only, the Python environment lives one directory above the project and references an existing local dependency installation. Invoke `..\.venv\Scripts\python.exe` from this folder. That local environment is excluded from the GitHub deliverable; other machines install requirements normally. Exact tested versions are in `docs/environment.json`.

## Real datasets and preparation

No large dataset is downloaded automatically. Obtain licenses and files from the official sources. Set configurable roots in YAML, then run preparation. The expected initial locations are:

```text
data/openlane/images/{training,validation}/segment-.../*.jpg
data/openlane/lane3d_1000/{training,validation}/segment-.../*.json
data/once/data/000000/cam01/*.jpg
data/once/ONCE_3DLanes/{train,val}/000000/cam01/*.json
data/once/ONCE_3DLanes/list/{train,val}.txt
data/apollo/standard/{train,test}.json
data/apollo/sequence_map.json
```

Apollo `raw_file` image paths are relative to its configurable image root. The established ApolloSim benchmark and the newer much larger Apollo Synthetic release must be managed as distinct datasets. `sequence_map.json` must map each Apollo frame to its **independent simulation run**, not an artificial frame-based identifier.

```bash
python scripts/prepare_dataset.py --config configs/openlane.yaml
python scripts/prepare_dataset.py --config configs/once.yaml
python scripts/prepare_dataset.py --config configs/apollo.yaml
python scripts/visualize_dataset.py --config configs/openlane.yaml --partition validation --index 0
```

Preparation indexes actual available RGB/annotation pairs, reports missing pairs, validates annotations and query capacity, partitions official training sequences approximately 85/5/10 by **sequence count**, and preserves official evaluation records. It exports CSV, JSON, and statistics for each partition. It refuses to overwrite existing manifests. Inspect missing-pair reports: incomplete downloads change the evaluated population. Scene tags are preserved when present; unprovided tags remain `unknown` rather than being inferred or fabricated. See [dataset guide](docs/DATASET_GUIDE.md) for coordinates and split controls.

## Train and select

```bash
python train.py --config configs/openlane.yaml --model deterministic --seed 42 --output outputs/deterministic_42
python train.py --config configs/openlane.yaml --model probabilistic --seed 42 --output outputs/probabilistic_42
python train.py --config configs/openlane.yaml --model probabilistic --seed 123 --output outputs/probabilistic_123
python train.py --config configs/openlane.yaml --model probabilistic --seed 2026 --output outputs/probabilistic_2026
```

All optimizer, loss, sampling, preprocessing, and selection parameters are in YAML. Best checkpoint minimizes validation total loss **within one fixed model/loss configuration**. Deterministic and probabilistic total losses are not directly comparable performance metrics. Calibration data is excluded from training and checkpoint selection. Resume requires the same resolved configuration and manifest contents:

```bash
python train.py --config configs/openlane.yaml --model probabilistic --seed 42 --output outputs/probabilistic_42 --resume outputs/probabilistic_42/last_model.pth
```

Epochs, actual optimizer update counts, learning rates, GPU memory/utilization when available, package versions, and full RNG/optimizer states are saved. With one device, `accumulation_steps = effective_batch / micro_batch`; exact divisibility is required. Final incomplete groups are weighted by their real image count. At the default effective batch 32, updates/epoch are `ceil(actual_training_images/32)`. No example dataset count is substituted.

Tune newly introduced weights and existence/width thresholds on validation only. Optional `scripts/tune_selection.py` exports a frozen selection YAML and candidate audit using a declared validation risk target; its proxy uses an uncalibrated 95% Laplace width so calibration labels remain untouched. It is a diagnostic tuning utility, not a risk-control theorem. Default thresholds are unvalidated starting values.

## Calibrate, evaluate, infer

```bash
python calibrate.py --checkpoint outputs/probabilistic_42/best_model.pth --config configs/openlane.yaml --output outputs/calibration_42.json
python evaluate.py --checkpoint outputs/probabilistic_42/best_model.pth --config configs/openlane.yaml --calibration outputs/calibration_42.json --alpha 0.05 --output outputs/evaluation_42
python evaluate.py --checkpoint outputs/probabilistic_42/best_model.pth --config configs/once.yaml --calibration outputs/calibration_42.json --output outputs/external_once
python infer.py --image PATH_TO_IMAGE --checkpoint outputs/probabilistic_42/best_model.pth --calibration outputs/calibration_42.json --output outputs/prediction.json
```

By default calibration saves 90%, 95%, and 99% quantiles. Use `--scope point`, `--scope lane`, or `--scope sequence`, and `--scenarios` for optional grouped sequence calibration. Sequence tags must be declared consistently; mixed-tag sequences use a `mixed` group. Small groups fall back to global quantiles. A single-image deployment defaults to the global quantile unless supplied a predeclared sequence scenario via `--scene`.

Finite-sample quantile: `k = ceil((n+1)*(1-alpha))`; if `k>n`, intervals remain infinite. Strict JSON uses `null` for unbounded endpoints plus an explicit `unbounded` flag, rather than nonstandard `Infinity` tokens. Never interpret null endpoints as zero-width intervals.

For exact interval/score consistency this implementation uses `|gt-mu|/b`, rejecting scales at or below numerical epsilon; it does **not** divide by `b+epsilon` while constructing narrower `q*b` intervals. Positive softplus scales already provide the numerical floor. The mathematical formulation documents this deliberate correction to the requested shorthand.

The sequence-level claim is marginal simultaneous coverage, under exchangeability of **eligible sequences**, for visible annotated geometry of existence-filtered Hungarian-matched lanes. It excludes missed lanes, truncation beyond the sampling range, and sequences with no eligible matches. These exclusions are counted and saved. It is not a detection-recall, conditional-scene, selected-subset, arbitrary-domain-shift, or driving-safety guarantee. Point/lane pooled ablations do not inherit an iid guarantee when frames/lanes within sequences are dependent. Cross-dataset coverage is empirical only.

Custom detection PR/F1 uses distance-gated Hungarian matches and is labelled `custom_*`. Official metrics require the separately installed [OpenLane evaluation kit](https://github.com/OpenDriveLab/OpenLane/tree/main/eval/LANE_evaluation), [ONCE benchmark](https://github.com/once-3dlanes/once_3dlanes_benchmark), or the selected ApolloSim kit. Export formats are provided; the adapter can invoke the official command after export:

```bash
python evaluate.py --config configs/openlane.yaml --checkpoint outputs/probabilistic_42/best_model.pth --output outputs/official_run --official-cwd PATH_TO_OPENLANE_LANE3D --official-command python eval_3D_lane.py --dataset_dir PATH_TO_LABELS --pred_dir ABSOLUTE_PATH_TO_OUTPUTS/official_run/official --test_list ABSOLUTE_PATH_TO_OUTPUTS/official_run/test_list.txt
```

OpenLane exports `lane_lines/xyz` in raw annotation axes with original camera metadata. The existence-only model supplies a **constant category=1 placeholder** required by that schema: do not report category accuracy. ONCE exports `sequence/cam01/frame.json` with camera-coordinate `points`. Real-kit compatibility still requires validation against your chosen official revision; no official evaluator was executable here.

## Experiments and plots

```bash
python scripts/run_all_experiments.py --config configs/openlane.yaml --external-config configs/once.yaml
python scripts/run_ablation.py --config configs/openlane.yaml
python scripts/test_robustness.py --config configs/openlane.yaml --checkpoint outputs/probabilistic_42/best_model.pth --calibration outputs/calibration_42.json
python -m evaluation.efficiency --checkpoint outputs/probabilistic_42/best_model.pth
python scripts/statistical_analysis.py --runs RUN42/lanes.csv RUN123/lanes.csv RUN2026/lanes.csv --output outputs/statistics.json
python -m visualization.cli architecture --output outputs/architecture
python -m visualization.cli training --input outputs/probabilistic_42/epochs.jsonl --output outputs/losses
python -m visualization.cli calibration --input EVAL90/metrics.json EVAL95/metrics.json EVAL99/metrics.json --output outputs/reliability
python -m visualization.cli risk --input outputs/evaluation_42/metrics.json --output outputs/risk_coverage
python -m visualization.cli 3d --input outputs/prediction.json --output outputs/lanes3d
python -m visualization.cli uncertainty --input outputs/prediction.json --output outputs/intervals
python scripts/export_tables.py --inputs EVAL42/metrics.json EVAL123/metrics.json EVAL2026/metrics.json --output outputs/results.csv
python scripts/visualize_failures.py --config outputs/probabilistic_42/config.json --evaluation outputs/evaluation_42 --output outputs/failures
```

Experiment and ablation runners **only generate plans** unless passed `--execute`. They do not invent results. Curves, intersections, uphill/downhill and official weather scenarios need real provided metadata/subsets; synthetic fog/blur/noise do not create those road geometries. PNG (300 dpi), PDF, and SVG figures are generated from supplied prediction/log/metric files. The only provided research figure is the architecture diagram. Real performance charts are unavailable until experiments are run.

Optional 2D pretraining uses `scripts/pretrain_2d.py` with explicit CULane/TuSimple/BDD100K-format annotations and then `train.py --init-backbone PATH`. FoggyLane must declare a supported exported schema. Curved BDD poly2d labels require official tessellation first; unsupported curves fail explicitly. These adapters produce 2D masks only.

## Files, limitations, troubleshooting

Modules are grouped under `models`, `datasets`, `losses`, `calibration`, `inference`, `training`, `evaluation`, `visualization`, `scripts`, `tools`, and `tests`. Main entry points are `train.py`, `calibrate.py`, `evaluate.py`, `infer.py`. Technical details are in [architecture](docs/ARCHITECTURE.md), [equations](docs/MATHEMATICAL_FORMULATION.md), [training guide](docs/TRAINING_GUIDE.md), [experimental protocol](docs/EXPERIMENTAL_PROTOCOL.md), [reproducibility](docs/REPRODUCIBILITY.md), [API guide](docs/API_REFERENCE.md), and [results template](docs/RESULTS_TEMPLATE.md).

If GPU memory runs out, set micro-batch to 1 and accumulation to 32, enable `model.checkpointing`, and use two decoder layers for development. The code never silently changes image resolution. Reduce resolution only as an explicit documented ablation. CPU testing is supported; full-resolution training requires substantial compute. CUDA `grid_sample` backward may be nondeterministic: deterministic mode warns rather than falsely promising bitwise CUDA repeatability. Torch checkpoints must be trusted because resumable training uses pickle-backed state.

The model cannot represent lanes that are not single-valued in camera-forward y, and fixed sampling loses endpoint detail. Dense sampling/endpoint methods are future extensions. No real-world performance, universal coverage, optimal loss weights, exact LATR reproduction, total-model FLOP count, or autonomous-driving safety is claimed. Efficiency reports explicitly distinguish profiler-supported FLOPs from uncounted sampling/normalization operations. See the implementation report for the complete validation boundary.
