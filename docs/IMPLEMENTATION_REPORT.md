# Implementation and verification report

Date: 7 December 2026. This report describes an executable implementation and its software validation, not completed journal experiments.

## Delivered

- Independent deterministic and probabilistic RGB-only query-based 3D lane models with torchvision ResNet-34/50, multiscale FPN, learnable lane/point queries, lane self-attention, per-point PyTorch deformable image sampling, FFNs, normalization and checkpointing.
- Physical/normalized three-coordinate means, positive Laplace scales, existence and visibility; proper masked Laplace NLL, background focal supervision, Hungarian matching, BCE, optional L1/smoothness/measured-UV projection losses.
- Separate OpenLane, ONCE-3DLanes and established ApolloSim annotation adapters, canonical coordinate transforms, visibility-preserving sampling, resize/padding/K adjustment, valid flips and appearance augmentation. Actual pair indexing, query-capacity checks, statistics and disjoint sequence manifests.
- AdamW/warmup/cosine training, AMP, exact single-device accumulation including partial groups, validation-selected checkpoints, atomic resumption with RNG/optimizer/scaler/loader state, logs and configuration/package provenance.
- Frozen post-training point/lane/sequence conformal calibration, conservative finite-sample quantiles including infinity, sequence eligibility/missed-lane accounting, optional scenario groups with fallback, checkpoint hashes and split-leakage checks.
- Batch-one RGB inference, calibrated intervals, shared selective prediction, accepted/uncertain/background masks and strict JSON export. Custom detection/geometry/uncertainty/risk metrics are distinguished from the external official-evaluation bridge.
- Reproducible three-seed experiment plans, architecture ablations, cross-dataset evaluation, image corruption stress tests, sequence bootstrap/paired permutation/across-seed analysis, timing/parameter/partial-FLOP measurement, numeric CSV export and failure visualization.
- Optional 2D-only mask pretraining and warm-start adapter. Full README, seven requested technical documents plus API guide, references, report and actual verification evidence. Architecture is provided in PNG/PDF/SVG; plotting CLIs consume actual outputs and never include fictional benchmark values.

## Actual software verification

The test suite passed **38 tests** in the recorded run (see `test_results.txt`). It tests actual Torch forward/backward with both ResNet-34 and ResNet-50 and both heads; coordinate/projection geometry including nonzero Apollo pitch; visibility gaps and masked NaN targets; Hungarian matching; Laplace numerical stability/gradients; optional loss execution; split immutability/leakage; annotation-file indexing; checkpoint/RNG identity; deterministic training/resume; conservative conformal quantiles and interval inversion; official export axes/strict unbounded JSON; corruption and optional 2D schemas; and an end-to-end CPU fixture pipeline. No GPU tests were substituted for CPU results. A separate full default ResNet-50 forward check at 720×960 also passed with finite outputs shaped [1,10,20,3], positive scales, and 28,462,620 parameters; see default_forward.json. This was untrained CPU inference only.

The persistent software-smoke run uses explicitly artificial 64×96 RGB/annotation fixtures, ResNet-34 with a 32-wide two-layer decoder, 3 training images, 1 validation image and 2 calibration/evaluation sequences each. One epoch produces 2 optimizer updates, including a final incomplete accumulation group. Calibration, evaluation and single-image inference run through the same public implementation. Tiny-n high-confidence intervals remain unbounded. The summary is archived as `software_verification.json`; local full artifacts remain under `outputs/SOFTWARE_SMOKE_FINAL`, excluded from publication. Neither their accuracy nor their latency estimates is presented as research performance.

## Environment and availability

Windows 11, Python 3.12; approximately 64 GB RAM, roughly 205 GB available on the workspace drive at inspection. NVIDIA tooling reports a Quadro P620 with 4 GB and driver 573.91 (driver's maximum CUDA API 12.8). An RTX 3090 is absent. Tested Torch is **2.15.0+cpu**, torchvision **0.29.2+cpu**; `torch.cuda.is_available()` is false. `environment.json` records all exact inspected versions and hardware output. Driver CUDA API availability does not mean this Python installation can train on CUDA.

No datasets/checkpoints/configuration existed in the new workspace. A scoped search found a prior workspace's compatible scientific dependencies, which are referenced read-only by the new local virtual environment. Nothing in that prior research source was reused or modified. A network package install attempt timed out; all tests subsequently ran using those existing local packages. No dataset or pretrained weight download occurred. Configured real dataset directories are absent. There was no full-disk exhaustive data search and no claim that the user's other drives contain no datasets.

## Deliberate methodological deviations

1. This is not exact official LATR. Its original segmentation queries, dynamic ground-plane embeddings, grouped/category heads, original sampling/losses and CUDA attention kernels are absent. The requested simpler ResNet-50/FPN/learned-query model is implemented with transparent `grid_sample` attention. Published LATR performance is not claimed.
2. Canonical geometry is camera-centred `(right,forward,up)`, enabling explicit alignment without guessing ONCE height/pitch. Official formats inverse-convert predictions. Real release-specific projection overlays still need inspection.
3. Positive scales are calibrated with the exact `abs(error)/b` denominator to match `mu±q*b`. Scales at/below epsilon fail; adding epsilon only to the score denominator would incorrectly shrink intervals.
4. The main guarantee applies marginally to eligible exchangeable sequences' matched visible geometry. Detection misses and no-match sequences are excluded and reported. Pooled point/lane ablations, selected subsets, scenario fallback and transferred datasets do not receive an unjustified sequence/conditional guarantee.
5. ImageNet weights are cache-only at construction; an explicit downloader is provided. Missing weights log a random-initialization warning and the run records initialization status.

## Unrun validation and remaining work

- Acquire licensed real RGB/3D annotations, verify the exact release conventions against real projection overlays, audit pair exclusions and increase query capacity if actual counts require it.
- Establish actual independent ApolloSim simulation-run sequence identity and verified benchmark split/intrinsics; the code intentionally refuses fabricated sequence partitions.
- Execute full deterministic/probabilistic training, weight/threshold tuning on validation, three seeds, independent calibration, untouched official evaluation, scenario tests and transfer/robustness experiments. No trained research checkpoint or performance result is supplied.
- Install/run the separately licensed official evaluation kits and pin revisions. Official-format exports are software-tested but have not been checked with real kits/labels. OpenLane lane category accuracy is unsupported: category=1 is only a schema placeholder for this existence-only model.
- Validate CUDA/AMP and 24 GB RTX 3090 memory/throughput; single-device CPU execution is the only tested hardware path. Multi-GPU/distributed training and exact original LATR integration are outside this implementation.
- Full-model FLOPs remain unavailable; profiler-supported operation counts are explicitly partial. No partial count is called a total FLOP count.
- Optional BDD100K cubic annotations need official tessellation before the straight-polyline adapter; FoggyLane requires an explicitly declared compatible exported schema. Projection-loss activation needs measured point-corresponding UV labels; the default adapters do not fabricate them.
- Collect real metadata for night/weather/curves/intersections/uphill/downhill subsets. Appearance corruptions do not create road geometry. Real-performance figures, cross-dataset charts, ablation/efficiency tables and failure examples can only be populated from those executed runs.
- Assess endpoint truncation, non-monotone lane topology, fixed-y longitudinal uncertainty, exchangeability, effective sequence sample size, selection bias and multiple comparisons before any paper claims.

These are explicit empirical/optional limitations. The implemented modules are connected and exercised; no experimental result, safety guarantee, optimality claim or official-baseline equivalence is fabricated.
