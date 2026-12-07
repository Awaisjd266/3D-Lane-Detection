# Experimental protocol

Freeze official split revision, annotation version, independent-sequence mapping, canonical frame, image preprocessing, point range, sampling count and query capacity before comparing methods. Prepare all four partitions, keep official evaluation untouched, and train using only training sequences. Select hyperparameters, checkpoints and selection thresholds with validation. Calibrate once on independent eligible calibration sequences, then evaluate without reusing those labels for method selection.

The experiment runner generates commands rather than running expensive experiments by default. Pass `--execute` only after reviewing the resulting YAML and command JSON. All main configurations use seeds 42/123/2026. Use the same split seed and independent sequence units across configurations; network seeds must not reshuffle the calibration partition.

| Experiment | Executable implementation | Interpretation |
|---|---|---|
| Deterministic baseline | `train.py --model deterministic` | Independent LATR-inspired baseline, not exact official LATR |
| Probabilistic | `train.py --model probabilistic` | Three normalized Laplace scales per point |
| Point conformal | `calibrate.py --scope point` | Pooled point maximum across coordinates; dependence caveat |
| Lane conformal | `calibrate.py --scope lane` | One matched lane/frame score; dependence caveat |
| Sequence conformal | `calibrate.py --scope sequence` | Main eligible-sequence maximum score |
| Scenario conformal | `calibrate.py --scenarios` | Uniform sequence tag, mixed group, global fallback |
| Selection | `infer.py` / calibrated `evaluate.py` | Frozen existence and maximum-width criteria |
| Transfer | `evaluate.py --config configs/once.yaml` | Same checkpoint and sampling, no target retraining; domain shift |
| Appearance robustness | `scripts/test_robustness.py` | Fog/night/brightness/blur/noise/occlusion/compression; metadata scenarios separately |
| Efficiency ablations | `scripts/run_ablation.py`, `-m evaluation.efficiency` | Backbone/depth/resolution/query/sample changes |
| Statistical validation | `scripts/statistical_analysis.py` | Across-seed t intervals, sequence bootstrap and paired permutation |

Report official benchmark detection and geometry from the exact selected kit and commit. Custom distance-gated F1 and Chamfer are diagnostics and must be labelled custom. OpenLane category accuracy is unavailable because the model only predicts existence; category=1 in official export is a schema placeholder. External export alignment and evaluator behavior still require real-data checks. ONCE public test labels are not assumed available.

Report: matched visible lane count, missed lanes, unmatched queries, eligible sequences, no-match excluded sequences, per-axis error, physical NLL, coordinate PICP, mean width, simultaneous sequence coverage, absolute calibration gap, width-risk curve and AURC. The same inference selection code drives acceptance for exports and metrics. Matched-lane risk excludes misses and false positives without ground-truth geometry; do not present it as total driving risk. Scenario quantiles need sequence-wide scenario identity; deployment must supply the same predeclared scenario policy or use global fallback.

For cross-dataset comparisons use the shared camera-centred frame for diagnostics and each dataset's native coordinates for official export. Preserve units and document pitch/height assumptions (none are fabricated for ONCE). Do not apply source-domain conformal guarantees under domain shift; report observed coverage changes and interval widths. Corruption-generated night/fog are synthetic appearance stress tests, distinct from real official night/weather subsets. Curves/intersections/slopes come from real metadata and geometry, not an artificial image corruption.

Sequence bootstrap samples independent sequence-mean risk units with replacement (default 2000 replications) for its mean CI. Across-seed results use sample SD and a Student t 95% interval, requiring at least two runs. The paired sign-flip permutation test requires identical sequence IDs in the two CSVs and a justified symmetric/exchangeable null; it is not appropriate to pair unrelated datasets. Multiple comparisons and limited calibration support need explicit discussion in any manuscript. Empty/single-sequence bootstrap outputs cannot establish useful inferential precision.

Efficiency timing warms up and synchronizes the device around each batch-one forward pass. Report hardware, resolution, repetitions, timing scope and calibration processing time separately. CUDA memory numbers are not available from CPU runs. Torch profiler FLOPs cover supported operations only; full-model FLOPs remain null because grid sampling and other operations are uncounted. Do not publish partial FLOPs as complete FLOPs.

All values must come from run artifacts. `RESULTS_TEMPLATE.md` intentionally has no numerical example performance. The present repository has software verification, not completed scientific experiments.
