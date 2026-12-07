# API guide

All point arrays use metre-valued canonical `(right,forward,up)` coordinates unless a function is explicitly named as a dataset/native conversion. J is configured sampled points; Q is query capacity. Targets are dictionaries with `points[L,J,3]`, boolean `valid[L,J]`, `visibility[L,J]`, sequence/frame/scene identity, optional projection and native metadata.

| Module / callable | Inputs | Outputs / behavior |
|---|---|---|
| `common.load_config` | YAML path | Recursively merged dictionary; include paths relative to YAML |
| `common.write_json` | destination, JSON-compatible object | Strict finite JSON; parents created |
| `common.digest/file_digest` | record object / file path | SHA256 provenance string |
| `common.device_for` | auto/cpu/cuda string | Torch device, CPU fallback only for auto |
| `datasets.build_dataset` | resolved config, partition name | Correct manifest-backed dataset; augmentation only for train |
| `datasets.collate` | image/target tuples | Stacked image tensor and variable-length target list |
| `OpenLaneDataset.parse` | manifest record | Canonical lane arrays, raw visibility, K, native metadata |
| `ONCEDataset.parse` | manifest record | Camera-to-canonical lanes, annotated-point visibility, K and provenance |
| `ApolloDataset.parse` | manifest record | Ground-to-camera canonical lanes, visibility, K, inverse transform |
| `LaneDataset.__getitem__` | index | Normalized `[3,H,W]` RGB and sampled target dictionary |
| `transform_points` | Nx3 points, 3×3 or 4×4 transform | Transformed Nx3 coordinates |
| `letterbox` | PIL RGB, target H/W, optional K | Padded PIL image, adjusted K, affine image transform |
| `resample_lane` | Nx3, N visibility flags, forward grid | J×3 samples, J valid flags; no supervised extrapolation |
| `photometric` | PIL RGB and augmentation config | Appearance-modified RGB image |
| `image_tensor` | PIL RGB | ImageNet-normalized float RGB tensor |
| `ground_to_canonical` | camera height and pitch radians | Benchmark-convention 4×4 transform |
| `split_sequences` | official train/eval records, fractions, seed | Four disjoint sequence record lists |
| `save_splits/assert_disjoint` | partitions/path(s) | Immutable CSV+JSON output / overlap exception |
| `index_partition/prepare` | dataset config and official split | Actual available pair records / persisted splits and statistics |
| `Lane2DDataset` | image root, labels, schema, resolution | Normalized image plus binary 2D mask; no 3D output |
| `Backbone` | normalized RGB | Three hierarchical features; explicit cached-weight provenance |
| `Backbone.set_frozen_stages` | count 0..5 | Freezes stem/stages or unfreezes parameters, updates train mode |
| `FPN` | hierarchical features | Configured levels of equal-width multiscale features |
| `LaneQueries` | batch size | `[B,Q,J,D]` queries and `[B,Q,J,2]` image references |
| `DeformableCrossAttention` | queries, references, FPN maps | Per-point weighted multiscale feature update |
| `DecoderLayer/LaneDecoder` | query/reference/features | Residual self/cross-attention refinement, optional checkpointing |
| `DeterministicHead` | refined point features | Existence/visibility logits and normalized coordinate regression |
| `ProbabilisticHead` | same | Above plus three positive normalized Laplace scales |
| `LaneModel.forward` | `[B,3,H,W]` RGB only | Physical and normalized means/scales plus probabilities/logits |
| `focal_loss` | binary logits and labels | Stable scalar focal loss |
| `laplace_loss/masked_l1` | means/scales/targets/valid flags | Scalar valid-coordinate NLL or absolute error |
| `visibility_loss` | matched point logits and annotation masks | Mean BCE |
| `match_lanes` | single-image predictions, target, coordinate scale/offset, optional candidate IDs | Detached Hungarian query/target index tensors |
| `project/projection_loss` | physical means, camera matrix, optional measured UV/mask | UV/depth or visible-positive-depth projection loss |
| `smoothness_loss` | samples and validity | Consecutive-valid second differences |
| `LaneLoss.forward` | batch outputs and variable target list | Weighted scalar total and per-term tensors |
| `normalized_residual` | matched physical means/scales/GT and valid mask | Visible scalar residual array; rejects invalid predictions |
| `aggregate_scores` | matched-lane records, scope | Point/lane/sequence ID-to-score dictionary |
| `conformal_quantile` | nonempty nonnegative scores, alpha | Conservative kth order statistic or infinity |
| `ConformalCalibrator.fit` | records and provenance | Fitted artifact with scores, quantiles, counts |
| `ConformalCalibrator.quantile/save` | alpha / destination | Numeric q / strict JSON artifact |
| `fit_scenarios` | records, alphas, minimum eligible sequences | Global and eligible scenario artifacts |
| `prediction_intervals` | means/scales, nonnegative q | Lower/upper physical tensors; infinity preserved |
| `selective_prediction` | single-image probabilities, means/scales, q, fixed thresholds | Accepted/uncertain/background masks, intervals and width metadata |
| `load_model/predict` | trusted checkpoint/device / model and images | Frozen checkpoint-configured model / outputs |
| `export_prediction` | path, prediction, optional selection/metadata | Strict canonical JSON; separate means/scales/intervals |
| `benchmark_record` | prediction, dataset name, native target metadata | Correct native coordinate/schema record; category limitation explicit |
| `seed_everything/seed_worker` | integer seed / worker index | Python/NumPy/Torch deterministic setup |
| `make_optimizer/make_scheduler` | model/config / optimizer, update counts | AdamW / update-based warmup cosine scheduler |
| `save_checkpoint/load_checkpoint` | trusted path and model/training state | Atomic save / restored model, optimizer and optional RNG |
| `fit` | config, seed, optional resume or 2D warm start | Training+validation, best checkpoint path |
| `validate` | model, loader, criterion, device | Image-weighted mean loss dictionary; no optimization |
| `dataset_for_checkpoint` | evaluation config, checkpoint metadata, partition | Sampling/preprocessing-bound dataset and leakage-checked config |
| `collect` | frozen model, dataset, config, optional corruption/calibration/export path | Matched geometry records, miss/query/selection counts and exports |
| `run_calibration` | checkpoint, config, destination, scopes/alphas | Immutable independent-sequence artifact |
| `summarize/run_evaluation` | records/config / checkpoint+dataset+calibration | Explicitly custom diagnostic reports and lane CSVs |
| `run_inference` | RGB image/checkpoint and optional calibration | Batch-one prediction plus optional selective result and archive |
| `geometric_errors/chamfer_distance` | matched points/masks | Per-axis MAE, 3D error / symmetric mean unsquared custom Chamfer |
| `uncertainty_metrics` | means/scales/GT/mask/q/nominal | PICP, mean width, physical NLL and simultaneous event |
| `risk_coverage` | matched-lane errors and uncertainties | Tie-aware threshold curve and right-step AURC |
| `bootstrap_mean/paired_permutation/summarize_seeds` | independent sequence values / aligned maps / seed-run values | Explicitly identified intervals and two-sided paired p-value |
| `corruption` | condition, severity, seed | Reproducible image-only stress-test callable |
| `measure` | model, resolution, warmups/repetitions | Batch-one timing, parameters, memory and labelled partial FLOPs |
| `run_official` | official tokenized command, working directory | Checked external official stdout; no custom substitution |
| `visualization.plots.*` | actual archives, projection matrices or logs | Consistent labelled PNG/PDF/SVG figures |

CLIs expose these through argparse `--help`. Errors are explicit for missing data, unsupported annotation shapes, query overflow, invalid scales, empty scores, split leakage, mismatched checkpoint artifacts and unsafe export-relative paths. Optional supervision is validated before activating its loss. Checkpoints use trusted pickle-backed training state; canonical prediction/calibration outputs are JSON.
