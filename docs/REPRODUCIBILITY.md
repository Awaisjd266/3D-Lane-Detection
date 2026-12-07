# Reproducibility

1. Archive package versions, OS, device, CUDA/driver, git commit, official baseline/evaluator revision, dataset release/licenses and file checksums.
2. Save sequence mapping and immutable split manifests. Review missing-image exclusions and actual lane/query counts. Preserve official evaluation subsets.
3. Train seeds 42/123/2026 with fixed split seed 42. Record any hyperparameter trials using validation only. Check cached pretrained initialization in workload metadata.
4. Preserve best checkpoint criterion and the selected validation epoch. Resume only from trusted local checkpoints; config/manifests and RNG states are restored at epoch boundaries.
5. Freeze checkpoint, matching, thresholds and sampling before calibration. Save checkpoint SHA256, calibration manifest digest, scores, eligible/no-match sequence IDs, quantiles and processing time.
6. Evaluate only untouched sequences, retain prediction archives and unmatched counts, and run exact official kits separately. Keep source-domain and transfer-domain coverage claims distinct.
7. Export figure source data CSV/JSON beside high-resolution PNG/PDF/SVG. Use actual model outputs; no illustrative performance values.

Tests cover annotation schema/axes, nonzero pitch and projection inversion, rounded resize/K updates, visibility gaps, deterministic/probabilistic ResNet-34/50 forward/backward, freezing/checkpointing, Hungarian permutation, empty targets, Laplace gradients and invalid-point masking, finite/infinite conformal order statistics, interval inversion, split integrity, checkpoint/RNG reproducibility, corruption transformations, official-format export axes, optional 2D schema parsing, and an end-to-end CPU fixture pipeline.

CPU repeatability is tested with fixed seeds and frozen BatchNorm. Some CUDA kernels remain nondeterministic under warning mode; CUDA execution was not tested here. Parallel DataLoader worker RNG is seeded; file content changes, platform math libraries and package upgrades can still change results. Manifest hashes identify records, not mutable external file contents.

The local testing virtual environment references existing read-only dependencies in a neighbouring prior workspace through a `.pth` file; this environment is not distributed. Install `requirements.txt` normally on another host. See `environment.json` for the exact tested versions. `test_results.txt` and `software_verification.json` are actual software outcomes and are not scientific accuracy results.
