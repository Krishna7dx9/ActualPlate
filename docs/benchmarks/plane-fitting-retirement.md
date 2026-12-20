# Retired supporting-plane volume experiments

This file preserves the purpose and limitations of the executable research
paths removed by ADR-0003. It is a historical index, not an executable
benchmark and not a claim that the experimental paths produced a validated
production estimator.

## Retired estimator and consumers

| Former path | What it tested | Why it is retired |
|---|---|---|
| `vision_service/inference/volume.py` | RANSAC/SVD background support-plane fit, ray-plane intersections and cone-volume integration | Production has no reliable per-image focal calibration or guarantee of a visible planar support surface; this implementation was not the active `/detect` calculation. |
| `benchmarks/ablation/variants.py`, `run.py`, `report.py`, `cli.py` | Nine A–I combinations of predicted/ground-truth depth and masks, focal calibration, dilation and erosion | Every volume variant called the retired estimator. Its orchestration and report therefore had no valid production-calculation target. |
| `benchmarks/ablation/depth_calibration.py` | Sweep depth scale until the plane-fit volume matched ground-truth volume | The inferred scale was conditioned on the same rejected estimator and its plane/camera assumptions. |
| `benchmarks/ablation/formula_audit.py` | Flat-slab and tilted-slab analytic checks, resolution audit and focal exponent | The tests validated a ray/plane formula, not the selected diameter/thickness calculation. |
| `benchmarks/ablation/formula_diagnostic.py` | Compare predicted and GT depth using dataset calibration, collecting plane-fit and ray-height debug statistics | The volume comparisons and debug fields depended on the retired estimator. |
| `benchmarks/ablation/depth_encoding_search.py`, `depth_encoding_test.py` | Fit candidate depth-PNG mappings by matching plane-fit volume to dataset GT volume | The search target depended on the rejected estimator; results could conflate depth encoding with camera and support-plane assumptions. |
| `benchmarks/ablation/background_sample_audit.py`, `plane_sample_dump.py` | Inspect the local/background samples used for support-plane fitting | They existed solely to diagnose the retired plane sample selection and debug contract. |
| `scripts/diagnostics/filter_check.py` | Filter outputs using the old plane-specific debug payload | The debug payload and its height-cap diagnostics are no longer part of the API. |
| `tests/unit/vision/test_volume_math.py`, `test_volume_edge_cases.py` | Tests for the deleted ray/plane estimator | Replaced with tests for the selected active calculator. |
| `tests/unit/vision/test_benchmark_remote_contract.py` variant tests | Prove that variants use independently calibrated focal values and align grids | Removed with the obsolete variants; remote depth/mask contract tests remain. |

## Retained work

- `benchmarks/ablation/mesh_projector.py` remains a mesh-to-depth/mask projector.
  Its command-line interface writes the projected arrays and no longer invokes
  a volume estimator.
- `benchmarks/ablation/mesh_projector_audit.py` retains a direct mesh-volume
  audit using `trimesh`. It does not estimate image-derived food volume.
- The MetaFood3D and SimpleFood45 dataset adapters remain because they support
  other dataset/depth diagnostics. MetaFood3D's normalized PNG depth is an
  ordinal proxy, not calibrated metric ground truth; do not use it to claim
  absolute depth or food-volume accuracy.
- `benchmarks/ablation/depth_quality.py`,
  `depthpro_formula_free_check.py`, and `focal_audit.py` remain independent
  depth or metadata diagnostics; none imports the deleted estimator.
- `ray_decomposition.py` and `ray_decomposition_elevation.py` remain as
  standalone analytic geometry experiments. They do not import the deleted
  estimator and are not connected to production.
- `benchmarks/diagnostic/d0a_report.csv` and
  `docs/benchmarks/BASELINE.md` remain historical records. Their numbers are
  not attributed to supporting-plane fitting by this ADR.

## Results limitation

The repository did not contain result CSVs for the removed plane-fit ablation
suite; `benchmarks/ablation/results` contained only its placeholder file.
The retired scripts' existence documents the questions that were explored,
not a reproducible pass/fail outcome. New accuracy claims must come from a
separate benchmark of the selected production calculator against held-out
physical ground truth.
