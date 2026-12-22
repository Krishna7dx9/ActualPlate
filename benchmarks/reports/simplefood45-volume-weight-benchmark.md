# SimpleFood45 Volume and Weight Estimation Benchmark

## Purpose

Evaluate the end-to-end ActualPlate image-analysis pipeline against the ground-truth volume and weight labels in the SimpleFood45 dataset.

This benchmark measures the combined result of:
- Food recognition and density estimation.
- Vision-based geometry and volume estimation.
- Estimated food mass derived from volume and predicted density.

It is not a food-recognition-only benchmark.

## Preliminary result

The initial OpenRouter-backed Gemini 3.8 Flash run completed successfully for all three evaluated images.

| Metric | Preliminary result |
|---|---:|
| Images evaluated | 3 |
| Successful requests | 3 / 3 |
| Volume MAPE | 23.88% |
| Volume coverage | 100% |
| Weight MAPE | 18.82% |
| Mean end-to-end latency | 16.95 s |
| Median end-to-end latency | 16.73 s |

These are preliminary results from a three-image pilot. They must not be interpreted as representative dataset-wide accuracy or production performance.

## Evaluation definitions

For each image, absolute percentage error is calculated as:

\[
APE = \frac{|prediction - ground\ truth|}{ground\ truth} \times 100
\]

Mean absolute percentage error is the arithmetic mean of the valid per-image APE values:

\[
MAPE = \frac{1}{N}\sum_{i=1}^{N} APE_i
\]

- **Volume MAPE** compares ActualPlate's estimated volume in cm³ with the dataset's ground-truth volume.
- **Weight MAPE** compares estimated mass in grams with the dataset's ground-truth weight. Estimated mass is calculated from the pipeline's predicted volume and predicted food density.
- **Coverage** is the percentage of evaluated images for which the corresponding metric could be calculated.
- **End-to-end latency** is measured around the HTTP upload request and response handling; it includes backend processing and the Vision Service call.

## Pilot configuration

| Setting | Value |
|---|---|
| Dataset | SimpleFood45 |
| Sample size | 3 images |
| Food-recognition provider | OpenRouter |
| Model identifier | `google/gemini-3.8-flash` |
| Response format | JSON text, parsed by the application |
| Image-analysis endpoint | `POST /upload-image` |

The pilot used the OpenRouter integration that returned successful responses. A later direct Google Gemini API integration produced repeated long-running requests and Cloudflare HTTP 524 responses. Those failed runs are separate experiments and are not included in these benchmark metrics.

## Limitations

1. The sample size is only three images. The results are useful as an initial end-to-end check, not as a reliable estimate of generalization.
2. The available pilot record contains aggregate metrics only. The original per-image CSV and summary JSON have not yet been committed with this report, so individual predictions, class composition, and per-image errors cannot be audited from this repository version.
3. Food-identification accuracy is not reported here because the row-level predictions are not present in the available aggregate record.
4. The benchmark evaluates the complete pipeline. It does not isolate the contribution of the recognition model, density estimates, segmentation, depth estimation, or volume calculation.
5. Weight estimation is derived from predicted volume and density; it is not a direct measurement.

## Reproducibility

The benchmark runner is:

`benchmarks/evaluation/benchmark_simplefood45.py`

The dataset adapter reads the local `ordered_dataset` directory. Set `SF45_ROOT` to that directory before running:

```powershell
$env:SF45_ROOT = "C:\path\to\simple_food_45\ordered_dataset"
$PY = ".\backend\.venv\Scripts\python.exe"

& $PY -m benchmarks.evaluation.benchmark_simplefood45 `
    --run-name simplefood45_openrouter_gemini38 `
    --endpoint "http://127.0.0.1:8000/upload-image" `
    --timeout 360
```

The runner writes a per-image CSV and a JSON summary to `benchmarks/results/`. Keep the raw outputs with published benchmark reports so the aggregate figures can be independently checked.

## Publication status

**Preliminary / three-image pilot.** Do not use these figures as a product accuracy claim. Publish an expanded report after running a documented, representative sample and committing the corresponding per-image CSV and summary JSON.
