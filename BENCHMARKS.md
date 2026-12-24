# Batch regression benchmarks

Run these commands from the repository root after [installing Tabtester](README.md).
The scripts use the same model backends as the app. They write results to disk without starting Streamlit.

| Command | When to use it |
|---|---|
| `python -m scripts.benchmark` | Compare models on the bundled Concrete Slump Test dataset or the supported local CSV files. |
| `python -m scripts.benchmark_openml` | Evaluate four OpenML tasks, compare ensemble sizes and score predictive distributions. |
| `python scripts/check_gpu.py` | Inspect installed package versions, CUDA availability and GPU memory. |
| `python scripts/warmup_models.py` | Populate the model cache. The Compose service `model-prefetch` runs this script. |

## Quick start without model downloads

With the Python dependencies installed, run a CPU smoke test using only the bundled CSV and Gaussian process regression.

~~~sh
python -m scripts.benchmark --models gp --device cpu --smoke --out runs/gp-check
~~~

Check `runs/gp-check/errors.json` and open `summary.csv`. Expect one row for each of the three targets. With one split, the standard deviation is undefined. Remove `--smoke` and select a new output directory to run all splits.

## Local datasets

### Docker Compose (PowerShell)

Use the same Compose project as the app to share cached weights. If you configured a project name with `-p`, use it consistently.

~~~powershell
docker compose build tabtester
docker compose run --rm model-prefetch
New-Item -ItemType Directory -Force runs
docker compose run --rm -v "${PWD}/runs:/runs" tabtester python -m scripts.benchmark --out /runs/check --smoke
docker compose run --rm -v "${PWD}/runs:/runs" tabtester python -m scripts.benchmark --out /runs/concrete --curve
~~~

The smoke run uses seed 0. Defaults are native TabICLv2, SDM TabICLv2,
Kumo Small and GP. Use --plan-only to save settings and splits without fitting.
Repeat the same command to reuse successful runs and retry failures. Use a new
output directory after code or checkpoint changes. Keep splits.json and runs/
together and unmodified. Do not run two writers in one directory.

### Optional CSVs and model selection

The bundled CSV contains 103 rows. Use `--concrete` to supply a copy with the same schema.
For additional tasks, place UTF-8 CSVs in `runs/` and pass either or both file options.
Only these predictors are used. Targets must be complete. Keep row order fixed across runs.

| File | Rows | Predictors | Target |
|---|---:|---|---|
| `healthcare.csv` | 1,338 | age, sex, bmi, children, smoker, region | charges |
| `fiat.csv` | 1,538 | model, engine_power, age_in_days, km, previous_owners, lat, lon | price |

For the following comparison prefetch all three Kumo sizes first.

~~~powershell
docker compose run --rm -e KUMO_PREFETCH_SIZES=all model-prefetch
docker compose run --rm -v "${PWD}/runs:/runs" tabtester python -m scripts.benchmark --out /runs/full --healthcare /runs/healthcare.csv --fiat /runs/fiat.csv --models tabicl sdm small medium large gp xgb tuned lgb cat --curve
~~~

TabFM is omitted by default. Only after reviewing and accepting the upstream
non-commercial/non-production terms, prefetch with
`-e PREFETCH_FOUNDATION_MODELS=tabfm -e ACCEPT_TABFM_LICENSE=1` before
`model-prefetch`, add `tabfm` to --models and pass --accept-tabfm-license.
No weights are bundled. Use --device cpu for CPU inference on a CPU-capable
installation. Compose reserves an NVIDIA GPU by default.

### Splits and outputs

- The runner uses 80:20 splits, seeds 0–9 for Concrete and 0–2 otherwise.
  All three Concrete targets and No are excluded from predictors.
  Optuna uses 50 trials. settings.json holds versions, input hashes and defaults.
  Each fit overrides random_state with the split seed and Kumo size with the model ID.
  splits.json records ordered zero-based CSV row positions excluding the header.
- For matching splits, `tabicl_pairs.csv` shows SDM minus native R²,
  absolute prediction differences and wall times. Both use 8 estimators.
  SDM uses its own preprocessing, estimator batches of one, CUDA FP16 autocast
  and the mean of 999 quantiles. Differences include preprocessing and aggregation.
  Timings include first-use overhead. Native and SDM weights must be checked
  separately before attributing any difference to implementation alone.
- `--curve` adds training sets of 10, 20, 40 and 60 rows. Ordered prefixes
  of the original 82 training rows share one 21-row holdout per seed.
  The original 82-row fit is included once.
- metrics.csv and predictions.csv contain individual results. summary.csv
  shows means and sample SD over successful fits. `reference_comparison.csv`
  includes only complete full-size series. Deltas subtract the rounded historical means in
  `scripts/data/reference.csv` from current R². Missing baselines remain blank.
  Historical checkpoints and environments may differ. Use paired runs for controlled comparisons.
  errors.json lists failures and the command exits nonzero on partial failure.
  A single seed has undefined SD. Split repetitions share observations.

## Prediction intervals

Rebuild the application image after updating the source. Keep the same Compose
project to reuse weights from the full comparison. If any Kumo size is missing,
repeat the all-size prefetch above. Run from the project root in PowerShell.

~~~powershell
docker compose build tabtester
docker compose run --rm -v "${PWD}/runs:/runs" tabtester python -m scripts.benchmark --uncertainty --smoke --out /runs/intervals-check
docker compose run --rm -v "${PWD}/runs:/runs" tabtester python -m scripts.benchmark --uncertainty --curve --out /runs/intervals
~~~

For a native CPU installation with all checkpoints cached:

~~~sh
python -m scripts.benchmark --uncertainty --curve --device cpu --out runs/intervals
~~~

Use a fresh directory for each protocol. Point predictions alone cannot
recover intervals. The same inputs, row order and split seeds reproduce the
holdouts. With --uncertainty the default models are small, medium, large, gp.
Without --curve only the 82-row Concrete condition runs. With --curve the
expected Concrete totals are 600 fits, 12,600 predictions and 180 summary rows.
Use --models small medium large for a separate Kumo-only run, or append
--healthcare and --fiat with paths as above for the two general datasets.
Use --smoke in its own output directory. Retry partial runs with identical options.

### Reading the output

- predictions.csv adds median, predictive_sd and lower/upper endpoints at
  50%, 80% and 90%. The original predicted column is the mean.
  Predict New Rows offers the same columns for these regression backends.
- Kumo uses the mean and population SD of 999 quantiles. SD is approximate.
  Ordered quantiles q250/q750, q100/q900 and q050/q950 give central intervals.
  Only derived statistics are retained.
- GP uses the conditional normal distribution of a future observation given
  fitted hyperparameters. Variance includes fitted observation noise. Jitter
  stabilizes the training covariance only. Bounds are in original units with
  no clipping or post-hoc recalibration.
- interval_metrics.csv has one row per split, model, target, training size
  and nominal level. interval_summary.csv averages splits equally. coverage
  is the fraction inside inclusive bounds. coverage_gap is observed minus
  nominal as a fraction. coverage_sd is sample SD across splits.
- width is average upper minus lower. interval_score is average width plus
  2/alpha times the distance outside the interval, where alpha = 1 - level/100.
  Lower is better at the same target and nominal level.
- width_error_rho is the mean of within-split Spearman correlations between
  width and absolute point error. Constant vectors yield missing correlations.
  rho_runs counts valid splits. GP widths at different levels are proportional.
  mean_MAE and median_MAE compare the two point estimates.
- Check errors.json and runs before comparing. Repeated holdouts overlap.
  Intervals are marginal per target. They provide no joint coverage guarantee.

## OpenML regression tasks

See [dataset sources and attribution](THIRD_PARTY.md). The same cached model weights work with both runners.

| Selector | OpenML task | Rows | Inputs | Target |
|---|---:|---:|---:|---|
| strength | 363625 | 1030 | 8 | ConcreteCompressiveStrength |
| fish | 363698 | 907 | 6 | LC50 |
| super | 363705 | 21263 | 81 | critical_temp |
| airfoil | 363612 | 1503 | 5 | scaled-sound-pressure |

### Native Python

Fetch the tables and official splits once with network access. For offline use, copy the populated `runs/openml/` directory to the target machine.
The benchmark reads the cache offline by default. --fetch downloads missing
files before evaluation. For fully offline inference set HF_HUB_OFFLINE=1
after prefetching model weights. Reuse the same --cache path in all commands.

~~~sh
python -m scripts.benchmark_openml --fetch-only
python -m scripts.benchmark_openml --out runs/openml-check --smoke
python -m scripts.benchmark_openml --out runs/openml-curve --curve 100 300 500 1000 3000
~~~

### Docker Compose (PowerShell)

Prefetch all three Kumo sizes if needed. Skip `--fetch-only` when the data cache is already populated.

~~~powershell
docker compose build tabtester
docker compose run --rm -e KUMO_PREFETCH_SIZES=all model-prefetch
New-Item -ItemType Directory -Force runs
docker compose run --rm -v "${PWD}/runs:/runs" tabtester python -m scripts.benchmark_openml --cache /runs/openml --fetch-only
docker compose run --rm -v "${PWD}/runs:/runs" tabtester python -m scripts.benchmark_openml --cache /runs/openml --out /runs/openml-curve --curve 100 300 500 1000 3000
~~~

### Evaluation options

- Default holdout uses 80:20 splits, seeds 0–2. --repeats changes this.
  --max-train defaults to 3000. --curve adds nested prefixes below the cap
  with fixed test rows. The largest available training size up to the cap
  is always included. --curve alone adds 100, 300, 500, 1000, 3000.
  A run without --curve evaluates only the largest allowed size per split.
- --protocol group holds out 20% of distinct groups. Concrete groups exact
  seven-component mixtures regardless of Age. Other tasks group identical
  feature vectors. No target enters group formation. Group counts and row
  counts differ. The test fraction by row can vary.
- --protocol openml uses the task's ordered train/test partitions. Defaults
  are 3 folds times 10 repeats for strength, fish and airfoil, and 3 folds
  times the first 3 repeats for super. --repeats 10 selects all ten posted
  repeats for super. This protocol ignores --max-train. Only budget=full
  uses all official training rows. The runner evaluates individual models
  directly. It does not reproduce leaderboard bagging, timing or Elo.
- --models defaults to small medium large gp. Add sdm for SDM TabICLv2 at
  8 estimators. --estimators 8 16 applies to Kumo only. GP uses 0 as a label.
  GP runs on CPU through --gp-limit training rows (default 1300). Larger
  conditions omit it. Use --curve 100 300 500 to include GP for super.
  Exact GP has substantial RAM cost for 81 inputs. --batch 256 limits query
  rows per predict call. It does not limit fitting memory.
- --smoke uses only the first split, up to 82 training and 21 test rows.
  --plan-only writes settings, splits and plan without model loading.
  Use distinct --out directories for different protocols, weights or code.
  Repeat a command to resume completed fits and retry failed fits.
- Recommended extra comparisons:

~~~sh
python -m scripts.benchmark_openml --datasets strength --protocol group --out runs/strength-group
python -m scripts.benchmark_openml --datasets strength fish airfoil --protocol openml --repeats 1 --out runs/official-first
python -m scripts.benchmark_openml --datasets super --device cuda --curve 100 300 500 --out runs/super-gpu
~~~

### Outputs

plan.csv lists eligible fits. settings.json records file hashes and software
versions. splits.json stores zero-based row positions. predictions.csv stores
test observations, predicted means, CRPS and distribution summaries.
metrics.csv and summary.csv contain per-split and aggregate point and CRPS
scores. interval_metrics.csv and interval_summary.csv use the [same interval metrics](#reading-the-output).
Full folds of slightly different sizes share budget=full. Metrics are averaged
over splits with equal weight. SD denotes sample standard deviation of R².
Inspect errors.json and the number of successful runs before comparing models.

`estimator_pairs.csv` matches Kumo runs by dataset, split, training size and model size. Differences are
16 minus 8 and time_ratio is seconds_16 / seconds_8. Seconds include fit,
prediction and distribution scoring. The common RNG seed does not guarantee
identical initial ensemble members across different estimator counts.

CRPS is computed from each fit in target units. Lower scores are better. GP uses
the analytic normal score including observation noise. Kumo and optional SDM
use the empirical CRPS of 999 equally weighted quantile values, an approximation
to continuous CRPS. This is mean absolute error against the observation minus
half the mean pairwise absolute difference, computed from sorted values.
Compare within one target and split protocol. The held-out observation enters scoring only.


## Compatibility

Earlier commands using `scripts.report_benchmark` and `scripts.report_extended` still work.
The former keeps `table6_comparison.csv` and its original column names for existing workflows.
The OpenML output retains the numeric `experiment` field for compatibility. Use `dataset` to identify tasks.
