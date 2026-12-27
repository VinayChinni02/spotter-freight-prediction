# Freight rate prediction

Estimate the total posted price of a load in USD. The development data cover January–October 2025. The final batch covers November–December. No external data or services are required.

## Reproduce the results

Use Python 3.12. From this directory, place Spotter's four original CSVs under `data/`. Both download names with hyphens and README names with underscores work. Only one copy of the December input is needed.

- `train-test.csv`
- `validation.csv`
- `validation-predictions-template.csv`
- `december-chart-inputs.csv`

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python train.py --data-dir data --output-dir results
python score.py --predictions results/validation_predictions.csv \
  --december-predictions results/data/december_chart_inputs.csv \
  --output-dir scorer_results
```

The tests use synthetic inputs and need no challenge files. For the full run, point `--data-dir` at the download directory if preferred. Keep the output directory separate from the original files. The program writes predictions by matching load IDs, preserving template order. Each prediction is rounded to cents when written.

| Output | Purpose |
|---|---|
| `results/validation_predictions.csv` | 12,000 final predictions for upload |
| `results/data/december_chart_inputs.csv` | Fixed scenario, all 31 dates filled |
| `results/backtest.csv` | Historical metrics, equipment slices and model comparisons |
| `scorer_results/candidate_december.png` | Chart produced by the supplied scorer |

The scorer checks structure, coverage and positivity. Final labels are unavailable. All metrics below are local development results measured before CSV rounding.

## Validation design

`train.py` checks identities, time ordering, route fields and numeric inputs. Each expanding window trains on all preceding months and forecasts the next two months. This keeps whole dates together and mimics the supplied forecast horizon. Each fit estimates its own preprocessing and route history. The backtests guided model development. The September–October results are not an independent blind score.

| Train | Test | Loads | Baseline MAE | Model MAE | MAPE | Median APE |
|---|---|---:|---:|---:|---:|---:|
| Jan–Apr | May–Jun | 9,696 | $201.96 | $84.47 | 3.54% | 1.08% |
| Jan–Jun | Jul–Aug | 9,671 | $135.60 | $84.10 | 3.67% | 1.15% |
| Jan–Aug | Sep–Oct | 9,523 | $135.07 | $84.70 | 3.75% | 1.04% |

The baseline multiplies distance by the median training price per mile for the equipment and mileage band. MAE and RMSE are in dollars per load. MAPE and median APE summarize absolute errors divided by actual price. WAPE divides the sum of absolute errors by the sum of prices. All percentages in the metrics CSV are on a 0–100 scale.

Eight cities are new in the final batch. An additional test removes every January–August row touching eight randomly selected training cities (seed 42), then scores only September–October loads touching them. MAE was $92.99 across 2,516 loads. This is a stress test on a different sample, so the difference from the full test cannot be attributed solely to city novelty.

## How the estimate is constructed

1. **Target.** `model.py` fits ridge regression to log(price / miles). A multiplicative model allows a similar percentage change to have a larger dollar effect on longer routes. Exponentiating and multiplying by mileage gives a positive typical price. This targets central prices and can miss unusually expensive loads.
2. **Inputs.** Smooth B-spline curves capture mileage and weight effects by equipment. Scaled degree-four coordinate terms describe both endpoints and their interactions. Date features include an annual time trend and piecewise linear ramps over the last 10–60 days of each quarter, with equipment interactions. The model is designed for the 2025 horizon.
3. **Index.** A training-only ridge fit on daily mean market indices uses annual and weekly sine/cosine terms. Runs of same-weekday changes exceeding 0.07 identify level shifts. Observed indices enter directly, interact with log mileage, and are compared with the smooth seasonal component. Missing indices use the estimated curve with the last known shifts carried forward. The 31-row chart has no index or coordinates. It uses this same fallback and training-city median coordinates, with only the date changing. The curve cannot anticipate a new shock.
4. **Cleaning.** Negative weights are assumed to have sign errors and converted to magnitudes. Missing or zero weights take the training median. A preliminary ridge fit flags observed prices outside a factor of 1.5 of their fitted price. The main regression and route corrections omit 677 flagged prices in the final fit. The rule is heuristic. No validation rows are removed.
5. **Route correction.** Each directional pickup–delivery pair receives the sum of training log residuals divided by the count plus two. This shrinks noisy route estimates toward zero. Unseen pairs get zero adjustment. The latest MAE was $89.02 without this correction.
6. **Quote comparison.** The relationship between quote signal and price per mile reverses across months. Within a descriptive $1.40–$3.80 per mile window, Pearson correlation was +0.997 in September and −0.994 in October. That window is used only for exploration. Adding the quote improved the latest MAE by about four cents and worsened the earlier two tests. The selected model excludes it. Load IDs are only used to join outputs.

The latest test had 98.33% of estimates within 5% of the observed price, yet RMSE was $627.99. Large misses in the tails remain a risk. A production rollout would need monitoring for rare premiums, seasonal changes and missing inputs.
