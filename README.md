# ClimX: physics-guided analog emulator of climate extremes

Emulator of the NorESM2-MM Earth system model for the **ClimX challenge** (NeurIPS 2026 competition track,
Kaggle main track, organized by the Image and Signal Processing group of the University of Valencia with ESA Φ-lab).
From the forcings of an emissions scenario it has never seen (SSP2-4.5, 2015–2100), it predicts the 15 annual
climate-extreme indices of the challenge on the model's 192 × 288 global grid.

**Final result: rnNSE = 0.10429 on the hidden SSP2-4.5 scenario, 75th of 471 teams (top 16%).**
The four official baselines (climatology, MLP, GNN, pattern scaling) score between −0.57 and −0.45.

![Score against the official baselines](figures/0_final_score.jpg)

## The task

The 15 indices cover heat (TXx, SU, TR, WSDI), cold (TNn, FD, ID, CSDI), the growing season (GSL), and rain
(Rx5day, CDD, CWD, R95p, R10mm, SDII). They are computed from daily temperature and precipitation, so an emulator has to
get the daily *distribution* right, not only the mean climate. The score is the region-wise normalized Nash–Sutcliffe
efficiency (rnNSE): per cell, how much of the year-to-year variance of each index the prediction explains, averaged over
the AR6 land regions and the 15 indices.

Training data: the historical run (1850–2014) and three scenarios (SSP1-2.6, SSP3-7.0, SSP5-8.5, 2015–2100), with daily
fields and the annual/monthly forcings (greenhouse gases, aerosol emissions).

## Method

![Method](figures/7_method_diagram.png)

Every year NorESM2-MM actually simulated is a physically consistent sample of daily weather at a known level of global
warming. Instead of generating weather, the emulator **reuses simulated years** and moves them to the target's warming:

1. **Global warming of the target scenario.** Global-mean temperature (GMST) = a + b · EMA(log CO₂), an exponential
   moving average with an 8-year ocean memory, ridge-penalized, fitted on the historical run and the three scenarios.
   Held-out error on full scenarios: 0.15 K (SSP1-2.6), 0.18 K (SSP3-7.0), 0.24 K (SSP5-8.5).
2. **Forced warming level of every simulated year.** Each run's GMST is smoothed by a polynomial (degree 6 for the
   historical run, degree 3 for each scenario, joined to the historical curve in 2014), which removes weather noise.
3. **Analog draws.** For each target year, 1,000 analog years are drawn from the 312 simulated years with a Student-t
   kernel on the difference of warming levels (σ = 1 K for temperature, 0.5 K for rain). Temperature and rain are drawn
   independently, since no index mixes them. Draws are stratified (systematic sampling), which keeps the expectation and
   removes most of the sampling noise. In 2015–2016 part of the draws come from the same year of the three scenarios,
   which all start from the same end-2014 state.
4. **Cell-by-cell temperature shift** (192 × 288, daily):
   - slope d(monthly temperature)/d(warming) per cell and month, shrunk by 0.9;
   - "small gains": a different slope for cold and warm days (per-quantile slopes), and anomalies rescaled with a
     variance that follows warming;
   - local aerosols: a ridge regression of what remains of the forced response on smoothed SO₂ and black-carbon emissions
     (1,500 km smoothing), applied to temperature and, multiplicatively, to rain.
5. **Indices.** The 15 indices are computed on each shifted analog year (Rx5day spans the year boundary), then averaged
   over the 1,000 realizations with equal weights. Identical realizations are computed once and counted as many times
   as they are drawn, which makes 1,000 realizations affordable on Kaggle CPUs.

## Validation

Every change was kept only if it improved a held-out validation, decided with a threshold fixed before the run:

- each scenario held out in turn, the model refitted on the others (SSP3-7.0 is the main criterion, since SSP2-4.5 lies
  between SSP1-2.6 and SSP3-7.0);
- full-resolution truth on a regular subgrid (1 cell in 16), with the same index code as the predictions;
- exact expectations over the kernel weights instead of random draws, so differences are not sampling noise.

**Number of realizations.** The gain saturates around 1,000 (mean validation score of the 3 held-out scenarios):

| Realizations per year | 24 | 72 | 200 | 1,000 | exact |
|---|---|---|---|---|---|
| Validation rnNSE | 0.1279 | 0.1399 | 0.1429 | 0.1435 | 0.1435 |

On the leaderboard, going from 200 to 400 realizations (and full-resolution GMST) moved the score from 0.10342 to
0.10416, and 1,000 realizations to 0.10429.

![Convergence](figures/4_realization_convergence.png)

**Machine-learning models.** Under the same validation, MLP, CNN, GNN, FNO, Transformer, gradient boosting and
Gaussian-process models, and hybrids with the analogs, all scored below the physical analogs.

![Method comparison](figures/5_method_comparison.png)

**Final audit.** Four variants were checked on two disjoint validation subgrids (SSP3-7.0 held out): consistent analog
levels, a greenhouse-gas-driven warming model with two time scales, an extra SO₂ term, and an exact joint aerosol
regression. None reached the +0.001 threshold on both subgrids, so the submitted model was kept.

![Audit](figures/8_method_audit.png)

## Projections for SSP2-4.5

Maps from the emulator's SSP2-4.5 prediction (version 24, leaderboard 0.10342; land only, the area scored).

![Extremes](figures/1_projected_extremes_change.png)
![Tropical nights](figures/2_tropical_nights_2100.png)
![Regional series](figures/3_regional_timeseries.png)

## Running it

`climx_emulator.py` is the full pipeline (also as `climx_emulator.ipynb`). It is written for a Kaggle CPU notebook
(Accelerator: None, Internet: On, Kaggle secret `HF_TOKEN` with a Hugging Face token). The data are downloaded from
the official [`isp-uv-es/ClimX`](https://huggingface.co/datasets/isp-uv-es/ClimX) dataset; they are not included here.

The 12-hour Kaggle limit requires two runs:

1. `PREPARE_ONLY = True` (~5 h): builds the full-resolution historical cache, the percentile thresholds and the monthly
   statistics of the three training scenarios in `/kaggle/working`.
2. Add the output of run 1 as an input and set `PREPARE_ONLY = False` (~9.5 h on 4 CPU cores): streams the
   full-resolution scenarios once and writes `submission.parquet` (86 years × 192 × 288 rows, 15 indices).

Locally, set `LITE_DIR`, `FULL_DIR` and `WORK_DIR` at the top of the script (about 35 GB of disk per raw scenario file).
`rnnse.py` re-implements the leaderboard metric for local validation.

```
pip install -r requirements.txt
python climx_emulator.py
```

The cleaned code was checked against the notebook that produced the final submission: on synthetic data, both give the
same submission file.

## Limitations and next steps

- Global warming is driven by CO₂ alone; aerosols only enter through the local correction. A multi-forcing energy-balance
  model was tested and did not beat it on held-out scenarios, but the GMST error (up to −0.31 K bias at the end of
  SSP5-8.5) remains the main source of error for the warmest years.
- Analogs can only reuse weather that was simulated: the shape of daily distributions is shifted and rescaled, not
  generated, so changes in rain frequency or in the dependence between temperature and rain are only partly captured.
- Other teams reached higher leaderboard scores; comparing with the winners' published solutions is the natural next
  step.

## Acknowledgements and license

Data: ClimX challenge (NorESM2-MM, CMIP6), University of Valencia ISP group and ESA Φ-lab. Index definitions follow the
organizers' xclim-based code. The AR6 land-region mask embedded in the script is the scoring mask of the challenge
(Iturbide et al., 2020). Code released under the MIT license.
