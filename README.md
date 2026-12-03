# Stage-resolved probabilistic delamination risk in tapered CFRP laminates

Data and code for the paper

> Z. Yang, J. Yan, P. S. Khoo, M. J. Mohammad Fikry, S. Ogihara,
> *A Stage-Resolved Probabilistic Framework for Delamination Risk Assessment in Tapered CFRP Laminates* (submitted).

The analysis converts measured stress–delamination trajectories of tapered CFRP laminates
(neat, recycled-carbon-fiber and virgin-carbon-fiber interleaved; 8-to-6 and 12-to-8 ply drops)
into the probability that delamination exceeds a threshold *L*<sub>crit</sub> (or that the dropped
plies have separated), and summarizes it by the stress-at-risk indices σ<sub>10</sub>, σ<sub>50</sub> and σ<sub>90</sub>.

## Repository layout

```
data/
  stress_delamination_raw.xlsx           original measurements (one column pair per specimen edge)
  observations_measured.csv              385 measured observations in long format
  observations_with_separation.csv       + 38 terminal dropped-ply separation observations (analysis input)
code/
  parse.py            raw spreadsheet -> observations_measured.csv
  add_separation.py   adds the dropped-ply separation endpoint -> observations_with_separation.csv
  improved.py         cumulative-logit model, interval-censored Weibull analysis, specimen bootstrap
  classical.py        per-threshold penalized logistic regression (helper functions)
  compare.py          per-threshold logistic models: unscaled vs standardized cubic stress features
  quantum.py          quantum-kernel SVC benchmark (exact state-vector simulation in NumPy)
  extra.py            specimen-grouped out-of-fold metrics and threshold-consistency check
  paperfigs.py        all figures of the paper
  paper_vals.py       laminate-system list used by the scripts
figures/              figures as included in the paper
```

Data columns: `mat` laminate system, `spec` specimen, `side` observed edge (Top/Bottom),
`idx` loading-state index, `s` applied stress (MPa), `L` delamination length (mm).
In `observations_with_separation.csv`, rows with `L = 1e6` mark dropped-ply separation at the
final recorded stress of each edge trajectory.

## Reproducing the results

Python 3.10 or later. Install the dependencies and run the scripts from the `code/` folder:

```bash
pip install -r requirements.txt
cd code
python parse.py ../data/stress_delamination_raw.xlsx   # optional: rebuilds the CSV files
python add_separation.py
python improved.py            # cumulative-logit + Weibull + bootstrap  (~5 min)
python compare.py             # per-threshold logistic models           (~1 min)
python quantum.py nospec      # quantum benchmark, stress + edge inputs (~5 min)
python quantum.py spec        # sensitivity run with specimen encoding  (~5 min)
python extra.py               # out-of-fold metrics (Table 1)
python paperfigs.py           # figures -> ../figures/
```

Intermediate results are written as `.pkl` files in `code/`.
The bootstrap uses a fixed random seed, so the numbers in the paper are reproduced exactly.

## Data provenance

The experiments (specimen fabrication, tensile testing and in-situ microscopy) are described in

> P. S. Khoo, J. Yan, Z. Yang, M. J. Mohammad Fikry, D. Isobe, J. Imai, S. Ogihara,
> Improving delamination resistance of tapered CFRP laminates via interlaminar reinforcement with
> recycled and virgin carbon fiber non-woven tissues, *Next Materials* 13 (2026) 103559.
> https://doi.org/10.1016/j.nxmate.2026.103559

## License

Code: MIT License (see `LICENSE`). Data: CC BY 4.0. Please cite the paper above when using either.
