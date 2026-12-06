# Learning guide: what each part of this project does, and why

This guide walks through the project in the order the code runs. Each section says **what** the step
does, **why** it is done that way, and **where** it lives in the code. Read it next to the code.

---

## 0. The question in one paragraph

APC publishes thrust and power tables for all of its ~443 propellers, but the tables are *computed*
(vortex theory + airfoil polars), not measured. UIUC measured 76 of those propellers in a wind
tunnel. We use the measurements as ground truth to ask: how wrong are APC's tables (RQ1), can
machine learning correct them for a propeller nobody measured (RQ2), and does a cheap static test of
that propeller help (RQ3)?

---

## 1. The quantities (aerodynamics you need)

| Symbol | Meaning | Formula |
|---|---|---|
| $n$ | revolutions per second | RPM / 60 |
| $D$ | propeller diameter (m) | |
| $J$ | advance ratio: how far the propeller moves forward per revolution, in diameters | $J = V/(nD)$ |
| $C_T$ | thrust coefficient | $T/(\rho n^2 D^4)$ |
| $C_P$ | power coefficient | $P/(\rho n^3 D^5)$ |
| $\eta$ | propeller efficiency | $J C_T / C_P$ |
| $Re_{75}$ | Reynolds number of the blade section at 75 % radius | $V_{rel}\,c_{75}/\nu$ |
| $M_{tip}$ | helical tip Mach number | $\sqrt{V^2+(\omega R)^2}/a$ |

* $J = 0$ is the **static** case (thrust stand, hover). As $J$ grows the blade meets the air at a
  smaller angle, so thrust falls; at some $J$ thrust becomes zero.
* Dividing by $\rho n^2 D^4$ makes the coefficients nearly independent of size and speed. What is
  left over is mostly the **Reynolds-number effect**: small, slow blades work at low $Re$, where
  airfoils have more drag and less lift. That is exactly where vortex-theory codes struggle.
* $J/(P/D)$ ("J relative") is $J$ divided by the pitch ratio. Because a propeller with geometric
  pitch $P$ would advance $P$ per revolution with no slip, $J/(P/D)\approx 1$ is close to zero
  thrust. Peak efficiency sits near 0.8 in our data. We use it to define the J bands.

## 2. The data and how it is paired (`src/propcorr/uiuc.py`, `apc.py`, `pairing.py`)

**UIUC files.** One text file per wind-tunnel run: columns `J CT CP eta` at one nominal RPM
(RPM is in the file name, e.g. `apce_10x5_kt0821_5000.txt`). Static tests: `RPM CT CP`.
Prefixes encode the product line: `apce` Thin Electric, `apcsp` Sport, `apcsf` Slow Flyer.

**APC files.** `PER3_10x5E.dat` holds one block per 1000 RPM, each a table of `J, Pe(=eta), Ct, Cp,
..., Mach, Reyn`. `10x5E-PERF.PE0` holds the blade geometry station by station.

**Pairing.** UIUC name `apce_10x5` -> APC name `10x5E` (suffix by product line; decimal points
dropped, e.g. `11x5.5` -> `11x55E`). Seven free-flight/carbon entries are excluded because their APC
names are ambiguous. Result: 76 propellers, 529 runs, 8,885 points (test `test_pairing.py` checks
these numbers so nobody breaks them silently).

**Interpolation (why it is done this way).** A measured point has, say, RPM 5,437 and J 0.31. APC
has blocks at 5,000 and 6,000 RPM. We interpolate linearly in $J$ inside each block, then linearly
between the two blocks in RPM. We **never extrapolate**: if $J$ is outside either block's range we
return NaN and drop the point (that is why 8,499 of 8,885 points are used). Extrapolating a table
would invent APC "predictions" that APC never made. `test_interpolation.py` checks that we return
APC's own numbers exactly at its grid points: a cheap way to catch indexing bugs.

**Features.** From geometry we compute $Re_{75}$ and $M_{tip}$ ourselves. Our $Re_{75}$ matches the
`Reyn` column APC prints within ±2 %, which is a sanity check that units and chord are right.

**Static coefficients at a run's RPM (for RQ3).** Each wind-tunnel run gets the static $C_{T0}$, $C_{P0}$
of the same propeller at the same RPM, from the static test of the **same campaign** (one propeller
was static-tested in two campaigns; mixing them changed its $C_{T0}$ by up to 7 %). Inside the static
RPM sweep we interpolate linearly; up to 150 RPM outside it (about half the 282-RPM spacing of static
points) we take the nearest measured end point and flag it (`static_in_sweep = False`, 57 of 529
runs); farther out we return NaN. Why not just `np.interp`? It never refuses: outside the data it
silently returns the end value at *any* distance, which would hide a bad pairing. `test_pairing.py`
checks all three cases.

## 3. Noise floor (`scripts/02_noise_floor.py`)

**What.** Some propellers were run twice at almost the same RPM in the same campaign. Where the two
runs overlap in $J$, the difference between them is measurement scatter. RMS difference / √2 is the
scatter of one measurement (the difference of two noisy values has √2 times the noise of one).

**Why.** An error is only meaningful if it is larger than what the tunnel can resolve. The noise
floor is ~0.4 % of $C_T$; APC's errors are ~15 %, so they are not noise.

**Caveat.** Repeat runs measure *repeatability*, not systematic tunnel bias (e.g. wall corrections).
The Ohio State comparison in the UIUC archive is our evidence on facility bias.

## 4. RQ1: how wrong is APC? (`scripts/03_rq1_apc_error.py`)

* Errors are computed **per propeller first**, then summarized by the median across propellers.
  Why: propellers have between 61 and 201 measured points (3.3x apart) and very different
  coefficient sizes; pooling points would let the big, well-measured propellers dominate. The
  propeller is the unit we care about.
* **NRMSE** = RMSE / mean measured value of that propeller, so a 10-inch and a 20-inch propeller
  are comparable.
* **Errors by $J$ band: watch the denominator.** Thrust falls with $J$: the mean measured $C_T$ is
  0.101 in the low band but 0.029 in cruise. If each band's RMSE is divided by *that band's* mean,
  the same absolute error looks 3.4x bigger in cruise. That is why the progress report's "27.5 % in
  cruise" was misleading: in absolute terms APC's thrust error is *smallest* in cruise (0.0082 vs
  0.0116 at low $J$). We now report each band on two scales: absolute RMSE, and RMSE divided by the
  propeller's *overall* mean (the same fixed denominator as the headline NRMSE). The band's own mean
  is still shown, because it answers a different, legitimate question: how wrong is the predicted
  thrust *relative to the thrust you actually get at that operating point*.
* **Pooled correlations can hide opposite trends.** Pooled over all propellers, APC's thrust error
  is uncorrelated with $J/(P/D)$ ($\rho = 0.02$), yet within families it is not: Slow Flyer
  $-0.54$, Sport $-0.16$, Thin Electric $+0.32$. Opposite slopes cancel in the pool. Always look
  within groups before concluding "no effect".
* **Bootstrap CI**: resample the 76 propellers with replacement 2,000 times and take the median each
  time; the 2.5 % and 97.5 % quantiles are the 95 % confidence interval.
* **Cluster bootstrap for correlations**: points of the same propeller are correlated, so we
  resample whole propellers, not points. Otherwise the CI would be far too narrow.

## 5. Baselines (`src/propcorr/models.py`)

| Name | Idea | Uses APC? | Why it is there |
|---|---|---|---|
| B0 | APC as published | yes | the thing we evaluate |
| B1 | $C = a + b\,C_{APC}$ | yes | if a straight line fixes APC, ML is unnecessary |
| B2 | ridge on $\Delta C$ with $C_{APC}$, $\log Re$, $J$ | yes | tests the "it's just a Reynolds effect" story |
| B3 | gradient boosting / MLP, no APC | no | is APC's table worth anything at all? |
| B4 | Kedarisetty & Manathara polynomials from pitch ratio | no (A: + static test) | strongest published empirical model |
| Hybrid | $C_{APC} + f(\mathbf{x})$, $f$ learns $\Delta C$ | yes | our proposed method |

**Why learn the residual?** Trees predict piecewise constants and cannot extrapolate. If they learn
only the *correction* to a physics model, the physics model carries the prediction outside the
training range (e.g. larger diameters) and the trees only fix the error pattern.

**Why refit B4?** Their published coefficients were fitted on UIUC propellers, which are also our
test propellers. Using them would leak test information. So we re-estimate their model *form* on
each training fold.

## 6. Leakage-free validation (`src/propcorr/evaluation.py`, `scripts/04_baselines.py`)

**The leak we avoid.** Points of the same propeller are near-copies (neighbouring $J$, repeat runs).
With ordinary random K-fold, a test point almost always has its neighbour in the training set, so
the model "remembers" the propeller. That measures interpolation along a known curve, not
prediction for a new propeller. We run random K-fold once on purpose to show how optimistic it is.

**What we do instead.**
1. *GroupKFold*: all points of a propeller go into the same fold. 5 folds, repeated 10 times with
   different shuffles = 50 train/test splits.
2. *Leave-one-family-out*: train on two product lines, test on the third (harder: new design style).
3. *Diameter split*: train ≤ 14 in, test ≥ 16 in (extrapolation in size).

**Nested tuning.** Hyperparameters are chosen *inside* the training fold (3-fold grouped). The test
fold is never used for any decision. Scaling and one-hot encoding are inside the pipeline so they
are re-fitted on each training fold.

* **Equal budget.** Every tuned model (B2 ridge, B3 gradient boosting, B3 MLP, hybrid) evaluates the
  same number of candidate settings: a random search with 20 draws (`RandomizedSearchCV`) from
  log-uniform or integer ranges. Why random and not a grid? With 5 hyperparameters a grid of 20
  points tests only 2 values of each; random draws test 20 different values of every one
  (Bergstra & Bengio, JMLR 2012). Why equal? Otherwise a model could win just because it
  was searched harder. The same 20 candidates are drawn on every split (fixed seed), so the choices
  of different splits can be compared.
* **Tune what you evaluate.** The inner score is the **mean per-propeller NRMSE** of the validation
  propellers, not the RMSE pooled over points. Pooled RMSE weights a propeller by its number of
  points and by the size of its coefficients (in our data that weight varies 18x). The per-propeller
  score is passed through scikit-learn's *metadata routing*: `prop` and `scale` arrays travel with
  `fit()` and reach only the scoring function (see `models.mean_prop_nrmse` and `_tuned`).
* **No early stopping on a random split.** scikit-learn's built-in early stopping (HGB and MLP)
  holds out a random 10 % of *points*. Those points belong to propellers that are also in the
  training part, so the validation loss measures interpolation along known curves: the same leak as
  random K-fold. Instead, training length is a tuned hyperparameter: `max_iter` for HGB, the
  stopping tolerance `tol` for the MLP (with the default `tol` the MLP stopped after ~25 epochs with
  twice the converged training loss).
* **What tuning cannot do.** The inner folds hold out propellers of the *same* families as training,
  so tuning selects settings that generalize to new propellers of known families. It cannot prepare
  a model for an unseen family (LOFO); a bigger search will not fix that. Only an inner split that
  mimics the outer one (inner leave-one-family-out) could.
* **Every split's choice is logged.** In nested CV the outer loop evaluates the *tuning procedure*;
  each split may pick different settings. `<model>_selected_params.csv` holds every split's choice
  and inner score; `tuning_summary.csv` shows how often the most common choice won.

## 7. Statistics

* **Rule 1: test the quantity you report.** Both tests run on the metric shown in the table (NRMSE
  for $C_T$, $C_P$; RMSE for $\eta$). The progress report tested absolute RMSE while the table
  showed NRMSE; absolute RMSE gives most weight to propellers with large coefficients.
* **Wilcoxon signed-rank across propellers (primary)**: for each propeller we have model A's error
  and model B's error (averaged over repeats); the test asks whether the paired differences are
  centred on zero. It uses ranks, so a few extreme propellers cannot dominate, and it needs no
  normality assumption. Question it answers: *with these trained models, is A better on a typical
  propeller?*
* **Corrected resampled t-test over folds (secondary)** (Nadeau & Bengio): the 50 training sets
  overlap, so fold scores are correlated and the naive t-test is over-confident. The correction
  inflates the variance from $1/J$ to $1/J + n_{test}/n_{train}$ (here $|t|$ shrinks about 2.7x).
  Question it answers: *would A still beat B if trained on another sample of propellers?* It is the
  more conservative test. Same function as in the Week 8 lab (`evaluation.corrected_ttest`).
* **Rule 2: correct both for multiple comparisons.** With 7 models compared to B0, **Holm**
  correction controls the family-wise error rate. The progress report applied it to the Wilcoxon
  only.
* **Reading the marks.** $^*$: better than B0 under both tests (robust). $^{(*)}$: better across
  propellers but not robust to the choice of training propellers. $^\times$ / $^{(\times)}$: the same
  for worse. Disagreement is not a contradiction: it tells you the advantage is consistent across
  propellers but varies a lot from one training sample to the next.

## 8. MLflow: how every number traces back (`scripts/04_baselines.py`, `05_report_tables.py`)

* Experiment `propcorr-final` holds the final-paper runs; `propcorr-baselines` keeps the progress
  report's runs.
* One **parent run** per validation scheme, one **nested run** per model.
* Each model run records: tags (git commit, whether the code had uncommitted changes, data digest,
  seed, scheme), params (the tuning protocol and the *search space*, not one split's choice), fold
  scores as *histories* (step = split index), summary metrics, and artifacts: per-propeller errors,
  fold scores, every split's selected hyperparameters.
* `04_baselines.py` checkpoints every split (`results/<scheme>/_ckpt/`), so a stopped run resumes
  where it stopped; a model's run is written only when all its splits are done.
* `05_report_tables.py` checks that each per-propeller CSV reproduces the medians logged in its run
  before using it, builds tables, figures and `paper/tables/numbers.tex` (every result number in the
  paper's text is a macro from this file), and exports `results/mlflow_runs.csv` with all run IDs.
* Look at runs yourself: `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`, then open
  http://127.0.0.1:5000.

## 9. Reproducing everything

```bash
uv sync                                   # exact package versions from uv.lock
uv run pytest                             # tests (need the archives in data/raw)
uv run python scripts/01_build_dataset.py
uv run python scripts/02_noise_floor.py
uv run python scripts/03_rq1_apc_error.py
uv run python scripts/04_baselines.py     # ~3 h on 2 cores; rerun the same command to resume
uv run python scripts/05_report_tables.py
cd paper && pdflatex paper.tex && pdflatex paper.tex
```

## 10. Things to be able to explain in the presentation

1. Why the propeller, not the point, is the unit of validation (Section 6).
2. Why NRMSE and the per-propeller median (Section 4).
3. Why B4 had to be refitted (Section 5).
4. Why correcting $C_T$ and $C_P$ separately can make $\eta$ worse (see the results: errors that
   partly cancel in APC's $\eta$ stop cancelling once each coefficient is corrected on its own).
5. What the noise floor does and does not tell you (Section 3).
6. Why a relative error per $J$ band depends on its denominator, and which one we use (Section 4).
7. Why tuning uses a per-propeller score and an equal budget, and why tuning cannot rescue an
   unseen family (Section 6).
8. What the two statistical tests ask, and what it means when only one is significant (Section 7).

## 11. What changed after the code audit (December 2026)

An external review of the progress-report code raised nine points. What we changed, and why:

| Point | Change |
|---|---|
| Venue | Target an IEEE venue (ICUAS); the course requires an IEEE, NeurIPS or ICML template |
| Test metric | Both tests on the table's metric, Holm on both, marks show robust vs Wilcoxon-only |
| Tuning weights | Inner score = mean per-propeller NRMSE (metadata routing) |
| Logged hyperparameters | Search space as params; every split's choice as an artifact |
| $J$ bands | Absolute and propeller-mean scales; family-specific $J$ correlations |
| Static interpolation | NaN beyond 150 RPM; same-campaign static test |
| Figures and tables | $\eta$ panel added; bold = best overall, underline = best baseline |
| Equal budgets | Random search, 20 candidates for every tuned model; MLP training length tuned |
| (Our own) | 10 grouped repeats; checkpointed runs; paper numbers generated from the runs |
