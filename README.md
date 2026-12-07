# propeller-correction

**How wrong are published propeller data?** This repository quantifies the error of APC's published
(computed) propeller performance tables against UIUC wind-tunnel measurements of 76 APC propellers,
and tests whether machine learning can correct the tables for propellers that were never measured.

Term project for AIE683 Machine Learning (Hacettepe University, Fall 2026) by Muhammed Emin Aldemir
and Eren Aras Aydın.
Repository: <https://github.com/svrace/propeller-correction>. The final-paper draft is [`paper/paper.tex`](paper/paper.tex) (IEEE conference
template; target venue: International Conference on Unmanned Aircraft Systems, ICUAS); its compiled
PDF is `paper/paper.pdf`. A step-by-step explanation of the methods, including what changed after
the code audit, is in [`docs/GUIDE.md`](docs/GUIDE.md).

## Data (not redistributed)

Download the three archives into `data/raw/` (keep the file names):

| File | Source |
|---|---|
| `UIUC-propDB.zip` | UIUC Propeller Data Site, "download the entire database": https://m-selig.ae.illinois.edu/props/propDB.html |
| `PERFILES_WEB-202602.zipx` | APC performance data: https://www.apcprop.com/technical-information/file-downloads |
| `PE0-FILES_WEB-202602.zipx` | APC geometry data, same page |

The `.zipx` files are LZMA-compressed zip archives; Python's `zipfile` reads them directly, so
nothing needs to be extracted. UIUC asks that its data be cited (see the paper's references).

The paper's results use APC's February 2026 release (the `202602` in the file names). APC replaces
these files when it updates its data, and a newer release gives slightly different APC tables. To check
that you have the same files, compare their SHA-256 checksums (`certutil -hashfile <file> SHA256` on
Windows, `sha256sum <file>` on Linux and macOS):

| File | SHA-256 |
|---|---|
| `UIUC-propDB.zip` | `089b66db10391b9a3ad53aac1b95fa63d24bb7130f0dc1e6a4e7d971c5645995` |
| `PERFILES_WEB-202602.zipx` | `fdeaee160617b4006c6a96335050091af4349a1dd33362a1b1b6e74dfa77561f` |
| `PE0-FILES_WEB-202602.zipx` | `85a97375dd9ffaeb38022cef1b5d79ac86c56f2960e9917369ad0e55ce37df38` |

## Check the results (about a minute, no data needed)

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest                                   # the data tests skip while data/raw is empty
uv run python scripts/05_report_tables.py       # every table, statistic and paper number from the stored runs
```

Script 05 reads the MLflow store `mlflow.db` if it is there (it is in the course submission, not in
this repository), otherwise the exported runs in `results/mlflow_runs.csv`. Without the prediction
files it takes the J-band errors from `results/baselines_by_band.csv` and keeps
`figures/examples_ct.pdf`. In a git clone, `git status` afterwards shows no changes: the rebuilt files
are identical to the ones in the repository.

## Run everything from the raw data

Requires [uv](https://docs.astral.sh/uv/). Versions are pinned in `uv.lock`; the seed is 0 everywhere.

```bash
uv sync
uv run pytest                                   # 9 tests; the data tests skip if data/raw is empty
uv run python scripts/01_build_dataset.py       # pair UIUC with APC -> data/processed/  (~5 s)
uv run python scripts/02_noise_floor.py         # repeat-run scatter                    (~5 s)
uv run python scripts/03_rq1_apc_error.py       # RQ1: APC's errors + figures            (~1 min)
uv run python scripts/04_baselines.py           # B0-B4 + hybrid, all schemes (~3 h on 2 cores)
uv run python scripts/05_report_tables.py       # tables, statistics, numbers, run IDs   (~1 min)
cd paper && pdflatex paper.tex && pdflatex paper.tex
```

`04_baselines.py` checkpoints every split under `results/<scheme>/_ckpt/`: if it stops, run the same
command again and it resumes. `--quick` runs one repeat as a smoke test; `--fresh` discards the
checkpoints. Set `PROPCORR_JOBS` to the number of CPU cores for the inner searches (default 2).

All runs go to an MLflow store in `mlflow.db`: experiment `propcorr-final` for the final paper,
`propcorr-baselines` for the progress report. Browse them with
`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`. The run IDs behind every table and
number in the paper are exported to [`results/mlflow_runs.csv`](results/mlflow_runs.csv);
`05_report_tables.py` refuses to build the tables if a result file does not match its run. The store
itself is not in this repository; running the scripts creates it. Each run records the git commit it
ran from (`tags.git_commit` in the export). That commit is in the authors' working repository, which
is not published. The code that trains and evaluates the models is the same here; only
`scripts/05_report_tables.py` and `src/propcorr/comparison.py`, which build the tables and
statistics from the stored runs, changed after the runs.

## Layout

```
src/propcorr/   uiuc.py, apc.py      read the archives
                pairing.py           match UIUC to APC, interpolate APC to measured (RPM, J), features
                models.py            baselines B0-B4, the hybrid model, equal-budget tuning
                evaluation.py        per-propeller metrics, grouped splitters, statistical tests
                comparison.py        Wilcoxon (primary) + corrected t-test (secondary), Holm
                tracking.py          MLflow tags: git commit, uncommitted changes, data digest
                plotting.py          figure style
scripts/        01-05                the pipeline above
tests/          interpolation reproduces APC's grid exactly; pairing reproduces the dataset counts
results/        per-propeller errors, tables, statistics, MLflow export (small files only)
figures/        figures used in the paper
paper/          paper.tex + paper.pdf (final-paper draft), generated tables/ and numbers
docs/GUIDE.md   what each step does and why
```

## Results (final-paper runs, experiment `propcorr-final`)

Medians across the 76 propellers of the per-propeller error under grouped 10x5 cross-validation over
propellers (LOFO = leave one family out). Against APC: `*` better under both tests (Wilcoxon across
propellers and corrected resampled t-test, Holm-corrected), `(*)` Wilcoxon only; `x` / `(x)` worse.
Full tables and statistics: `results/`; the paper's numbers: `paper/tables/numbers.tex`.

| Model | C_T NRMSE | C_P NRMSE | eta RMSE | LOFO C_T | LOFO C_P | LOFO eta | MLflow run (grouped CV) |
|---|---|---|---|---|---|---|---|
| B0 APC as published | 16.7 % | 13.4 % | 0.051 | 16.7 % | 13.4 % | 0.051 | `8dad58ee` |
| B1 global linear | 14.4 % | 13.3 % | 0.053 | 15.5 % | 13.6 % | 0.062 | `af43c658` |
| B2 Reynolds ridge | 9.9 % * | 9.7 % * | 0.061 (x) | 10.6 % | 12.1 % | 0.068 | `de32a25b` |
| B3 gradient boosting | 8.1 % * | 9.5 % * | 0.054 | 16.8 % | 22.7 % | 0.122 | `0dcc15e2` |
| B3 MLP | 7.9 % * | 8.0 % * | 0.049 | 21.3 % | 21.2 % | 0.169 | `dfab1c7a` |
| B4 K&M model B | 13.7 % | 17.6 % x | 0.076 x | 14.7 % | 23.0 % | 0.107 | `6abd58cd` |
| B4 K&M model A (+ static) | 13.0 % * | 12.9 % | 0.087 x | 14.2 % | 15.7 % | 0.084 | `d7c6c8de` |
| Hybrid: APC + HGB residual | 7.3 % * | 6.9 % * | 0.036 * | 11.7 % | 11.6 % | 0.072 | `595dab5e` |

* APC's error is about 42 times the repeat-run noise floor (0.4 % of C_T; run `5293d6d8`) and
  correlates with Reynolds number (Spearman rho = -0.71 for C_T); its trend with J differs by family (run `c14b7f8c`).
* The hybrid is significantly better than every baseline under both tests on all three targets, except the MLP's
  power error (`results/hybrid_stats.csv`).
* Point-wise random K-fold would report errors 3-5 times lower than grouped CV (`results/optimism.csv`).
* Every split's selected hyperparameters: `results/<scheme>/<model>_selected_params.csv`; summary in
  `results/tuning_summary.csv`.

## License

Code: MIT. The data belong to UIUC and APC and are not included.
