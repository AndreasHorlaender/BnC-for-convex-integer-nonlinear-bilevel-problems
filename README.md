# Disjunctive cuts in a branch-and-cut method for convex integer bilevel problems

Code, instances, and results of the numerical study of the paper "Using Disjunctive Cuts in a Branch-and-Cut Method to Solve Convex Integer Nonlinear Bilevel Problems".

Methods (names as in the paper): `INGC` (integer no-good cuts only), `DC_FR` (DC+FR: disjunctive cuts from the follower's response),
`DC_Scoop` (DC+Scoop: disjunctive cuts from the scoop problem).

## 1. Recreate the figures and tables of the paper (no solver needed, seconds)

```bash
python make_report.py --results results_paper
```

This writes to `report/`: the TikZ figures (`figures/`), the LaTeX tables (`tables/`), `summary.txt` (the numbers quoted in the text), `instances_excluded.txt`, `missing_runs.txt`, and `report.pdf` with everything in the layout of the paper (needs `pdflatex` with `pgfplots`).
Warnings about missing runs are expected: BC-Best (Gaar et al.) has no result for 116 of the 300 `QBMKP_300_noquad` instances (its program ran out of memory); they are counted as unsolved.
Instances that all methods solve in under 1 s, or that both DC methods solve without a cut, are *trivial* and not presented (`instances_excluded.txt`).
The table of the instance sizes of the original instances is not reproduced (see https://bobilib.org).

## 2. Setup

```bash
conda env create -f environment.yml
conda activate bnc
```

Step 1 needs only this environment. Solver runs need CPLEX and Gurobi:
- `cplex` from `environment.yml` is the Community Edition (limited model size). It is enough for the quick test below; larger instances (in particular of `XU`) need a full CPLEX 22.2: install the Python API of your CPLEX installation instead (see the CPLEX documentation).
- `gurobipy` must match the version of your Gurobi license. Otherwise every DC run stops at once with "license is for version ..." and is stored as `gurobi_error` (details in `results/errors/`). Install the matching version, e.g. `pip install "gurobipy==13.*"`.

The paper's runs used CPLEX 22.2.0.0, Gurobi 14.0.0, Python 3.14.7, one core, up to 30 GB of memory, and a time limit of 7200 s per run.

## 3. Quick test (a few minutes)

```bash
python run_experiments.py --experiment main --instances 1 --time-limit 30 && python make_report.py --time-limit 30
```

This runs the first instance of each of the four sets with all three methods (12 runs) into `results/<set>_<method>_quick_test.csv` and builds the report from them (many missing-run warnings are expected). Runs with `--instances` or a time limit other than 7200 s always go to `*_quick_test.csv`, so they never count as finished runs of the full study.
Check the columns `objective value` and `status` of these csv files. Expected: `Denegre` is `optimal` with objective -340 and `XU` with -80 for all three methods. On the first instance of `QBMKP` and of `QBMKP_50_50` (both with optimum 2965) `DC_FR` should be `optimal`, while `INGC` and `DC_Scoop` take more than 30 s and end with `time_limit`. A `gurobi_error` instead points to the Gurobi license (Section 2).

## 4. Run the full study

```bash
python run_experiments.py      # all runs, results/<set>_<method>.csv
python make_report.py          # figures and tables of the new results -> report/
```

The study is 2340 runs and about 100 CPU days; the paper's runs used a cluster (one core and up to 30 GB per run).
Finished runs are skipped, so a stopped command can be restarted. A run that ends with a solver error writes its report and the failing model to `results/errors/`.

| option of `run_experiments.py` | effect |
|---|---|
| `--experiment main bc_best` | only some experiments |
| `--instances N` | only the first N instances of each set |
| `--time-limit S` | seconds per run (paper: 7200); give `make_report.py` the same value (any value but 7200 reads the `*_quick_test.csv` files) |
| `--jobs N` | N runs in parallel (default 1) |
| `--out DIR` | result folder (default `results/`) |
| `--dry-run` | print the numbered runs and stop |

| experiment | instance sets | methods |
|---|---|---|
| `main` | `QBMKP` (200), `QBMKP_50_50` (200), `Denegre` (50), `XU` (130) | `INGC`, `DC_FR`, `DC_Scoop` |
| `bc_best` | `QBMKP_300_noquad` (300, no quadratic lower-level constraint) | `DC_FR`, `DC_Scoop` |

The instance sets are described in the numerical-results section of the paper. BC-Best is not rerun: its raw output (in its own csv format) is `results_paper/QBMKP_300_noquad_BC-Best.csv`.
A single run is `python src/main.py <instance> <method> [--no-quad] [--50-50] [--time-limit S] [--out PREFIX]`.

## Folders

| folder | content |
|---|---|
| `src/` | solver code |
| `data/` | instances (`.mps`, `.aux`, matrices `*_first_cnstr.txt`) |
| `instance_lists/` | the instances of each set, `instances_<set>.txt` |
| `results_paper/` | the results of the paper: `<set>_<method>.csv` and `<set>_<method>_DC_depth_list.csv` (number of disjunctive cuts per depth of the search tree) |
| `results/`, `report/` | empty; output of `run_experiments.py` and `make_report.py` |

Top level: `experiment_config.py` (sets and methods), `run_experiments.py`, `make_report.py`, `ecdf_tikz.py` (ECDF figures).

Entry point of a run: `src/main.py`; the disjunctive cuts are generated in `src/use_DC.py`, the integer no-good cuts in `src/use_INGC.py`, the tolerances are in `src/global_vars.py`.
Fixed settings of all runs: lower level solved exactly, depth-first search, presolve and heuristics off, one thread, default solver tolerances except those in `global_vars.py`.

## Result files

One row per run. Main columns:
- `name`, `method`, `objective value` (optimal value, `integer infeasible`, `time limit exceeded`, or an error label);
- `status`: `optimal`, `infeasible`, `time_limit`, `oom` (killed by the operating system, typically the memory limit), `cplex_error`, `gurobi_error`, `crash`;
- `time` in seconds (9999999999999 at the time limit), `idealized_time` (runtime if the subproblems of each cut iteration were solved in parallel, i.e. only the slowest one counts), `nodes`, `DCs`, `INGCs`, `Nr_total_CVPs` (number of subproblems of the cut generation that were solved), `rel_mip_gap`, `best_upper_bound`, `peak_memory_mb`.

The other columns are timers and counters used for the tables. The last ones (`nr_cplex_*`, `nr_dc_fallback_ingc`) count rare solver retries and disjunctive cuts replaced by an integer no-good cut; `summary.txt` reports their totals.
