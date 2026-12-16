# Neural-Network Optimizer Alternatives to Mixed Integer Programming for Portfolio Optimization

Taseen Islam

Hunter College STAPM Masters
MATH 685 Research

The proposal is `papers/NNvsMIP_Project_Proposal.pdf`. The report that carries it out is the
LaTeX project in `papers/paper/` (`main.tex`).

## Using this code with your own data and CPLEX

To run the GNN-relax pipeline (relaxation → GNN → 16 samples → QP layer → 1% cascade →
fix-70% repair) on your own portfolio problems, train it on your own CPLEX-labelled data, and
connect your own licensed CPLEX and CPLEX models, start with these two guides:

| Guide | For |
|---|---|
| [`INTEGRATION_GUIDE.md`](INTEGRATION_GUIDE.md) | Researchers and engineers. Maps your data to the problem format, shows how to connect your CPLEX (the repository's models on your license, or your own model behind a solver backend), and covers what data goes into each stage, labelling, training, running and evaluating. |
| [`AGENT_INTEGRATION_GUIDE.md`](AGENT_INTEGRATION_GUIDE.md) | An AI coding agent (for example Claude Code) doing the integration in a clone of this repository: phased tasks, exact code references, invariants and acceptance tests. |

## What is here

| Folder | Contents |
|---|---|
| `mip/` | The optimization problem (`formulation.py`) and its MIP models: big-M, split and perspective formulations, branch-and-bound and branch-and-cut, relaxations, fixed-support QPs. `solver.py` is the interface to import; it runs CPLEX (`cplex_solver.py`, default) or SCIP (`scip_solver.py`), both built from the solver-neutral model in `base.py`. **MIP-only baseline.** |
| `neural_network/` | Graph encoding (`features.py`), the MLP and the bipartite GNN (`models.py`), training with penalty / Lagrangian constraint terms (`train.py`), the solver-free QP constraint layer (`qp_layer.py`) and decoders (`decode.py`). **NN-only methods.** |
| `hybrid/` | Fix-and-solve, trust-region predict-and-search, MIP start, learned dive, cascade, and two non-learned heuristics (`methods.py`). **NN + MIP methods.** |
| `data/` | The Nasdaq-100 loader (existing), the synthetic instance generator (`synthetic.py`) and the real-data instance builder (`real_instances.py`). |
| `portfolio/` | Backtesting and performance measurement (existing). |
| `experiments/` | One script per experiment of the proposal. |
| `stats/` | Metrics (`metrics.py`) and the tables and figures of the report (`report.py`). |
| `results/raw/` | One CSV per experiment, one row per instance and method (`results/raw_scip/` for SCIP runs). |
| `results/models/` | Trained networks (`results/models_scip/` for networks trained on SCIP labels). |
| `papers/paper/` | Report source (LaTeX): `main.tex`, `sections/`, and the generated `tables/`, `figures/` and `numbers.json`. |
| `tests/` | Correctness checks of the numerical core. |

## How the proposal maps to the code

| Proposal | Script | Output |
|---|---|---|
| 3.1 Conventional optimization baseline | `experiments/exp0_mip_baseline.py` | `mip_baseline_*.csv`, `mip_root_gaps.csv` |
| 3.2 Direct neural-network prediction | `experiments/train_models.py` | `results/models/*.pt` |
| 3.3 Hybrid optimization | `experiments/exp2_hybrid.py` | `hybrid.csv`, `hybrid_flip.csv` |
| 3.4 Data and experimental design | `experiments/make_datasets.py` | `data/cache/instances/*.pkl` |
| 4.1 Approximation accuracy, 4.2 Constraint satisfaction | `experiments/exp1_accuracy.py` | `accuracy.csv` |
| 4.3 Conditioning and sensitivity | `experiments/exp3_sensitivity.py` | `sensitivity.csv`, `conditioning.csv` |
| 4.4 Runtime and generalization | `experiments/exp4_runtime.py` | `runtime.csv` |
| 4.5 Portfolio performance | `experiments/exp5_backtest.py` | `backtest_*.csv` |
| Follow-up: GNN + QP layer, certificate, fix-and-solve | `experiments/exp6_pipeline.py` (`--verified`, `--sampled`, `--certified`, `--sweep`) | `pipeline_*.csv` |
| Follow-up: GNN-relax candidate, thresholds x coverages on 200/300 assets | `experiments/exp6_pipeline.py --relax-grid --only test_n200,test_n300` | `pipeline_relaxgrid_*.csv` |
| Follow-up: GNN-relax candidate in the 1%, fix-70% pipeline | `experiments/exp6_pipeline.py --relax-pipeline --only test,real_test` | `pipeline_relaxpipe_*.csv` |
| Follow-up: tighter lower bounds, flipped-region certificate | `experiments/exp7_bounds.py` (`--replay`) | `bounds_*.csv`, `bounds_replay.csv` |
| Follow-up: the GNN-relax pipeline vs CPLEX and vs SCIP (both as baseline and as the pipeline's solver) | `experiments/compare_solvers.py` (`--only`, `--limit`) | `solver_comparison_*.csv` |

## Running it

```bash
pip install -r requirements.txt
python -m tests.test_core cplex      # about a minute; without `cplex` also SCIP if installed (about 4 minutes)
python -m experiments.run_all        # everything, about three hours on an Apple M4
python -m stats.report               # papers/paper/tables, figures, numbers.json
python papers/check_latex.py         # structural checks of the LaTeX source
python papers/make_overleaf_zip.py    # papers/NNvsMIP_Project_Report_overleaf.zip
```

Each experiment can be run on its own (`python -m experiments.exp1_accuracy`), and each has
options to make it smaller (`--limit`, `--per-set`, `--scale`).

### Choosing the MIP solver: CPLEX (default) or SCIP

Every solver call goes through `mip/solver.py`, which runs CPLEX unless told otherwise. To use
SCIP (free and open source, no problem-size limit, but slower), pick one of:

```bash
python -m experiments.exp2_hybrid --solver scip        # one experiment (every script takes --solver)
python -m experiments.run_all --skip-data --skip-train --solver scip
MIP_SOLVER=scip python -m experiments.exp4_runtime     # environment variable, also for notebooks
```

```python
from hybrid.methods import fix_and_solve
from mip.solver import MIPConfig, set_solver, solve_mip
solve_mip(inst, MIPConfig(solver="scip"))             # one call
fix_and_solve(inst, p, solver="scip")                  # every hybrid method takes solver=
set_solver("scip")                                     # the rest of this process (and its workers)
```

The first match wins: a `solver=` argument, then `MIPConfig.solver`, then `MIP_SOLVER`, then
CPLEX. In `run_new_dataset.ipynb` set `SOLVER = "scip"` in the configuration cell.

A SCIP run writes to `results/raw_scip/` (and `results/custom/<name>_scip/` for the notebook),
so CPLEX results are never overwritten; build its tables with
`REPORT_RAW=results/raw_scip REPORT_OUT=results/report_scip python -m stats.report`
(`run_all --solver scip` does this; without `REPORT_OUT` the report writes into `papers/paper/`). It
reads the existing CPLEX-labelled datasets and the networks trained on them, so the reference
optimum stays the same. `make_datasets --solver scip` and `train_models --solver scip` make SCIP
versions instead, in `data/cache/instances_scip/` and `results/models_scip/`. Every result row
has a `solver` column. Method and column names (`cplex (0.01% gap)`, `gap_cplex`) are kept so
the report code works for both; in a SCIP run they refer to SCIP.

Both backends build the same models from `mip/base.py`. `python -m tests.test_core` checks
both, including that they reach the same optima, bounds and support QPs.

### A separate solver for the continuous relaxation: Clarabel

The relaxation the GNN-relax network reads (and the cascade's lower bound) is a convex QP or
second-order cone program. CPLEX solves it with a fast barrier method; SCIP, a branch-and-cut
solver, is about 50× slower at it and a little less exact. `pip install clarabel` adds
Clarabel, a free interior-point conic solver, for this step only (`mip/clarabel_relax.py`):

```bash
python -m experiments.exp6_pipeline --relax-pipeline --solver scip --relax-solver clarabel
RELAX_SOLVER=clarabel python -m experiments.exp4_runtime    # with CPLEX for everything else
```

```python
solve_relaxation(inst, relax_solver="clarabel")             # or MIPConfig(relax_solver="clarabel")
Predictor("gnn_relax", solver="scip", relax_solver="clarabel")
```

First match wins: a `relax_solver=` argument, then `MIPConfig.relax_solver`, then
`RELAX_SOLVER`, and otherwise the MIP solver solves its own relaxations (the default, so CPLEX
runs are unchanged). It covers `solve_relaxation` only; MIP solves, support QPs and the
flipped-region bound stay with the MIP solver. Clarabel's relaxations agree with CPLEX's
barrier to about 1e-8 in the bound (`tests/test_core.py` checks 1e-6) and 1e-5 in `z`, in a
few milliseconds. Runs with a separate relaxation solver write to their own folders
(`results/raw_clarabel/`, `results/raw_scip_clarabel/`, ...).

In `experiments/compare_solvers.py` (40 + 40 instances), the GNN-relax pipeline with SCIP doing every solve was no
faster than SCIP alone (1.0–1.2×), because SCIP's relaxation took 0.45–0.64 s. With Clarabel solving the
relaxation (5–8 ms) and SCIP the repair, it was 3.5–5× faster than SCIP at the same accuracy; with CPLEX it was 4–6×
faster than CPLEX either way (Clarabel or CPLEX's barrier for the relaxation).

## Things to know

- **CPLEX Community Edition.** `pip install cplex` installs the Community Edition, which
  rejects models with more than 1000 variables or 1000 constraints. For the perspective
  model this caps the universe at 300 assets (factor level) and about 190 (full level).
  With a full licence the same code runs on larger universes; only the dataset sizes in
  `experiments/common.py` need to change.
- **CPLEX settings for the conic model.** With CPLEX's default node strategy (outer
  approximation) the perspective model sometimes returned "integer optimal" for a
  solution that was not optimal. The code solves a QCP at every node
  (`miqcpstrat = 1`) with `qcpconvergetol = 1e-9`, and retries with looser settings when
  CPLEX reports error 3019. See `mip/cplex_solver.py`.
- **SCIP.** `pip install pyscipopt` (the wheels include SCIP and Ipopt). How the backend
  differs from CPLEX, in `mip/scip_solver.py`:
  - *Scaling.* The objective weight of every squared term is moved into its constraint (one
    epigraph `eta ≥ ½x'Qx`, and perspective columns scaled to cost 1). Without this, SCIP's
    feasibility tolerance (about 1e-6) multiplied by weights up to 10⁴ made "optimal" SCIP
    solutions up to 0.4% worse than CPLEX's.
  - *Continuous solves.* SCIP bounds relaxations and support QPs with cutting planes, which
    stall just short of the optimum, so these solves stop at a 1e-4 relative gap. Support QPs
    match CPLEX's to about 1e-7. The relaxation bound is SCIP's dual bound, valid but weaker
    than CPLEX's barrier value: 5e-5 to 1e-4 below it for the split model, 0.07% to 0.16% for
    the perspective model, whose `z` also differs by up to 3e-3. The big-M relaxation can hit
    the time limit at about 100 names; it then returns a valid but weak bound with
    `proven_optimal = False`.
  - *MIP gaps of at least 1e-5.* The cone constraints only hold to SCIP's tolerance, so SCIP
    cannot reliably prove a 1e-6 gap on the perspective model (it branched for 300,000 nodes and
    then aborted with an LP error, where 1e-5 took 0.3 s). Smaller requested gaps, such as
    `REFERENCE`'s 1e-6, are raised to 1e-5; `gap` reports the gap reached.
  - *Errors.* If SCIP aborts after finding a solution, the result keeps that solution and the
    valid dual bound (status `error: ...`, not proven optimal); if it aborts before, the solve is
    rebuilt and retried once with SCIP's numerics emphasis (`retries = 1`).
  - *No CPLEX-only settings* (`miqcp_strategy`, `qcp_tol`, the retry ladder, deterministic
    ticks), so `exp0` skips its two CPLEX-only configurations under SCIP.
  - *Speed.* In our checks, perspective branch-and-cut on SCIP took about as long as CPLEX at
    100 names and 2–4× longer at 30 and 300 names. Big-M branch-and-cut was about 50× slower,
    and relaxations and support QPs take 0.05–4 s instead of a few milliseconds, which adds to
    every pipeline that reads the relaxation. SCIP's run times are therefore not comparable
    with the paper's CPLEX times.
  - SoPlex, SCIP's LP solver, prints some warnings past `hideOutput()`; they are discarded
    while SCIP solves (`SILENCE_NATIVE_OUTPUT`).
- **Timing.** All run times are single threaded. See the module docstrings of
  `exp0`, `exp2` and `exp4` for what was run sequentially.
- **Compiling the report.** No TeX installation is needed to run the experiments. To build
  the PDF, upload `papers/paper/` to Overleaf (or run `pdflatex main.tex` twice inside it).
  It uses only standard packages (`amsmath`, `graphicx`, `booktabs`, `adjustbox`, `natbib`,
  `hyperref`, `enumitem`, `caption`, `indentfirst`, `lmodern`).
- **Timing re-run.** The first run of the timed experiments happened while the laptop was
  unattended and partly in low-power states; its times were 25% to 80% too high. Those results
  are kept in `results/raw/unattended_run/` for reference; the report uses the re-run in
  `results/raw/`, which agrees with an isolated re-timing (`experiments/check_timing.py`) to
  within 4% in the median.
