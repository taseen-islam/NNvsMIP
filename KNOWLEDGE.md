# KNOWLEDGE.md: everything about this repository in one place

A complete reference for the **NNvsMIP** project (MATH 685, Hunter College): what the code does, how the parts fit together,
where every number comes from, the conventions the code relies on, and the known issues. Written from a full read of
the code, docs, notebooks, LaTeX sources and result files on **2026-12-15** (branch `scip_solver`), and updated on
**2026-12-16** after commit `6873c38` (SCIP backend, Clarabel relaxations, solver comparison).

Companion documents:

- `README.md`: quick start and the proposal-to-script map.
- Interactive project website (a claude.ai artifact, public link): https://claude.ai/artifact/Q5CKr2RKN4z6tCVJda7KVC.
  Summary, every experiment as charts and sortable tables, a code explorer and the concise paper.
- `INTEGRATION_GUIDE.md`: how a quant connects their own data and licensed CPLEX to the GNN-relax pipeline.
- `AGENT_INTEGRATION_GUIDE.md`: the same, as a phased task list for a coding agent.
- `data/features.md`: every column of the Nasdaq-100 feature panel.

---

## Contents

1. [The project in one page](#1-the-project-in-one-page)
2. [Repository state and history](#2-repository-state-and-history)
3. [Repository map](#3-repository-map)
4. [The optimization problem (`mip/formulation.py`)](#4-the-optimization-problem-mipformulationpy)
5. [The MIP layer (`mip/`)](#5-the-mip-layer-mip)
6. [The neural networks (`neural_network/`)](#6-the-neural-networks-neural_network)
7. [Hybrid methods (`hybrid/methods.py`)](#7-hybrid-methods-hybridmethodspy)
8. [The headline model: the GNN-relax pipeline](#8-the-headline-model-the-gnn-relax-pipeline)
9. [Data (`data/`)](#9-data-data)
10. [Experiments (`experiments/`)](#10-experiments-experiments)
11. [Evaluation and reporting (`stats/`)](#11-evaluation-and-reporting-stats)
12. [Portfolio analytics (`portfolio/`)](#12-portfolio-analytics-portfolio)
13. [The notebooks](#13-the-notebooks)
14. [Papers and LaTeX (`papers/`)](#14-papers-and-latex-papers)
15. [Tests (`tests/test_core.py`)](#15-tests-teststest_corepy)
16. [Results: the numbers that matter](#16-results-the-numbers-that-matter)
17. [Conventions and invariants](#17-conventions-and-invariants)
18. [Known issues, inconsistencies and gotchas](#18-known-issues-inconsistencies-and-gotchas)
19. [Recipes](#19-recipes)
20. [Environment](#20-environment)

---

## 1. The project in one page

**Question.** Can neural networks replace (or speed up) mixed-integer programming (IBM CPLEX) for a factor-based,
cardinality-constrained index-tracking portfolio problem, with acceptable accuracy, feasibility, numerical stability
and speed? The proposal is `papers/NNvsMIP_Project_Proposal.pdf` (also at the repo root, untracked). Six research
questions: accuracy, feasibility, numerical stability, computational efficiency, generalization, and realized tracking
error.

**Three method families**, compared on the same instances:

1. **MIP only**: CPLEX (or SCIP) on big-M, split or perspective formulations, with branch-and-bound or branch-and-cut.
2. **NN only**: an MLP and a bipartite GNN, decoded raw, by projection, or through a solver-free PyTorch QP layer
   (optionally with 16 sampled supports).
3. **Hybrids**: the GNN's inclusion probabilities steer the solver: fix-and-solve, trust-region predict-and-search,
   MIP start, learned dive, cascade, and the final **combined pipeline** (`cascade_fix`).

**Main findings** (from `papers/paper/`):

- **The formulation decides the difficulty.** Big-M was almost never solved to optimality within 10 s, even at 50 assets.
  Perspective was solved at 300 assets in a few seconds.
- **CPLEX's defaults are unreliable on the perspective MISOCP.** Outer approximation with the default cone tolerance
  gave false "optimal" certificates on 18% of runs. The code therefore forces a QCP at every node
  (`miqcpstrat=1`) with `qcpconvergetol=1e-9`.
- **Raw NN outputs are never feasible.** Penalty and Lagrangian training shrink violations but do not remove them.
- **GNN + QP layer** is feasible on 87–95% of instances, a few % from the optimum, and 100–500× faster than CPLEX.
- **Fix-and-solve** (fix the 70% most confident binaries) keeps the optimum while making CPLEX 3–4× faster.
  Warm starts and trust regions do not speed it up.
- **Best method: the GNN-relax pipeline.** The relaxation feeds the GNN, then 16 sampled supports go through the QP
  layer, a 1% cascade checks the result against the relaxation bound, and anything rejected gets a fix-70% repair.
  It returned the optimum on 96% (in-distribution) and 92% (Nasdaq-100) of instances at about 4× speed-up. At 200 and
  300 assets every portfolio was within 0.42% of the optimum, at median speed-ups of about 31× and 50×.
- **Verification.** The flipped-region certificate makes every returned portfolio provably within the threshold at a
  median speed-up of about 3×.
- **CPLEX vs SCIP** (`experiments/compare_solvers.py`, §16). With CPLEX doing its solves, the GNN-relax pipeline is
  4–6× faster than CPLEX and 9–10× faster than the free SCIP solver, at the same accuracy. With SCIP doing every solve
  it is no faster than SCIP itself, because SCIP's convex relaxation (which the network reads) takes about 0.5 s where
  CPLEX's barrier takes about 0.01 s. **With the relaxation solved by Clarabel** (a free interior-point solver) and the
  repair by SCIP, a fully free setup, the pipeline is 3.5–5× faster than SCIP and still 2.8–3.0× faster than CPLEX
  alone, at the same accuracy.

---

## 2. Repository state and history

- Remote: `github.com/taseen-islam/NNvsMIP`. `main` and `nn_code` point at `c3107c9` ("committing stats files so
  notebook runs properly"). `scip_solver` (current, pushed) is one commit ahead at `6873c38` ("Adding SCIP and
  Clarabel version for an open-source non-commercial version of using CPLEX as the MIP solver"). It is not yet merged
  into `main`. `add-research-code` (`a611c28`) is an older, separate history.
- Commit history on `main`: `6dc0d40` initial → `b1e4372` all MIP/NN/hybrid code with data and results →
  `bd8dd5e` integration guides → `c3107c9` stats files (`stats/__init__.py`, `style.py`, `report.py`).
- **`6873c38` on `scip_solver`: the SCIP backend refactor and Clarabel** (30 files, +3,256/−514).
  - New: `mip/base.py` (solver-neutral model), `mip/solver.py` (backend dispatcher), `mip/scip_solver.py`
    (PySCIPOpt backend), and this `KNOWLEDGE.md`.
  - Modified: `mip/cplex_solver.py`, now a thin backend built from `base.build_spec` and down from a self-contained
    file.
  - Modified: every experiment script, which now takes `--solver` and writes through `raw_dir()`.
  - Modified: `hybrid/methods.py`, where every function takes `solver=`.
  - Modified: `experiments/common.py`, which gained per-solver folders and `Predictor(name, solver=None)`.
  - New: `experiments/compare_solvers.py` (the pipeline vs CPLEX vs SCIP) and `mip/clarabel_relax.py` (Clarabel
    relaxations, `relax_solver="clarabel"`).
  - Modified: `tests/test_core.py`, which now tests both solvers and their agreement.
  - Modified: the notebook (`SOLVER` setting), `README.md`, both guides, `requirements.txt` (`pyscipopt`,
    `clarabel`), `experiments/run_all.py` (`--solver`, `--relax-solver`) and `stats/report.py`
    (`REPORT_RAW`/`REPORT_OUT`).
  - **CPLEX behaviour is unchanged by the refactor**: 161 recorded outputs of every solver entry point and hybrid
    method (statuses, objectives, bounds, node counts, weights, pools, trajectories) are bit-identical to the original
    code.
  - SCIP and Clarabel results so far: only `results/raw/solver_comparison_{test,real_test}.csv` (all six methods,
    40 instances per set; §16). These two files are **untracked**. There is no `results/raw_scip/`,
    `results/raw_scip_clarabel/`, `results/models_scip/` or `data/cache/instances_scip/` yet.
- Still untracked: the two solver-comparison CSVs, `data/exploration.ipynb`, `data/update_features_guide.py`,
  `papers/*` (paper, concise paper, model doc, reference PDFs, helper scripts) and the proposal PDF at the root.
- `.gitignore`: `venv/`, `.venv/`, `__pycache__/`, `*.pyc`, `.env`, **`data/cache/`**, `.DS_Store`, `.claude/`,
  `papers/*_overleaf.zip`, `results/figures/`, `results/tables/`. `results/raw/` and `results/models/` **are tracked**.

---

## 3. Repository map

| Path | What it is |
|---|---|
| `mip/formulation.py` | `Instance`, `objective`, `check`, `band_slack`, `Label`, `pool_marginals`, `save_dataset`/`load_dataset`, `OBJ_SCALE=1e4` |
| `mip/base.py` | Solver-neutral pieces. `MIPConfig`, `REFERENCE`, `SolveResult`, `SolverError`, `CommunityEditionLimit`, `get_solver`, `get_relax_solver` (`RELAX_SOLVERS = ("clarabel",)`), `model_size`. Also `ModelSpec`, `build_spec` (the three models as data), `build_support_spec` (fixed-support QP), and `ModelBase` (column layout plus the fix/trust-region/flip-row/start hooks) |
| `mip/solver.py` | **The interface to import.** `solve_mip`, `solve_relaxation` (with `relax_solver=`), `solve_support_qp`, `PortfolioModel`, `set_solver`, `set_relax_solver`, `backend`, `solver_errors`; re-exports `base` |
| `mip/cplex_solver.py` | CPLEX backend: `PortfolioModel`, `RETRY_LADDER`, status codes, `_Trace` callback, `_plain_branch_and_bound` |
| `mip/clarabel_relax.py` | `solve_relaxation` with Clarabel (interior-point conic solver): the relaxed `build_spec` model, perspective cones as 3-dim second-order cones; `bound` = dual objective |
| `mip/scip_solver.py` | SCIP backend (PySCIPOpt): one epigraph for the objective, scaling (`_Loaded`), 1e-4 stopping gap for continuous solves, 1e-5 MIP gap floor, error handling and retry, status mapping, `_Trace` event handler |
| `neural_network/features.py` | `encode` (instance → bipartite graph arrays), `collate`, slot layout constants |
| `neural_network/models.py` | `BipartiteGNN`, `MLPBaseline`, `_HalfConv`, `count_parameters` |
| `neural_network/train.py` | `TrainConfig`, `train`, `loss_fn`, `violations`, `EncodedSet`, `evaluate`, `save_model`, `load_model`, `predict` |
| `neural_network/qp_layer.py` | Batched OSQP-style ADMM in PyTorch plus KKT polish: `support_qp_data`, `admm`, `polish`, `solve_supports` |
| `neural_network/decode.py` | `decode_raw`, `decode_project`, `decode_qp`, `decode_sample`, `sample_supports`, `top_k`, `Decoded` |
| `hybrid/methods.py` | `bench_topk`, `relax_round`, `predict_qp`, `confident_fixings`, `fix_and_solve`, `search_sets`, `predict_and_search`, `warm_start`, `learned_dive`, `cascade`, `flipped_region_bound`, `cascade_fix`, `SUBMIP` |
| `data/synthetic.py` | `SynthSpec`, `generate`, `generate_many`, `portfolio_targets`, `perturb`, `project_box_simplex` |
| `data/real_instances.py` | `RealMarket` (instances from `panel.parquet`), `backtest_spec`, `FACTORS`, `BETAS`, `PANEL`, `FIRST_DATE` |
| `data/dataloader.py` | `DataLoader`/`DataLoaderConfig`: the Yahoo + Fama-French + fundamentals feature panel (about 1,200 lines). Also `feature_columns`, `target_columns`, `returns_matrix`, `shrunk_covariance`, `factor_covariance` |
| `data/nasdaq.py` | `NasdaqHoldings`: Nasdaq-100 weights from QQQ SEC N-PORT filings, membership history |
| `data/build_dataset.py` | CLI that builds `data/cache/panel.parquet` |
| `data/features.md` | Column-by-column reference of the panel (plus coverage/range appendix) |
| `data/update_features_guide.py` | Checks `features.md` against `DataLoader.ALL_PROPERTIES` (also a pytest test) |
| `data/exploration.ipynb` | Scratch notebook (yfinance, DataLoader, panel plots) |
| `portfolio/` | Backtesting and performance analytics (`construction`, `backtest`, `metrics`, `characteristics`, `objectives`, `plotting`) |
| `experiments/` | One script per experiment (`exp0`–`exp7`), plus `make_datasets`, `train_models`, `tune_mlp`, `check_timing`, `compare_solvers`, `run_all`, and the shared `common.py` |
| `stats/metrics.py` | `Outcome`, `evaluate`, `conditioning`, `primal_integral`, `FEAS_TOL=1e-5` |
| `stats/report.py` | Builds every table/figure and `numbers.json` of the paper from `results/raw/*.csv` |
| `stats/style.py` | Figure style, colour families, number formatters, `latex_table` |
| `tests/test_core.py` | Numerical self-checks (both solvers) |
| `run_new_dataset.ipynb` | Runs every method on a user parquet dataset with six Fama-French factors |
| `results/raw/` | One CSV per experiment (tracked). `unattended_run/` (discarded timings) and `before_cache_fix/` (backtest before the Predictor cache fix) are historical |
| `results/models/` | Trained networks (`*.pt`, tracked) |
| `results/logs/` | Logs of every run (46 files) |
| `results/custom/<name>/` | Outputs of `run_new_dataset.ipynb` (currently `nasdaq100_panel/`) |
| `papers/paper/` | Full report LaTeX (generated `tables/`, `figures/`, `numbers.json`) |
| `papers/paper_concise/` | Concise report (own text, shares tables/figures with `paper/`) |
| `papers/model_doc/` | Short "GNN + CPLEX hybrid model" document (TikZ diagrams) |
| `papers/*.pdf` | Reference papers, reading notes, compiled report versions |
| `papers/check_latex.py`, `papers/make_overleaf_zip.py` | LaTeX structural checker; Overleaf zip packager |
| `data/cache/` (ignored) | `panel.parquet` (about 66k rows × 129 cols), `instances/*.pkl` (labelled datasets), `nasdaq/` (N-PORT CSVs, membership history, ISIN→ticker cache) |

Import style: scripts are run as modules from the repo root (`python -m experiments.exp1_accuracy`). Several modules
also do `sys.path.insert(0, ROOT)` so they work as scripts. `data/dataloader.py`, `data/nasdaq.py` and
`data/build_dataset.py` import each other as top-level modules (`from dataloader import ...`), and
`portfolio/objectives.py` adds `data/` to `sys.path` for that reason.

---

## 4. The optimization problem (`mip/formulation.py`)

```
minimize    OBJ_SCALE · (w − b)ᵀ Σ (w − b)         Σ = B Σ_f Bᵀ + diag(d),  OBJ_SCALE = 1e4  (→ %²)
subject to  Σ w = 1                                budget
            Σ z ≤ K                                cardinality
            ℓ_i z_i ≤ w_i ≤ u_i z_i                min buy-in / max position (w_i = 0 if not held)
            lo ≤ A w ≤ hi                          factor / alpha / sector bands (±inf allowed)
            ½ Σ |w_i − w_prev_i| ≤ T               one-way turnover (optional)
            z ∈ {0,1}^N
```

- `sqrt(objective)` is the annualised ex-ante **tracking error in %** (`Instance.tracking_error`).
- The objective is **strictly positive** whenever K < N, since every excluded name costs `d_i b_i²`. That keeps relative
  gaps well defined.
- **Everything is scored with `objective()` and `check()` from this module, never with a solver's reported value.**

### `Instance` fields

`name, B (N,k), Sigma_f (k,k), d (N,), b (N,), K, lower, upper (N, or scalar → broadcast), A (m,N), lo, hi (m,),
row_kind (list of "factor"|"alpha"|"sector"), w_prev (N,)|None, max_turnover|None, meta (dict)`.

- `__post_init__` casts arrays to contiguous float, reshapes `A` to `(m, N)`, and validates that `A`/`lo`/`hi`/`row_kind`
  agree and that turnover has `w_prev`.
- Properties: `n`, `k`, `m`, `has_turnover`, and `level`, which is derived: `"full"` if turnover or any sector row,
  `"factor"` if any band row, else `"basic"`.
- `R` is the (N,k) "risk loadings" with `B Σ_f Bᵀ = R Rᵀ`, from `eigh(Sigma_f)`. **Negative eigenvalues are clipped
  to 0 silently.** `Sigma` is computed lazily. Both caches are dropped on pickling (`__getstate__`).
- `objective(inst, w)` uses the factor structure: `y = Rᵀ(w−b)`, `1e4·(yᵀy + Σ d x²)`.
- `meta` conventions: `source` (`"synthetic"`/`"real"`), `seed`, `date`, `tickers`, `sector`, plus generator
  parameters (`k_frac`, `band`, `tilt`, `sector_band`, `loading_corr`, `factor_cond`, `cap_sigma`, `vol_scale`,
  `perturbed`, `eps`).

### `check(inst, w, z=None, tol=1e-6, hold_tol=1e-7)`

Returns the largest violation per group: `budget`, `negative`, `upper`, `min_buy`, `link` (weight on a name with
z=0, only when `z` is given), `band`, `turnover`. It also returns `max_violation`, `cardinality` (names held beyond K,
an integer), `n_held`, and `feasible` (all ≤ tol and cardinality == 0). Held means `w > 1e-7` unless `z` is given.
Experiments use `tol = FEAS_TOL = 1e-5` (a tenth of a basis point).

### `Label` (a reference solution)

`w, z, objective, bound, gap, status, proven_optimal, runtime, nodes, pool [(obj, z int8)…] best first,
marginals, retries, relax_z, relax_w, relax_bound`.

`pool_marginals(pool, best, temperature=0.01)` weights each pooled solution by `exp(−(obj−best)/(0.01·best))`, so a
solution 1% worse counts e⁻¹ as much. The marginal is the weighted share of solutions holding each asset. These are
the GNN's training targets.

**Do not change `Instance`/`Label` fields**: the pickled datasets depend on them.

---

## 5. The MIP layer (`mip/`)

### 5.1 Solver selection

`mip/solver.py` dispatches to `mip.cplex_solver` or `mip.scip_solver`, imported lazily. **First match wins:**

1. the `solver=` argument
2. `MIPConfig.solver`
3. the `$MIP_SOLVER` environment variable
4. `"cplex"`

**Relaxation solver** (`solve_relaxation` only): a `relax_solver=` argument, then `MIPConfig.relax_solver`, then
`$RELAX_SOLVER` (`--relax-solver`, `set_relax_solver`), otherwise the MIP solver. The only option is `"clarabel"`
(`"none"` or a MIP solver name means the MIP solver). MIP solves, support QPs and `PortfolioModel` (so also
`flipped_region_bound`) always use the MIP solver.

`set_solver(name)` sets `MIP_SOLVER` so spawned workers inherit it. Every experiment's `--solver` calls it, through
`experiments.common.use_solver`. `from mip.cplex_solver import solve_mip, ...` still works (backend-specific, always
CPLEX). `solver_errors()` returns `(SolverError, cplex.exceptions.CplexError)` for broad `except` clauses.

### 5.2 Three formulations (identical integer optima, different relaxations)

| Formulation | Variables | Key idea | Root relaxation |
|---|---|---|---|
| `bigm` | x = w, z | `ℓz ≤ w ≤ uz` | Nearly useless: holds every name at benchmark weight with `z_i = w_i/u_i`; bound ≈ 0 (75–100% below the optimum) |
| `split` | x = a (active weight), z, with `w = b z + a` | `d(w−b)² = d a² + d b²(1−z)`: exclusion becomes a linear fixed charge | About half the big-M root gap; still unsolved at N ≥ 100 in 10 s |
| `perspective` | split + s | `d a²` → `d s` with rotated cone `a² ≤ s z`; convex hull of each separable term → **MISOCP** | 4.4% root gap at 50 assets, falling to 0.12% at 300; every instance solved |

All three use the factor structure: `y = Rᵀ(w−b)` as k free columns with cost `y²`, so the Hessian is diagonal.

**Column layout** (`base.build_spec`): `x (N) | z (N) | y (k) | s (N, perspective only) | t (N, turnover only)`.
`ModelSpec` holds `blocks` (columns with obj/lb/ub/types), `quad` (diagonal of Q in `c'x + ½x'Qx + offset`), `offset`
(`1e4·Σ d b²`), `rows` with senses `L/G/E/R` (R is a range row), `rhs`, `rng`, and `cones` (x, s, z triples meaning
`x² ≤ s z`). Turnover: `t_i ≥ |w_i − w_prev_i|`, `Σ t ≤ 2T`.

`build_support_spec(inst, idx)`: the fixed-support convex QP (`w (|idx|) | y (k) | t`). Names in the support are bounded
in `[ℓ_i, u_i]`, and the weight of names dropped from `w_prev` counts against turnover.

### 5.3 `ModelBase` hooks (used by the hybrids)

| Hook | Effect |
|---|---|
| `fix(zero, one)` | Bounds `z_i = 0` / `z_i = 1` |
| `add_trust_region(zero, one, delta)` | `Σ_{zero} z + Σ_{one}(1−z) ≤ Δ` (Han et al. predict-and-search) |
| `add_flip_row(zero, one)` | `Σ_{zero} z + Σ_{one}(1−z) ≥ 1` (at least one fixing overturned) |
| `add_row(cols, vals, sense, rhs)` | Any extra linear row |
| `add_start(w, z)` | Full MIP start (`full_vector` reconstructs x, y, s=x², t) |
| `weights_from(x, round_z)` | (w, z) from a solution vector; rounds z and zeroes w where z=0 for MIPs |

`build_time` (model construction) is **included in `SolveResult.runtime`** so timings are honest.

### 5.4 `MIPConfig` and presets

`MIPConfig(formulation="perspective", algorithm="bc", time_limit=60, mip_gap=1e-4, threads=1, miqcp_strategy=1,
qcp_tol=1e-9, emphasis=0, numerical_emphasis=False, seed=None, pool=False, trajectory=False, solver=None,
node_limit=None, relax_solver=None)`. It is frozen; `label` gives e.g. `"cplex-perspective-bc"`.

- `REFERENCE = MIPConfig(perspective, bc, time_limit=120, mip_gap=1e-6, pool=True)`: labelling.
- `SUBMIP = MIPConfig(perspective, bc, time_limit=60, mip_gap=1e-4)` (in `hybrid/methods.py`): every hybrid's solve,
  and the "CPLEX 0.01% gap" baseline.
- `algorithm="bb"` turns everything off except branching. CPLEX: traditional search, no cuts, no heuristics, no
  probing. SCIP: general-purpose separators and the other constraint handlers' cuts off, heuristics off, no probing.
  The nonlinear constraint handler's own cuts stay on, because they are how SCIP solves each node's convex relaxation
  (CPLEX's `bb` also solves every node QP). Switching all separation off made SCIP's `bb` time out.

### 5.5 `SolveResult`

`status, status_code, w, z, objective (project's own), reported_objective (solver's), bound, gap, nodes, runtime
(build + solve, summed over retries), solve_time, det_ticks (CPLEX only; nan for SCIP), proven_optimal, feasible,
infeasible, retries, pool, trajectory [(t, incumbent obj, bound, nodes)]`. `retries` counts CPLEX's 3019 ladder
steps, or is 1 when a SCIP solve was rebuilt with numerics emphasis after an error.

### 5.6 CPLEX backend specifics (`mip/cplex_solver.py`)

- Streams are silenced, sense is minimize, and `absmipgap = 1e-9` is set for MIPs.
- Perspective: `barrier.qcpconvergetol = qcp_tol` (1e-9), `mip.strategy.miqcpstrat = 1` (QCP at every node).
  **These are correctness settings.** The default (2 = outer approximation) gave false optimality certificates.
- Status codes. MIP optimal: 101, 102. MIP infeasible: 103, 119. Continuous optimal: 1. Continuous infeasible: 2, 3, 4.
- **Error 1016 → `CommunityEditionLimit`.** The Community Edition allows at most 1000 variables and 1000 constraints.
  `model_size()` gives `n_var = 2N + k + N (persp) + N (turnover)` and `n_row = k + 2 + 2N + m + (2N+1 turnover) +
  N (persp)`. That caps N at **300 at the factor level, about 190 at the full level**.
- **Error 3019** ("failure to solve MIP subproblem"; the barrier failed on a node QCP) returns status code 3019, and
  `solve_mip` walks `RETRY_LADDER` with the remaining time budget:
  1. `qcp_tol=1e-8` plus numerical emphasis
  2. `qcp_tol=1e-7` plus numerical emphasis
  3. `miqcp_strategy=2` (OA) at 1e-9 plus numerical emphasis

  `solve_relaxation` retries the first two steps whenever the relaxation is neither optimal nor infeasible. This
  happened on about 2% of the Nasdaq-100 instances.
- `solve_support_qp`: `barrier.convergetol = 1e-10`; `bound = objective` and `gap = 0` when optimal.
- `_pool()`: distinct z vectors from CPLEX's solution pool, best first.
- `_Trace` (`MIPInfoCallback`): logs each improving incumbent.

### 5.7 SCIP backend specifics (`mip/scip_solver.py`)

Every rule below was found by testing against CPLEX on synthetic (30–300 names) and Nasdaq-100 instances.

- **Objective.** SCIP objectives are linear, so `½x'Qx` becomes one epigraph `η ≥ Σ c_j x_j²` with cost 1
  (`EPIGRAPH = "single"`). One epigraph per term (`"separable"`) allows a tolerance violation per term: it made
  continuous relaxations at 100–300 names slower and less accurate (the split relaxation at 300 names timed out), at
  the same MIP speed.
- **Cones** stay quadratic, `c_i a² ≤ s'_i z` (`CONE_FORM = "quadratic"`). The equivalent norm form
  `√((2√c·a)² + (s'−z)²) ≤ s'+z` gave accurate points but bounds 43–72% too low, and every solve hit its time limit.
- **Scaling** (`_Loaded`): the objective weight of every nonlinear term is moved into its constraint (epigraph cost 1,
  perspective columns `s' = S·d·s` with cost 1). Otherwise SCIP's 1e-6 feasibility tolerance times weights up to 1e4
  made "optimal" solutions up to 0.4% worse than CPLEX's. `values()` and `start()` convert between scaled and spec
  columns.
- **Continuous solves** (relaxations, support QPs) stop at `CONTINUOUS_GAP = 1e-4`. SCIP bounds a convex problem with
  cutting planes and finds points with Ipopt (bundled). The points are accurate, but the cut bound stalls 1e-5 to 1e-4
  short of the optimum, and with SCIP's default gap of 0 it branched on continuous variables until the time limit
  (tightening `numerics/feastol` to 1e-8 or 1e-9 did not help). The support QP also gets `SUPPORT_QP_TIME_LIMIT = 60` s.
  - Support QPs match CPLEX to about 1e-7 in 0.1–0.2 s (CPLEX: about 1 ms).
  - A relaxation's `bound` is SCIP's dual bound: valid, but below CPLEX's barrier value by 5e-5 to 1e-4 (split) and
    0.05–0.16% (perspective), whose `z̄` also differs by up to 3e-3. The gap comes from SCIP points that use the
    feasibility tolerance: with `z` fixed to SCIP's values, CPLEX's best was 15.33 against 12.94. CPLEX's own value is
    stable to 1e-9 across barrier tolerances, so **CPLEX's relaxation bounds in the paper are sound**.
  - The big-M relaxation can hit the time limit at about 100 names. A relaxation stopped by the time limit still
    returns its best point and the valid dual bound, with `proven_optimal = False`.
- **MIP gaps of at least `SCIP_MIN_MIP_GAP = 1e-5`.** At 1e-6 on the perspective model SCIP branched for 300,000 nodes
  and aborted ("unresolved numerical troubles in LP"), or hit the time limit, where 1e-5 took 0.3 s. Smaller requested
  gaps (`REFERENCE`'s 1e-6) are raised to 1e-5. Even 1e-5 is not always reached: one n=100 instance stalled at 2.3e-5
  (its solution was within 2e-8 of the optimum).
- **Errors.** If SCIP aborts after finding a solution, the result keeps the best solution and the valid dual bound
  (status `"error: …"`, code 999, not proven optimal). If it aborts before, `solve_mip` and `solve_relaxation` rebuild
  the model and retry once with numerics emphasis (`retries = 1`).
- Statuses: `"optimal"` and `"gaplimit"` count as proven optimal; `status_code = 1000 + index in STATUSES`.
- CPLEX emphasis is mapped to SCIP emphasis (0 none, 1 feasibility, 2 optimality, 3 phase-proof, 4 phase-feas,
  5 feasibility). Numerical emphasis → `NUMERICS`.
- **No counterpart** of `miqcp_strategy`, `qcp_tol`, the retry ladder or deterministic ticks (`det_ticks` is nan).
  `threads` is ignored (SCIP uses one thread). `exp0` skips its two CPLEX-only configurations under SCIP.
- `SILENCE_NATIVE_OUTPUT = True` redirects fds 1 and 2 to /dev/null while SCIP solves, because SoPlex warnings
  ("Cannot set feasibility tolerance to small value … without GMP") bypass `hideOutput()`. Verified not to cause
  any solver error.
- **Speed vs CPLEX** (single thread): perspective B&C at a 1e-4 gap about equal at 100 names and 2–4× slower at 30
  and 300; at a 0.01% gap 1.3–1.8× slower on `test` and `real_test` (median); big-M B&C about 50× slower; continuous
  solves 100× slower or more. SCIP has no size limit.

---

## 6. The neural networks (`neural_network/`)

### 6.1 Encoding (`features.py`)

Each instance becomes a **bipartite graph**: one node per asset, and one node per "row" (constraints, plus the k
rotated risk factors, which is how the quadratic objective enters the graph). Rows live in **fixed slots**; unused
slots are masked.

```
SLOT_TYPE = budget | cardinality | factor ×6 | alpha | sector ×12 | risk ×6 | turnover   → N_ROWS = 28
N_ASSET = 18 asset features, N_ROW = 7 (one-hot type) + 6 = 13 row features
```

**Asset features (18)**, all scale-free and permutation-equivariant:

| # | Name | Definition |
|---|---|---|
| 1 | `log_rel_bench` | `clip(log(N·b), −6, 4)/2` |
| 2 | `bench_x_K` | `clip(K·b, 0, 5)` |
| 3 | `rel_idio_vol` | `√d / √median(d) − 1` |
| 4 | `log_rel_excl_cost` | `clip(log(e/mean e), −9, 6)/3`, `e = d b²` |
| 5–6 | `rank_bench`, `rank_excl_cost` | percentile ranks |
| 7–8 | `upper_x_K`, `lower_x_K` | `clip(K·u, 0, 5)/5`, `K·ℓ` |
| 9 | `bench_over_upper` | `clip(b/u, 0, 3)` (divides by zero if `u = 0`) |
| 10 | `factor_risk_share` | factor var / total var of the name |
| 11 | `beta_to_bench` | `(Σb)_i / (bᵀΣb) − 1` |
| 12 | `K_over_N` | |
| 13–15 | `has_prev`, `prev_x_K`, `held_prev` | previous holdings |
| 16–18 | `has_relax`, `relax_z`, `relax_w_x_K` | continuous relaxation (zero unless passed). **These make "GNN-relax".** |

**Rows and edges:**

| Row | Edge weight | Extra features |
|---|---|---|
| budget | 1 | none |
| cardinality | 1 | `K/N` |
| factor / alpha | standardised coefficient `(a−ā)/sd` | `10·clip((lo−aᵀb)/sd, ±1)`, same for hi, has-lo, has-hi, standardised bench exposure |
| sector (largest bench weight first, at most 12) | 0/1 membership, edges only to members | `10(lo−aᵀb)`, `10(hi−aᵀb)`, 1, 1, `aᵀb` |
| risk (rotated factors, largest variance first) | `(r−r̄)/√median(d)` | variance share, bench exposure |
| turnover | `K·w_prev`, edges only to held names | `T` |

`encode` also returns raw arrays for the constraint-aware losses: `A`, `lo`, `hi` padded to 19 band rows (±1e9 for
absent rows), `band_scale` (0.1 for sectors, else the row sd), `R/√med(d)`, `d/med(d)`, `upper`, `lower`, `b`, `K`.
`collate` stacks same-N encodings into float32 tensors.

**Hard limits of the shipped encoder:**

- It raises if `k ≠ 6`.
- A 7th factor row overwrites the alpha slot.
- More than 12 sectors are silently truncated.
- Infinite sector `lo`/`hi` gives inf features.

See `AGENT_INTEGRATION_GUIDE.md` Phase 3 for the planned configurable `EncoderSpec`, which is not implemented.

### 6.2 Models (`models.py`)

- **`BipartiteGNN(hidden=64, rounds=3)`, 218,050 parameters.**
  - Asset and row embeddings: 2-layer MLP plus LayerNorm.
  - Each round has two `_HalfConv`s (assets→rows, then rows→assets). Message:
    `m = mean_s relu(W_s h_s + W_t h_t + W_e e)`; coefficient-weighted sum `l = mean_s e·W_l h_s`;
    update `h ← LayerNorm(h + MLP([h, m, l]))`.
  - The heads read the concatenation of every round's asset state (skip connections).
  - Outputs: `logit` (inclusion) and `w` (regression output / K).
  - Works for any N. Memory is `batch × rows × N × hidden`.
- **`MLPBaseline(n_assets, hidden=512, depth=3)`, about 3.2M parameters.**
  - Flattened `asset`, `edge·mask` and `row` arrays, with assets sorted by benchmark weight (canonical order).
  - **Fixed N** (the shipped one is N=100).

### 6.3 Training (`train.py`)

`TrainConfig(model="gnn", constraint="none", label="marginal", relax_features=False, hidden=64, rounds=3,
mlp_hidden=512, mlp_depth=3, n_assets=100, epochs=40, batch_size=32, lr=2e-3, weight_decay=1e-5, beta_w=1.0,
penalty=10.0, dual_lr=2.0, seed=0, device="auto")`.

- **Loss** = `BCE(logit, target) + beta_w · MSE(K·w, K·w_ref) + constraint term`. Target = pool marginals
  (`label="marginal"`) or the optimal z (`"optimal"`).
- Constraint terms are computed on the raw outputs, over six violation measures: budget, neg, upper, band, link
  (`w > u·p`) and card.
  - `penalty` adds `10 · Σ mean(v²)`.
  - `lagrangian` adds `Σ λ_c · mean(v_c)`, with `λ_c += dual_lr · mean violation` after each epoch (Fioretto et al.).
- Optimizer: AdamW with OneCycleLR (10% warm-up) and gradient-norm clip 5.
- **Model selection**: the epoch with the lowest validation `bce + beta_w·mse` (the constraint term is excluded, so the
  constraint variants are compared at their best fit).
- `support_recall` ("recall@K"): the share of the reference's held names inside the network's top-K.
- `EncodedSet` encodes once and **buckets by N** (a batch needs one N).
- `device="auto"` means CPU, which was about 6× faster per epoch than Apple MPS for graphs this small.
- `save_model` writes `{state, config (asdict), history}`. `load_model` returns `(model.eval() on CPU, TrainConfig,
  history)`. `predict(model, inst, encoded)` returns `(sigmoid probabilities, raw w)` as numpy.

### 6.4 QP layer (`qp_layer.py`): the solver-free constraint layer

It solves the fixed-support QP for many supports at once, **without CPLEX**.

- Variables are scaled to `x = K·w` (and `t = K·|w − w_prev|` with turnover). P is divided by its mean diagonal. Every
  constraint row has unit norm. Rows are budget, bands, box (identity) and turnover rows. An empty sector row is
  replaced by `0` with bounds (0 must lie in the band).
- `admm`: batched OSQP iteration (`rho=0.3, sigma=1e-6, alpha=1.6, max_iter=2000, eps=1e-7, check_every=20`).
  - Equality rows get rho×1e3.
  - Residual balancing re-factorises (matrix inverse) when the ratio is outside [1/3, 3].
  - A problem counts as **stalled/infeasible** if its primal residual is still > 1e-3 after 400 iterations without
    halving over 200.
- `polish`: guesses the active set from the duals and solves the regularised KKT system with 3 refinement steps.
  Returns None if a guessed-inactive constraint is violated.
- `solve_supports(inst, supports, w_start)` returns `SupportSolution(w | None, iterations, converged, polished,
  residual)`. Accepted if converged or primal residual < 1e-5.
- It agrees with CPLEX's QP to 1e-7 relative. Warm-starting from the network's weights did **not** reduce iterations
  (median 40 either way).

### 6.5 Decoders (`decode.py`), the constraint-awareness ladder

| Decoder | What it does | Guarantees |
|---|---|---|
| `decode_raw` | z = 1[p>0.5], w as predicted | nothing |
| `decode_project` | top-K names, `project_box_simplex` of predicted weights | budget, cardinality, bounds; **not** bands/sectors/turnover |
| `decode_qp` | top-K names → QP layer | every constraint, whenever that support admits a feasible portfolio |
| `decode_sample` | top-K plus Gumbel-perturbed top-K supports (`n_samples=16`, `temperature=1`, up to 4× tries for distinct sets) → one batched QP → best feasible by objective | same; fewer "no candidate" failures |

Candidates always hold **exactly K** names. `decode_sample` may return `w=None` (no support feasible) and may produce
fewer than `n_samples` supports.

---

## 7. Hybrid methods (`hybrid/methods.py`)

Every function returns `stats.metrics.Outcome(w, z, runtime, status, nodes, info)`. `runtime` covers solver work only;
the caller adds network time. All take `solver=`.

| Function | Defaults | What it does |
|---|---|---|
| `bench_topk(inst)` | | K largest benchmark names + support QP (non-learned control) |
| `relax_round(inst)` | | perspective relaxation; K largest `z̄ + 1e-6·w̄` + support QP (control) |
| `predict_qp(inst, p)` | | top-K of p + support QP (fix everything, coverage 100%) |
| `confident_fixings(p, K, coverage)` | | the `round(coverage·N)` binaries with largest `abs(p−0.5)`; ones = those with p>0.5 (at most K, most probable first), zeros = rest |
| `fix_and_solve(inst, p, coverage=0.7)` | `SUBMIP` | fix them, solve the sub-MIP (Nair et al. neural diving) |
| `search_sets(p, K, r0, r1)` | | r0 share of the N−K least probable (predicted 0) and r1 share of the K most probable (predicted 1) |
| `predict_and_search(inst, p, r0=0.9, r1=0.5, delta=2, start=None)` | `SUBMIP` | trust region over those sets (Han et al.) |
| `warm_start(inst, p)` | `SUBMIP` | MIP start from the `predict_qp` portfolio |
| `learned_dive(inst, p, rounds=5)` | | fix N/rounds binaries per round (disagreements with the relaxation first, then confidence), re-solve the relaxation, undo infeasible rounds, then support QP (Paulus & Krause) |
| `cascade(inst, p, candidate, threshold=0.02, r0=0.9, r1=0.5, delta=3)` | `SUBMIP` | accept the candidate if `(f−L)/f ≤ threshold`, else trust-region repair warm-started from it |
| `flipped_region_bound(inst, zeros, ones)` | | relaxation + flip row. Returns its value if optimal, **+inf if infeasible, −inf if it fails** |
| `cascade_fix(inst, p, candidate, threshold=0.02, coverage=0.7, verify=False, certificate="relax", relaxation=None)` | `SUBMIP` | **the combined pipeline**, below |

### `cascade_fix` logic (exactly)

1. `rel = relaxation or solve_relaxation(inst)`. `L = rel.bound` if feasible, else nan.
   `start = (cand, cand > 1e-7)` if there is a candidate.
2. If there is a candidate and L is finite and `(f(cand) − L)/f(cand) ≤ threshold`: **accept**, path `"accept"`, with
   `certified_gap`.
3. Otherwise fix `confident_fixings(p, K, coverage)` and solve with the start. Path `"fix"`, `cert = L`.
4. If the repair is infeasible or returns nothing: full solve with the start. Path `"fallback"`.
5. Otherwise, if `verify`: `cert = L` (or −inf).
   - If `certificate == "flipped"` and the gap to cert > threshold: `cert = max(cert, min(L_in, L_out))`, where
     `L_in` = the repair's MIP bound and `L_out` = `flipped_region_bound`.
   - If still above threshold: full solve from the repaired portfolio. Path `"verified fallback"`.
6. If nothing was found but a candidate exists, return the candidate (`"repair failed, candidate kept"`).

`info` carries `path`, `bound`, `certificate_bound`, `proven_optimal`, `infeasible`, `retries`.

**Why the flipped-region bound is valid:** the repair proves the portfolio optimal (to its gap) inside the region where
all fixings hold (bound `L_in`). Any better portfolio overturns at least one fixing, which is exactly the region
`Σ_{F0} z + Σ_{F1}(1−z) ≥ 1`, whose relaxation bounds it from below (`L_out`). So
`max(L_relax, min(L_in, L_out))` is a global lower bound.

---

## 8. The headline model: the GNN-relax pipeline

```python
import torch
from mip.solver import solve_relaxation
from neural_network.features import encode
from neural_network.train import load_model, predict
from neural_network.decode import decode_sample
from hybrid.methods import cascade_fix

torch.set_num_threads(1)
model, cfg, _ = load_model("results/models/gnn_relax.pt")      # cfg.relax_features is True

def gnn_relax_pipeline(inst, verify=False, threshold=0.01, coverage=0.7, n_samples=16, seed=0):
    rel = solve_relaxation(inst)                                         # 1. perspective relaxation: z̄, w̄, bound L
    p, w_hat = predict(model, inst, encode(inst, (rel.z, rel.w) if rel.feasible else None))   # 2. GNN
    cand = decode_sample(inst, p, w_hat, n_samples=n_samples, seed=seed).w   # 3-4. 16 supports + QP layer (may be None)
    return cascade_fix(inst, p, cand, threshold=threshold, coverage=coverage,  # 5. 1% cascade  6. fix-70% repair
                       verify=verify, certificate="flipped", relaxation=rel)   # 7. fallback; reuse rel (count once)
```

| Preset | Arguments | Use |
|---|---|---|
| `paper` | `verify=False` | throughput (backtests, scenarios); has a tail (one 76% gap in 150) |
| `certified` | `verify=True, certificate="flipped"` | every portfolio within the threshold, about 3× median speed-up |
| `exact_large` | `threshold=0.001, coverage=0.8` | a few hundred names: 97.5% optimal, worst 0.034%, 5.8× |

Do not use `certificate="relax"` with `verify=True`: it sends about two thirds of instances to a full solve and gives
no speed-up. At 1,000+ names use coverage ≥ 0.8 (70% of 3,000 leaves 900 free binaries).

In the experiments the relaxation is solved inside `Predictor.__call__` (stored in `pred.relaxations[inst.name]`), so
it counts in the network's time and is passed to `cascade_fix(relaxation=...)` so it is not solved twice.
`run_new_dataset.ipynb` uses exactly this as `"gnn_relax: certified pipeline 1%"`.

---

## 9. Data (`data/`)

### 9.1 Synthetic instances (`data/synthetic.py`)

`generate(SynthSpec(...), seed)` is deterministic per (spec, seed). `SynthSpec` defaults:

| Field | Default | Meaning |
|---|---|---|
| `n_assets`, `n_factors`, `level` | 100, 6, `"factor"` | |
| `loading_corr` | (0.0, 0.6) | pairwise correlation of the k−1 style loading columns (collinearity knob) |
| `factor_cond` | (2, 30) | eigenvalue ratio of the factor correlation matrix (geometric spectrum) |
| `idio_vol` | 0.25 | log-normal idio vol around 25% (σ 0.35 in logs) |
| `cap_sigma` | (0.6, 1.4) | log-normal cap dispersion → benchmark concentration |
| `k_frac` | (0.10, 0.30) | K/N; K is clipped to [5, N/2] |
| `upper_mult`, `lower_mult` | (2.5, 4.0), (0.10, 0.30) | `upper = mult/K` (≤ 1), `lower = mult/K` |
| `band` | (0.04, 0.12) | exposure band half-width in loading sds |
| `tilt`, `n_tilts` | 0.10, 2 | band-centre shifts on 2 random style factors |
| `alpha_tilt` | (0.0, 0.15) | alpha floor above benchmark, in alpha sds |
| `n_sectors`, `sector_band` | 8, (0.03, 0.08) | sector bands ± around benchmark weight (full level) |
| `turnover` | (0.30, 0.60) | one-way limit vs a random previous K-name portfolio (full level) |
| `vol_scale` | 1.0 | multiplies every volatility (regime) |

Market loadings ~ N(1, 0.3²); style loadings have sd 0.6. Factor vols: 16–20% for the market, 3–10% for styles. Alpha =
`0.5·z(style 1) + √0.75·noise`. Sector sizes are Dirichlet(2).

- `portfolio_targets(rng, spec, B, b, alpha, sector)`: **shared by synthetic and real data**, so both draw constraints
  from the same distribution. It bands **every** factor plus one alpha row (factor/full) and adds sector rows plus
  turnover at full.
- `generate_many(n, sizes, levels={level: prob}, seed, prefix, **spec_kwargs)`: sizes cycle; seeds are seed, seed+1, …
- `perturb(inst, "exposures"|"covariance"|"targets", eps, seed)` is used by exp3.
- `project_box_simplex(v, lo, hi)`: projection onto `{Σx=1, lo≤x≤hi}` by bisection.

### 9.2 Real instances (`data/real_instances.py`)

`RealMarket.load()` reads `data/cache/panel.parquet` (1d rows). `market(date)` is point-in-time:

- Universe: index members on that date with all six betas and `idio_vol_60d`, `Weight > 0`, sorted by ticker
  (91–94 names).
- `B` = six rolling Fama-French betas (`Beta_Mkt-RF, Beta_SMB, Beta_HML, Beta_RMW, Beta_CMA, Beta_Mom`), already
  lagged 90 days in the panel.
- `Sigma_f` = 252 × the sample covariance of the last 252 daily factor returns published by `date − 90 days` (it raises
  if fewer than 40).
- `d = idio_vol_60d²`, `b` = renormalised `Weight`, `alpha = alpha_score`, `sector` = Yahoo sector.
- `FIRST_DATE = 2024-07-01` (earlier dates have too few published factor returns).
- `instance(date, spec, seed, w_prev={ticker: w})`, where `w_prev` replaces the random previous portfolio at level full.
- `backtest_spec(level, n_names=25, n_universe=92)`: fixed targets with about 25 holdings, `upper = 3.5/K`,
  `lower = 0.2/K`, bands 0.08 sd with no tilt, alpha floor +0.10 sd, sector band 0.05, turnover 0.30.

### 9.3 The feature panel (`dataloader.py`, `nasdaq.py`, `build_dataset.py`)

- `python data/build_dataset.py [--start 2024-01-01 --end 2026-06-30] [--equal-weight] [--limit N]` writes
  `data/cache/panel.parquet`.
- `NasdaqHoldings` takes Nasdaq-100 weights from **Invesco QQQ (CIK 1067839) N-PORT filings**, quarterly.
  - A snapshot dated at quarter-end Q−1 is labelled quarter Q (no look-ahead; weights drift inside the quarter).
  - It needs `SEC_USER_AGENT` in the environment or `.env` (SEC policy); the rate limit is 5 requests/s.
  - Missing tickers are resolved via yfinance search (cached in `id_to_ticker.json`).
  - Membership history comes from `unliftedq/index-constitution` (cached `nasdaq100_history.csv`).
  - `weight_source="equal"` needs no SEC access.
- `DataLoader` builds a long polars panel (Date × Ticker × Interval) in 8 layers:
  1. Yahoo prices and returns
  2. Fama-French 5 + momentum factors, rolling OLS betas (window 60d / 36mo), `ff_resid`
  3. fundamentals: size, B/M, profitability, investment, accruals, 90-day reporting lag, split-adjusted shares
  4. `Beta_NDX`, `Realized_Vol`, analyst up/downgrade 90-day counts
  5. daily engineered features: returns, momentum, RSI, risk, liquidity, Corwin–Schultz spread, residual momentum
  6. cross-sectional z/rank/sector-z (members only when `index_weights` is given) and composites (`momentum_score`,
     `quality_score`, `lowvol_score`, `alpha_score`)
  7. `fwd_*` targets (**look-ahead, never inputs**)
  8. Yahoo snapshot fields (**not point-in-time**)

  Factor-based features (`Alpha`, `Beta_*`, `idio_vol_60d`, `residual_mom`) are lagged by `factor_lag_days=90`
  because Ken French publishes 1.5–2.5 months late. Warm-up history is fetched automatically and trimmed.
- Current panel: 66,032 rows × 129 cols, 2024-01-02 to 2026-06-29 (624 days), 106 tickers, 91–94 members per date,
  11 sectors (Technology about 43%).
- `feature_columns(panel, cs="z")` gives 36 point-in-time inputs. `target_columns` gives 6 `fwd_*` columns.
- `features.md` documents every column. `python data/update_features_guide.py` checks it against
  `DataLoader.ALL_PROPERTIES`.

The optimizer only uses `Weight`, `In_Index`, `Beta_*`, the six factor returns, `idio_vol_60d`, `alpha_score`,
`sector` and (for backtests) `Returns`. Everything else in the panel is unused by the MIP/NN code.

---

## 10. Experiments (`experiments/`)

### 10.1 Shared machinery (`common.py`)

- Paths: `RESULTS`, `RAW`, `TABLES`, `FIGURES`, `MODELS`, `INSTANCES` (all created on import).
- `add_solver_arg` adds `--solver` and `--relax-solver`; `use_solver(args)` applies both (environment variables).
- Per-solver folders: any choice other than CPLEX alone writes to `<base>` + `results_suffix()` (`_scip`, `_clarabel`,
  `_scip_clarabel`). That covers `raw_dir()`, `models_dir()`,
  `dataset_path(name, write=True)`. **Reading falls back to the CPLEX folders** (`model_path`, `dataset_path`), so a SCIP
  run reuses CPLEX-labelled data and CPLEX-trained networks unless SCIP versions exist.
- `MIXED = {"basic": 0.2, "factor": 0.6, "full": 0.2}`, `TRAIN_END = "2025-06-30"`.
- `label_instance(inst)`:
  - `REFERENCE` MIP (1e-6 gap, pool)
  - re-solve the weights on the optimal support with `solve_support_qp`, kept if not worse
  - build the pool, setting `pool[0]`'s objective to the polished objective
  - compute the gap
  - **store the perspective relaxation** (`relax_z/w/bound`)
  - return None if infeasible
- `label_many(instances, workers)`: spawn pool (default `min(8, cpus−2)`), errors returned as text (solver exceptions
  can't be pickled), infeasible ones dropped. Returns `(instances, labels, info)` with `generated / feasible / errors /
  proven_optimal / numerical_retries / label_seconds`.
- `add_relaxations(name)` back-fills missing relaxations in an existing dataset.
- `write_rows(rows, name)` writes `raw_dir()/<name>.csv` and **adds `solver` and `relax_solver` columns**.
- `Predictor(name, solver=None, relax_solver=None)`: loads `model_path(name)`, calls `torch.set_num_threads(1)`, and
  does timed single-instance inference.
  - If `cfg.relax_features`, it solves the relaxation (with `solver`/`relax_solver`, defaults as in
    `solve_relaxation`) inside the timed call and keeps it in `.relaxations[name]`.
  - **The cache is keyed by name but reused only for the identical object** (`hit[0] is inst`). This is the "cache fix":
    backtest instances of one date share a name but differ in `w_prev`.
- `base_row(inst, dataset, method, **extra)` gives the standard row prefix (`dataset, instance, n, K, level, source,
  method`).

### 10.2 Datasets (`make_datasets.py`) → `data/cache/instances/<name>.pkl`

| Name | Definition | Generated → feasible (proven optimal) |
|---|---|---|
| `train` | 4000, N ∈ {50,100}, MIXED, seed 1,000,000 | 4000 → 3931 (3925) |
| `val` | 400, same, seed 2,000,000 | 400 → 387 |
| `test` | 400, same, seed 3,000,000 | 400 → 390 |
| `test_n200` | 60, N=200, factor | 60 → 60 (1 retry) |
| `test_n300` | 60, N=300, factor | 60 → 60 (3 retries) |
| `ood_collinear` | 100, N=100, `loading_corr=(0.85,0.98)` | 100 → 100 |
| `ood_cardinality` | 100, N=100, `k_frac=(0.32,0.45)` | 100 → 100 |
| `ood_regime` | 100, N=100, `vol_scale=2`, `cap_sigma=(1.4,2)`, `factor_cond=(30,300)` | 100 → 98 |
| `real_train` | Nasdaq-100 dates 2024-07-01 … 2025-06-30, **4 draws/date**, MIXED levels | 1000 → 1000 (998) |
| `real_test` | dates after 2025-06-30, 1 draw/date | 250 → 250 (249) |

Flags: `--only a,b`, `--workers`, `--force`, `--solver`. Existing files are skipped (but relaxations are back-filled).
Summary goes to `results/raw/datasets.json`. Labelling 4,000 train instances took about 20 min on 8 processes.

### 10.3 Trained networks (`train_models.py` → `results/models/<name>.pt`)

| Name | Recipe | Train inst. | Best epoch | Val recall@K |
|---|---|---|---|---|
| `mlp` | MLP, N=100 only, lr 1e-3, 60 epochs | 1997 | 5 | 0.811 |
| `gnn` | GNN, plain supervised (**main synthetic model**) | 3931 | 34 | 0.913 |
| `gnn_n100` | GNN on the MLP's data (N=100 only) | 1997 | 36 | 0.928 |
| `gnn_penalty` | + quadratic constraint penalties | 3931 | 37 | 0.909 |
| `gnn_lagrangian` | + Lagrangian multipliers | 3931 | 38 | 0.883 |
| `gnn_optlabel` | targets = single optimal z | 3931 | 32 | 0.913 |
| `gnn_relax` | `relax_features=True` (**the paper's final model**) | 3931 | 22 | 0.939 |
| `gnn_real` | `gnn` fine-tuned on `real_train`, 20 epochs, lr 5e-4; last 40 dates validate | 840 | 7 | 0.911 |

Flags: `--only`, `--epochs`, `--force`, `--threads`, `--solver`. Writes `training_<name>.csv` (history) and
`training_summary_<name>.csv`. `tune_mlp.py` ran a 6-point grid; the validation loss moved under 2%, so the first
setting was kept (`mlp_tuning.csv`).

Note: **`gnn_relax` has no Nasdaq fine-tuned version.** On `real_test`, the "GNN" pipeline uses `gnn_real` while
"GNN-relax" is synthetic-only.

### 10.4 Experiment scripts

| Script | Proposal § | What | Outputs (`results/raw/`) |
|---|---|---|---|
| `exp0_mip_baseline` | 3.1 | 60 instances (10 per cell: n50/100/200/300 factor, n100 basic/full). Weak: bigm/split × bb/bc at 10 s, 4 parallel. Strong: perspective bb/bc, gap 1%/5%, `cplexdefault` (`miqcp=0, qcp_tol=1e-7`), `oa` (`miqcp=2`), sequential at 60 s. Root gaps of all formulations. MIP emphasis on 20 val instances. Records `false_optimal`, trajectories, primal integral | `mip_baseline_{weak,strong}.csv`, `mip_trajectories_*.json`, `mip_root_gaps.csv`, `mip_emphasis.csv` |
| `exp1_accuracy` | 4.1–4.2 | Every model × decoder on `test` vs reference; heuristics as controls. Models `mlp, gnn_n100, gnn, gnn_penalty, gnn_lagrangian, gnn_optlabel, gnn_relax` (raw); decoded for `mlp, gnn, gnn_lagrangian, gnn_optlabel, gnn_relax`. Records ADMM iterations warm vs cold | `accuracy.csv` |
| `exp2_hybrid` | 3.3 | 60 N=100 `test` (gnn) + 60 `real_test` (gnn_real): CPLEX, coverage sweep {30,50,70,90,100}%, trust regions (k0,k1) ∈ {(0.8,0),(0.9,0.5),(1,1)} × Δ ∈ {0,1,2,4,8}, MIP start (also at 1% gap), CPLEX 1%, learned dive, cascade at {1,2,5,10}%. **Flip test** (Han App. C): corrupt m ∈ {0,1,2,4} reference inclusions → fix all / fix 90% / trust region Δ=2m | `hybrid.csv`, `hybrid_flip.csv` |
| `exp3_sensitivity` | 4.3 | Ladders: loading corr {0,0.5,0.9,0.98}, factor cond {3,30,300,3000}, 30 paired instances per rung (N=100, factor). Perturb exposures/covariance/targets at 1%/5%. `S = ‖Δw‖/‖w‖` for CPLEX, GNN+QP, GNN+search; KKT conditioning, OptNet Jacobian norm | `sensitivity.csv`, `conditioning.csv` |
| `exp4_runtime` | 4.4 | Sequential, 1 thread. Sets (instances): test 150 (25 per size×level cell), test_n200 40, test_n300 40, ood_* 50 each, real_test 100. CPLEX at 0.01/1/5%, heuristics, NN decoders, hybrids, cascade 5%; models gnn, gnn-relax, mlp (synthetic) or gnn (real), gnn, gnn-relax (real) | `runtime.csv` |
| `exp5_backtest` | 4.5 / RQ6 | Weekly (`--every 1w`) from after 2025-06-30, 25 names, `factor` and `full` set-ups, 5 bps cost (`--cost-bps`). Methods: CPLEX, GNN+trust region, GNN(real)+QP, GNN(syn)+QP, GNN+projection, top-K. A failed method keeps its previous book; full-level turnover is against the method's own previous book | `backtest_{dates,holdings,summary,returns}.csv` |
| `exp6_pipeline` | follow-up | Same instances as exp4 (`pick()`). Default pass: CPLEX 0.01/1%, GNN+QP, fix 50/70%, cascade 5% trust-region, `cascade_fix` at (1,2,5% × 70%) and (5% × 50%). Passes: `--verified`, `--sampled` (16 samples), `--certified` (relax vs flipped at 1/2/5%), `--sweep` (thresholds 0.01–5%), `--relax-grid` (GNN-relax, thresholds {0.01,0.1,0.5,1}% × coverages {30,50,70,80,90}%, CPLEX timed in the same run), `--relax-pipeline` (GNN-relax 1%/70%), `--relax-certified` (GNN-relax unverified + both certificates) | `pipeline_<ds>.csv`, `pipeline_{verified,sampled,certified,sweep,relaxgrid,relaxpipe,relaxcert}_<ds>.csv` |
| `exp7_bounds` | follow-up | Lower bounds per instance: relax, CPLEX root with cuts (node limit 0), B&C bound at 0.1 s / 0.3 s, flipped-region `fixcert`; `--replay` re-runs the verified decision with each bound using recorded times | `bounds_<ds>.csv`, `bounds_replay.csv` |
| `check_timing` | | Re-times 24 instances per set (CPLEX, GNN+QP, fix 70%) to validate recorded times | `timing_check.csv` |
| `compare_solvers` | follow-up | The GNN-relax pipeline (16 samples, 1% cascade, fix-70% repair) four ways (CPLEX, CPLEX + Clarabel relaxation, SCIP, SCIP + Clarabel relaxation), plus both solvers at a 0.01% gap, on `pick()` instances (first `--limit`, default 40; `--only`, default `test,real_test`). Names its solver explicitly per call; prints a summary with per-instance median speed-ups | `solver_comparison_<ds>.csv` (new files, nothing the paper uses) |
| `run_all` | | Everything in order, then `stats.report`. `--skip-data`, `--skip-train`, `--only <tags>`, `--solver`, `--relax-solver`. Any choice other than CPLEX alone writes to `results/raw<suffix>` and its report to `results/report<suffix>` | all |

Each script supports smaller runs: `--limit` (exp1), `--per-set` (exp2), `--per-cell` (exp0, exp3), `--scale`/`--only`
(exp4), `--only` (exp6, exp7).

---

## 11. Evaluation and reporting (`stats/`)

### `stats/metrics.py`

- `Outcome(w, z=None, runtime, status, nodes, info)`: the return type of every hybrid.
- `evaluate(inst, label, w, z=None, tol=1e-5)` returns:
  - `found`, `objective_ref`, `te_ref`
  - `E_w = ‖w−w*‖/‖w*‖`, `decision_acc`, `support_precision`, `support_recall`, `support_f1`, `jaccard`, `wrong_names`
  - `objective`, `gap = (f−f*)/f*`, `te`
  - every `check()` field (`feasible`, `max_violation`, …)
- `conditioning(inst, w)`: `cond_B`, `cond_Sigma_f`, `cond_Sigma`, and with w also `cond_Sigma_SS`, `cond_KKT`,
  `n_active`, `jac_targets` (spectral norm of ∂w_S/∂(active band limits), the OptNet Jacobian).
- `primal_integral(trajectory, best, horizon)` (Paulus & Krause).

### `stats/report.py`

`python -m stats.report [step …]` runs these steps: `datasets, training, mip_baseline, accuracy, hybrid, sensitivity,
runtime, backtest, pipeline, pipeline_paths, pipeline_figure, sweep, relax_grid, relax_pipeline, bounds, certificate`.

- Missing inputs are skipped with a message.
- Output goes to `papers/paper/tables/*.tex` (+ `.csv`) via `style.latex_table` (booktabs), and to
  `papers/paper/figures/*.pdf` (+ `.png`).
- `numbers.json` is **merged** with the existing file, not replaced.
- `REPORT_RAW` / `REPORT_OUT` environment variables redirect input and output (`run_all --solver scip` sets them to
  `results/raw_scip`, `results/report_scip`).

| Table | Source |
|---|---|
| `datasets` | `datasets.json` |
| `mip_formulations`, `mip_perspective`, `mip_reliability` | exp0 |
| `accuracy_n100`, `accuracy_all`, `feasibility` | exp1 |
| `hybrid_synthetic`, `hybrid_real`, `search_grid`, `flip` | exp2 |
| `sensitivity`, `conditioning` | exp3 |
| `runtime_test`, `runtime_scaling`, `generalization`, `runtime_real` | exp4 |
| `backtest` | exp5 |
| `pipeline`, `pipeline_paths`, `sweep`, `relax_grid`, `relax_pipeline`, `certificate` | exp6 |
| `bounds` | exp7 |

Figures: `mip_baseline`, `accuracy`, `hybrid`, `sensitivity`, `runtime`, `backtest`, `pipeline`, `relax_grid`.

### `stats/style.py`

Colour encodes method family, never rank. Line style and marker repeat it for greyscale print:

| Family | Colour | Line | Marker |
|---|---|---|---|
| `mip` | blue `#2a78d6` | solid | o |
| `nn` | orange `#eb6834` | dashed | s |
| `hybrid` | aqua `#1baf7a` | dash-dot | ^ |
| `heuristic` | grey `#6b6a66` | dotted | D |

Computer Modern fonts, `WIDTH = 6.5` in. Formatters: `pct`, `num`, `sci`, `secs` (ms below 0.1 s), `count`,
`tex_escape`.

---

## 12. Portfolio analytics (`portfolio/`)

Pre-existing, general-purpose (polars). It works on any panel like `panel.parquet`.

- `construction`: a holdings table is `(Date, Ticker, Weight)`. Weights chosen at the close of t earn from t+1.
  Helpers: `rebalance_dates(panel, every, when)`, `as_holdings`, `equal_weight`, `normalize`, `index_portfolio`
  (quarterly, renormalised to members with prices), `equal_weight_index`, and `top_n(panel, column, n, …)`, which
  refuses `fwd_*` columns unless `allow_lookahead`.
- `backtest(panel, holdings, start, end, drift=True, cost_bps=0)` returns `Backtest(name, returns[Date, Return,
  Gross_Return, Turnover, Cost, Wealth], weights, holdings)`. Weights drift between rebalances; missing returns count as
  0 with a warning; cash earns 0.
- `metrics`: total/annualised return, volatility, downside vol, Sharpe, Sortino, drawdowns, Calmar, VaR/CVaR, hit rate,
  turnover, correlation, beta, tracking error, active return, information ratio, `summary(...)`, rolling versions,
  `period_returns`.
- `characteristics`: exposures, `factor_exposures` (sum w·beta), liquidity (ADV, Amihud, spread, days to liquidate),
  sector weights, concentration, active weights.
- `objectives`: `asset_inputs(panel, date, mu, cov="shrunk"|"sample"|"factor")` returns `AssetInputs` plus ex-ante
  measures (expected return, vol, Sharpe, TE, correlation, beta, days to liquidate, turnover, effective N,
  `evaluate`). It refuses `mu="fwd_*"`.
- `plotting`: matplotlib charts, including `plot_tearsheet`.

---

## 13. The notebooks

### `run_new_dataset.ipynb`

It runs every method on a user dataset given as parquet tables, or on the project panel when `DATA_DIR = None`.

**Tables** (Date/Ticker keys):

- Required: `betas` (six `Beta_*`), `factors` (six daily returns), `weights` (`Weight`, optional `In_Index`),
  `idio_vol`.
- Optional: `alpha`, `sector`, `returns`.

**Loading**: column aliases are guessed. Wide tables (one column per ticker) are unpivoted. Duplicates are checked.

**Configuration**:

| Setting | Meaning |
|---|---|
| `FACTOR_UNITS`, `RETURN_UNITS`, `IDIO_UNITS` | unit conventions; checked by sanity warnings on vol and beta |
| `FACTOR_LAG_DAYS` | default 90 |
| `FEATURE_LAG_DAYS`, `COV_LOOKBACK` | extra lag on betas/idio vol; covariance lookback |
| `CARRY_FORWARD` | maximum age of a snapshot for tables updated less than daily |
| `MAX_NAMES` | keep only the largest N names (Community Edition limit) |
| `LEVEL` | constraint level |
| `DATE_RANGE`, `N_DATES` | defaults start 2025-07-01, after `gnn_real`'s training, with 12 dates |
| `TARGETS` | `"fixed"` (backtest_spec with `N_NAMES`) or `"random"` |
| `SOLVER` | `"cplex"` or `"scip"` |
| `NN_MODELS`, `HYBRID_MODEL`, `USE_RELAX_MODEL`, `ALL_HYBRIDS`, `ALWAYS_LABEL` | which models and methods run |
| `FINE_TUNE` | `gnn_real` recipe on the new data; saves `gnn_<DATASET_NAME>.pt` |
| `RUN_BACKTEST` | optional backtest |

**Sections**:

1. config
2. load and validate
3. instances (`NewMarket` subclasses `RealMarket` with the notebook's lag, lookback and `MAX_NAMES`; every instance
   gets a unique name)
4. optional fine-tune
5. run methods. `FreshPredictor` clears the cache per instance. Methods include `"<HYBRID_MODEL>: certified pipeline
   1%"` and `"gnn_relax: certified pipeline 1%"` (both verified + flipped)
6. results
7. one-date portfolio
8. backtest

Output goes to `results/custom/<DATASET_NAME>[_scip]/` (`methods.csv`, `summary.csv`, `instances.csv`,
`portfolios.csv`, `methods.png`, `backtest_*.csv`, `backtest.png`). It imports `stats.style`.

Current `results/custom/nasdaq100_panel/summary.csv` (12 dates, factor level, 25 names):

| Method | Mean gap | Median time |
|---|---|---|
| CPLEX | about 0% | 0.72 s |
| `gnn_relax` certified pipeline | 0.007% (worst 0.08%) | 0.096 s |
| `gnn_real` fix 70% | 0.05% | 0.25 s |
| GNN + QP layer, 16 samples | about 2.4% | 7 ms |
| GNN + QP layer | about 7.3% | 3 ms |
| relaxation rounding | 0.52% | 13 ms |
| top-K | 70% | 1 ms |
| projection | | feasible on only 8–17% of dates |

### `data/exploration.ipynb`

Scratch work: yfinance calls, a small DataLoader run, panel plots, `feature_columns`/`target_columns`/`returns_matrix`.
It hard-codes an absolute path to `panel.parquet`.

---

## 14. Papers and LaTeX (`papers/`)

- `papers/paper/` is the full report ("Neural-Network Optimizer Alternatives to Mixed Integer Programming for
  Portfolio Optimization", dated November 16, 2026).
  - `main.tex` inputs `sections/{abstract,front,results,closing}.tex` and uses `\gentable{name}` (adjustbox +
    `\input{tables/name}`).
  - Twelve bibitems: nair, han, paulus, ranabhat, optnet, sambharya, frangioni, gunluk, osqp, fioretto, gasse,
    bertsimas.
  - Structure: introduction, RQs, problem, methodology (baseline, NN, hybrids, data, evaluation, timing, software
    limits), results (§ mip, accuracy, feasibility, hybrid, pipeline, certificate, sensitivity, runtime, backtest),
    answers to RQs, conclusions by universe size, limitations, contributions.
- `papers/paper_concise/` is a shorter report organised around "why each component was chosen" and "the final model",
  with TikZ pipeline/GNN diagrams. It **reuses `paper/tables` and `paper/figures`**.
- `papers/model_doc/main.tex` is a standalone summary, "A Graph Neural Network + CPLEX Hybrid Model to Replace CPLEX in
  Portfolio Optimization": the pipeline at a glance, the stage contributions, the GNN, results, verification, and when
  to use it.
- `python papers/check_latex.py` runs structural checks without TeX: braces, environments, `$`, refs/labels, cites,
  missing inputs/figures, tabular column counts, placeholders and non-ASCII. It checks `paper/` only.
- `python papers/make_overleaf_zip.py` writes `NNvsMIP_Project_Report_overleaf.zip` and
  `..._Concise_overleaf.zip`. There is also a `GNN_Relax_Model_Overview_overleaf.zip`.
- To compile, run `pdflatex main.tex` twice, or use Overleaf. Only standard packages are used.
- Reference PDFs: Nair et al. (neural diving), Han et al. (predict-and-search), Paulus & Krause (learned dive),
  Ranabhat et al. (variational neural annealing for portfolios), OptNet, Sambharya et al. (learned warm starts), plus
  reading notes, the GNN model doc and NEW/SHORT report builds.

---

## 15. Tests (`tests/test_core.py`)

`python -m tests.test_core [cplex,scip]` takes about a minute for CPLEX and about 4 minutes with both solvers. All 9
tests pass for both. It is a plain-function runner (prints
`ok  <name>`) and also works under pytest. `$TEST_SOLVERS` restricts the solvers; uninstalled solvers are skipped.

| Test | Checks |
|---|---|
| `test_objective_matches_dense_covariance` | factor-structure objective = dense `xᵀΣx`; `Sigma` = `BΣ_fBᵀ+diag(d)` |
| `test_formulations_and_algorithms_agree` | bigm/split/perspective × bb/bc at a requested 1e-6 gap (1e-5 for SCIP): same optimum (1e-5), all proven optimal and feasible, per solver |
| `test_relaxations_are_lower_bounds_and_ordered` | bigm ≤ split ≤ perspective ≤ optimum |
| `test_qp_layer_matches_solver_qp` | ADMM layer = solver QP on the optimal support (1e-5) |
| `test_solvers_agree` | CPLEX and SCIP: same optimum (2e-5), MIP bounds below it, same support QP (1e-6), SCIP relaxation bound below CPLEX's and within 0.5%; fix/trust-region/start/flip-row hooks work in both |
| `test_clarabel_relaxation_matches_cplex` | Clarabel relaxations = CPLEX barrier: bounds to 1e-6 of the optimum, z to 1e-4 (split, perspective), with fixings; infeasibility detected alike (skipped without clarabel) |
| `test_solver_choice` | precedence argument > config > env > cplex, for the MIP and the relaxation solver; unknown solver rejected |
| `test_projection_is_feasible_and_idempotent` | `project_box_simplex` |
| `test_predictor_never_reuses_a_prediction_for_another_instance` | the cache fix (needs `results/models/gnn.pt`) |

On macOS, numpy 2.0 with Accelerate prints spurious `divide by zero encountered in matmul` warnings; they are
harmless and suppressed with `np.errstate` in the hot paths.

---

## 16. Results: the numbers that matter

All times are single-threaded on an Apple M4. "Optimal" means a gap of at most 0.01% to the reference (1e-6 B&C +
support QP). Speed-up is the median per-instance ratio to CPLEX at a 0.01% gap timed in the same run.

**Headline (Table A1 of the guides; `tables/relax_pipeline.tex`).** GNN-relax, 16 samples, 1% cascade, fix-70%,
unverified:

| Set | Accepted | Optimal | ≤1% | Worst gap | Median time | Speed-up (median/mean) |
|---|---|---|---|---|---|---|
| 50–100 assets (150) | 31% | 96.0% | 98% | 76.3% (one instance) | 0.10 s | 4.1× / 5.7× |
| Nasdaq-100 (100 dates) | 30% | 92.0% | 99% | 1.48% | 0.20 s | 4.0× / 7.9× |
| 200 assets (40) | 85% | 62.5% | 100% | 0.42% | 36 ms | 30.6× / 14.9× |
| 300 assets (40) | 100% | 72.5% | 100% | 0.26% | 54 ms | 50.3× / 55.7× |

Verified with the flipped-region certificate: 98.7% / 95% optimal, worst 0.42% / 0.11%, full solves 35% / 24%, median
2.9× / 3.4×, mean 1.4× / 1.5×. The relaxation-bound verification gives the same quality at 1.0× median (67% full
solves).

**The pipeline vs CPLEX vs SCIP** (`compare_solvers`, 2026-12-15, 40 instances per set, sequential, single thread,
idle machine; `test` = 21 at N=100 and 19 at N=50, `real_test` N=94). Baselines stop at 0.01%; speed-ups are medians
of per-instance ratios. "+clarabel" = the relaxation (network input and cascade bound) solved by Clarabel.

| Set | Method | Optimal | ≤1% | Worst gap | Median time | Relaxation | vs CPLEX | vs SCIP | Accepted |
|---|---|---|---|---|---|---|---|---|---|
| test | CPLEX | 100% | 100% | 0% | 0.34 s | | | 1.7× | |
| test | SCIP | 100% | 100% | 0.005% | 0.62 s | | 0.58× | | |
| test | pipeline [cplex] | 100% | 100% | 0% | 0.082 s | 9 ms | 4.3× | 9.4× | 35% |
| test | pipeline [cplex+clarabel] | 100% | 100% | 0% | 0.071 s | 5 ms | 4.6× | 8.7× | 35% |
| test | pipeline [scip] | 100% | 100% | 0.009% | 0.55 s | 454 ms | 0.64× | 1.2× | 35% |
| test | pipeline [scip+clarabel] | 100% | 100% | 0.009% | 0.13 s | 6 ms | 3.0× | 5.0× | 35% |
| real_test | CPLEX | 100% | 100% | 0% | 0.65 s | | | 1.3× | |
| real_test | SCIP | 100% | 100% | 0.003% | 1.03 s | | 0.75× | | |
| real_test | pipeline [cplex] | 90% | 100% | 0.11% | 0.12 s | 12 ms | 5.9× | 9.6× | 45% |
| real_test | pipeline [cplex+clarabel] | 90% | 100% | 0.11% | 0.12 s | 8 ms | 6.0× | 9.7× | 45% |
| real_test | pipeline [scip] | 90% | 100% | 0.11% | 1.05 s | 644 ms | 0.64× | 0.98× | 35% |
| real_test | pipeline [scip+clarabel] | 90% | 100% | 0.11% | 0.35 s | 8 ms | 2.8× | 3.5× | 45% |

- All portfolios feasible; the quality columns are identical across the four pipelines (the four `real_test`
  instances that miss 0.01% do so in every version: the gaps come from the network). With a CPLEX repair, Clarabel
  and CPLEX relaxations give the same portfolios on every instance; SCIP repairs differ from CPLEX's only within the
  0.01% stopping gap.
- **Relaxation.** Clarabel's bound equals CPLEX's to 2e-9 (median; worst 5e-8) in 5–8 ms, slightly faster than
  CPLEX's barrier (9–12 ms). SCIP's own is 0.05–0.12% weaker and takes 0.45–0.64 s. With Clarabel the SCIP pipeline
  accepts as many network portfolios as the CPLEX one (45% on `real_test`, against 35% with SCIP's bound).
- **Repair.** What remains between `scip+clarabel` and `cplex` is the MIP repair: median 0.11 / 0.32 s with SCIP
  against 0.07 / 0.11 s with CPLEX (`test` / `real_test`).
- Conclusions: (1) the pipeline's speed-up needs a fast convex solver for the relaxation; (2) with one, a fully free
  setup (SCIP + Clarabel) gives 3.5–5× over SCIP alone at the same accuracy; (3) Clarabel can replace CPLEX's barrier
  in the CPLEX pipeline with no loss.

**Baseline.**

- Perspective B&C median 0.38 s at N=50 and 3.3 s at N=300. Plain B&B is 25–60% faster on the perspective model.
- CPLEX defaults: 11/60 false-optimal runs (18%).
- Stopping at a 1% gap: 0.34 s, mean true gap 0.05%. Stopping at 5%: 0.16 s, mean gap 0.81%.

**NN only** (exp4, in-distribution):

- GNN+QP: 4 ms, 87% feasible, mean gap 7.3%, 27% within 1%.
- 16 samples: 9 ms, 92%, 2.2%, 66%.
- GNN-relax with 16 samples: 20 ms, mean 1.4%, 75% within 1%.
- MLP: about 32% mean gap, no better than top-K benchmark.
- Raw outputs: 0% feasible at 1e-5, even with penalty or Lagrangian training.
- Projection: 30% feasible.
- QP-layer failures (no feasible portfolio on the chosen support): 12.8% → 5.4% with 16 samples, concentrated at the
  full level (sector bands, turnover).

**Hybrids** (exp2, N=100):

- Fix 30/50/70%: always optimal, 1.6/2.1/3.1× faster.
- Fix 90%: 70% optimal, worst gap 15%.
- Fix all: 17% optimal, about 200× faster.
- Trust region and MIP start: optimal but about 1.0× (no speed-up).
- Learned dive: same quality as fix-all at 10× the cost.

**Sensitivity**: a 5% target shift moves the optimum by 22%. The GNN adds little sensitivity of its own (median ratio
1.00). Condition numbers do not predict sensitivity; the OptNet Jacobian norm does (rank correlation of about 0.4).

**Generalization**: the GNN keeps its accuracy at N=200 and 300 and on the OOD sets. Synthetic-to-real costs the most
(5% gap with 16 samples), and fine-tuning (`gnn_real`) recovers part of it. Relaxation features help more than
fine-tuning.

**Backtest** (51 weekly dates, Jul 2025–Jun 2026):

- Ex-ante TE: CPLEX 1.76%, GNN+QP 1.81%. The hybrid equals CPLEX.
- Realized TE is 4.1–4.5% for all methods (risk-model error dominates); no significant ordering.
- Top-K lags the index by 3%/yr.
- At the full level the networks turn over more (5.4–6.5× vs 4.4× per year).

---

## 17. Conventions and invariants

1. **Score with `mip.formulation.objective` / `check`**, never a solver's number. `FEAS_TOL = 1e-5`.
2. **Single thread everywhere** for timing: CPLEX `threads=1`, `torch.set_num_threads(1)` (done in `Predictor` and
   every timed script). Labelling is parallel but not timed. exp0's weak-model runs and exp3 run in parallel; the timed
   experiments (0-strong, 2, 4, 5, 6, 7) must have the machine to themselves (`caffeinate -i` on macOS).
3. **Runtime includes model construction** (`build_time`) and network encoding plus the forward pass. For
   relaxation-reading networks the relaxation solve is counted once, inside the network time.
4. **Do not change the CPLEX correctness settings**: `miqcpstrat=1`, `qcpconvergetol=1e-9`, `absmipgap=1e-9`, the 3019
   retry ladder.
5. **Do not change the frozen architecture** (`hidden=64`, `rounds=3`, `N_ASSET=18`, `N_ROW=13`) if the shipped
   checkpoints must keep working.
6. **Chronological splits**: `TRAIN_END = 2025-06-30`. `gnn_real` must not be scored on earlier dates.
7. **Method names in CSVs are stable keys** used by `stats/report.py` (e.g. `"cplex (0.01% gap)"`,
   `"16 samples, cascade 1%, fix 70% repair"`, `"relax grid: …"`, `"relax cert: …"`). In a SCIP run, "cplex" in method
   and column names (`gap_cplex`) still means "the MIP solver", so the report code works unchanged.
8. Every result row has a `solver` column. Outputs of non-CPLEX solvers go to `*_scip` folders. Do not mix SCIP and
   CPLEX run times; `compare_solvers` times both in one run.
9. Instance names must be unique per problem object for prediction caching. Real instance names follow
   `ndx-<date>-<level>-<seed>` or `<dataset>-<date>-<r>`; synthetic ones `<prefix>-<i:05d>`.
10. Point-in-time: betas and idio vol are lagged 90 days; the factor covariance uses only factor returns published by
    `date − 90d`; benchmark weights are quarterly snapshots applied to the following quarter.

---

## 18. Known issues, inconsistencies and gotchas

**Bugs or latent bugs found while reading:**

1. **`stats/report.py::pipeline()` double-counts CPLEX.** It concatenates `RAW.glob("pipeline_*.csv")`, which matches
   all 28 pipeline files, including `relaxgrid`, `relaxpipe` and `relaxcert`. Those carry their own
   `"cplex (0.01% gap)"` rows. Each instance's CPLEX time therefore appears 3× (separate timing runs), and the
   speed-up `(c / x.set_index("instance")["seconds"])` is computed over a many-to-many index join.
   - The committed `tables/pipeline.tex` (Nov 18 16:53) was built after `relaxpipe`/`relaxgrid` but before
     `relaxcert`, so it already mixes two runs.
   - Re-running the report now would mix three.
   - Fix: restrict the glob to `pipeline_{test,test_n200,test_n300,real_test}.csv` plus
     `pipeline_{verified,sampled}_*.csv`, or drop duplicate CPLEX rows.
   - `certificate()`, `sweep()` and `_sampled_with_cplex()` read `pipeline_<ds>.csv` explicitly and are fine.
2. **Paper text vs. regenerated table (exp0 reliability).** `results.tex` says the largest false-optimal error under
   CPLEX defaults was 5.1% and that OA at 1e-9 gave "7% false optimal, with one error of 27%". The current
   `mip_baseline_strong.csv` gives:
   - defaults: 11 false-optimal runs, max 4.6% (7.8% over all runs)
   - OA: 4 false-optimal runs (7%), max 2.1% (3.5% over all runs)

   `tables/mip_reliability.tex` matches the CSV. The prose numbers look stale.
3. **`experiments/run_all.py` does not run every pass the paper uses.** It omits `exp6 --relax-grid`,
   `--relax-pipeline` and `--relax-certified` (which produce the headline GNN-relax results), `check_timing` and
   `tune_mlp`. Run these by hand.
4. **Guides are partly stale for this repo state.** Both integration guides say `stats/style.py`, `stats/report.py`
   and `papers/paper/` are not published, and that `run_new_dataset.ipynb` and `run_all`'s report step therefore fail.
   - Commit `c3107c9` added the stats files to every branch, so the stats part no longer holds.
   - `papers/paper/` is still untracked, so that part holds for a fresh clone.
   - `AGENT_INTEGRATION_GUIDE.md` §0 also has a stray list item "8." inside the "What the clone contains" bullets.
5. **The SCIP and Clarabel work covers only the solver comparison so far.** It is committed (`6873c38` on
   `scip_solver`, not merged into `main`). Verified: CPLEX output is bit-identical to the original code,
   `tests/test_core.py` passes on both solvers (including the Clarabel test), every script parses `--solver` and
   `--relax-solver`, and `compare_solvers` runs end to end. **Not yet run with SCIP or Clarabel end to end**:
   `exp0`–`exp7`, `make_datasets`, `train_models`, `run_all` and the notebook (its `SOLVER` edits were never
   executed). The comparison's result CSVs are untracked, so a fresh clone does not have them.

**Gotchas:**

- **CPLEX Community Edition** (`pip install cplex`) rejects models with more than 1000 variables or rows, so N ≤ 300
  (factor) or about 190 (full). A full license only requires changing the dataset sizes in `experiments/common.py`.
- **Experiment scripts overwrite tracked CSVs** in `results/raw/`. Back it up before re-running anything.
- **`MIP_SOLVER` and `RELAX_SOLVER` are inherited** by worker processes and subprocesses. A stray `MIP_SOLVER=scip` in the shell silently
  switches every solve (labelling, pipeline, baselines) to SCIP; `mip.solver.get_solver()` tells which is active.
- **SCIP limits** (§5.7): MIP gaps of 1e-5 at best (so SCIP labels are proven to 1e-5, not 1e-6); continuous solves
  stop at 1e-4 with a slightly weaker but valid bound; slow relaxations and support QPs (0.05–4 s). SCIP results and
  timings are therefore not comparable with the paper's CPLEX numbers.
- `stats/report.py` without `REPORT_OUT` writes into `papers/paper/`; building a SCIP report needs
  `REPORT_RAW=results/raw_scip REPORT_OUT=results/report_scip` (set by `run_all --solver scip`).
- Defaults differ from the paper configuration: `cascade_fix(threshold=0.02, certificate="relax")` and
  `cascade(threshold=0.02, delta=3)`. The headline pipeline passes `threshold=0.01, certificate="flipped"`.
- `Instance.R` silently clips negative eigenvalues of `Sigma_f`.
- The encoder supports only k = 6, at most 6 factor rows, 1 alpha row and 12 sectors. Sector rows need finite limits,
  and `upper = 0` divides by zero in `bench_over_upper`.
- QP-layer candidates hold **exactly K** names; optima with fewer names are only reachable through the repair.
- The QP layer and the GNN see only `Instance` constraints.
- Fix-and-solve is safe only because the network's confident predictions are rarely wrong. The flip test shows one
  corrupted inclusion raises the mean gap to 24% with full fixing. Trust regions are robust but slow.
- The unverified pipeline's tail comes from the **repair's fixings**, not from acceptance: one 50-asset full-level
  instance has a 24% gap (GNN) or 76% gap (GNN-relax). Only verification removes it.
- `results/raw/unattended_run/` holds the first timed run, which was 25–80% slow because the laptop entered low-power
  states. The report uses the re-run, validated to within 4% by `check_timing`. `results/raw/before_cache_fix/` holds
  backtest outputs from before the `Predictor` cache fix.
- The pipeline settings (70% coverage, thresholds, 16 samples) were chosen on the same test instances they are reported
  on (acknowledged in the paper's limitations).
- Run-to-run timing variation is up to 15% in median speed-ups.
- `data/nasdaq.py` needs `SEC_USER_AGENT` (in `.env`, which must never be committed). `.env` is git-ignored.
- `data/exploration.ipynb` contains an absolute local path.
- `portfolio/objectives.py` and `data/*` rely on `sys.path` manipulation; run things from the repo root.

---

## 19. Recipes

```bash
source .venv/bin/activate
python -m tests.test_core                    # both solvers if installed; `python -m tests.test_core cplex` for one
python -m experiments.make_datasets --only test,test_n200,test_n300    # needs only the solver; real_* need the panel
python -m experiments.train_models --only gnn_relax --force
python -m experiments.exp6_pipeline --relax-certified --only test,real_test,test_n200,test_n300
python -m experiments.exp6_pipeline --relax-grid --only test_n200,test_n300
python -m experiments.run_all --skip-data --skip-train                 # about 3 h on an M4; overwrites results/raw
python -m stats.report [pipeline certificate ...]                      # tables/figures/numbers.json
python papers/check_latex.py && python papers/make_overleaf_zip.py
python data/build_dataset.py --start 2024-01-01 --end 2026-06-30       # rebuild the panel (network + SEC_USER_AGENT)
python data/update_features_guide.py                                   # features.md in sync with DataLoader

# SCIP
python -m experiments.exp2_hybrid --solver scip                        # → results/raw_scip
MIP_SOLVER=scip python -m experiments.exp4_runtime
python -m experiments.run_all --skip-data --skip-train --solver scip   # report → results/report_scip
REPORT_RAW=results/raw_scip REPORT_OUT=results/report_scip python -m stats.report
python -m experiments.exp6_pipeline --relax-pipeline --solver scip --relax-solver clarabel   # free setup → results/raw_scip_clarabel
caffeinate -i python -m experiments.compare_solvers --only test,real_test --limit 40   # pipeline vs CPLEX vs SCIP, about 6 min
```

```python
from data.synthetic import SynthSpec, generate
from mip.solver import MIPConfig, solve_mip, solve_relaxation, model_size
inst = generate(SynthSpec(n_assets=100, level="full"), seed=0)
res = solve_mip(inst, MIPConfig(mip_gap=1e-6))            # or solver="scip"
print(res.status, res.objective, res.bound, inst.tracking_error(res.w), model_size(inst))

from experiments.common import load, Predictor            # labelled data + timed predictions
instances, labels = load("test")
p, w_raw, seconds = Predictor("gnn")(instances[0])
```

---

## 20. Environment

- `.venv` (Python **3.9.6**): cplex **22.1.2** (Community Edition), pyscipopt **6.3.0**, clarabel **0.11.1**, numpy **2.0.2**, torch
  **2.8.0**, polars 1.36.1, pandas 2.3.3, plus statsmodels, yfinance, pandas-datareader, matplotlib.
- `requirements.txt`: yfinance, pandas-datareader, statsmodels, pandas, numpy, torch, matplotlib, polars, itables,
  cplex, pyscipopt (optional), clarabel (optional).
- Hardware for all reported timings: Apple M4 laptop (4 performance cores), single-threaded runs.
- `results/models/*.pt` are about 0.9 MB each (GNNs); `mlp.pt` is 12.7 MB.
- `data/cache/` is about 132 MB: the panel plus pickled labelled datasets (`train.pkl` is the largest).
