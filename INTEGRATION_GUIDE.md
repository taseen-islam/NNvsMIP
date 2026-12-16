# Integration Guide: the GNN-relax pipeline with your own data and your own CPLEX

This guide is for quantitative researchers and engineers who want to run the GNN-relax pipeline
from this repository on their own portfolio problems. It assumes:

- you have **your own data**, with columns and conventions that do not match this repository's
  Nasdaq-100 panel;
- you have **your own CPLEX license** (a full commercial or academic edition, not the
  1000-variable Community Edition this research was limited to);
- you may already have **your own CPLEX models, problems and solved portfolios**, and want to
  plug them in rather than replace them.

The **method stays fixed**: the seven-stage pipeline, the bipartite GNN (18 asset features,
13 row features, hidden size 64, 3 message-passing rounds, 218,050 parameters), the
16-sample QP layer, the 1% cascade and the fix-70% repair. **What you supply** is the data,
the CPLEX installation, the training labels and, if you want, the CPLEX model itself.

**CPLEX or SCIP.** The repository runs CPLEX by default and can also run the free SCIP solver
(`--solver scip`, `MIP_SOLVER=scip` or `MIPConfig(solver="scip")`; see the README). This guide
is about connecting *your* CPLEX, so keep the default. Solver functions are imported from
`mip.solver`, which picks the backend; `mip.cplex_solver` still offers the same names.

If you work with a coding agent (for example Claude Code), give it
[`AGENT_INTEGRATION_GUIDE.md`](AGENT_INTEGRATION_GUIDE.md) as well. It covers the same work as
step-by-step engineering instructions with acceptance tests. Read this guide first so you can
answer the questions the agent will ask you.

---

## Contents

1. [The method in one page](#1-the-method-in-one-page)
2. [What is in the repository and what you need](#2-what-is-in-the-repository-and-what-you-need)
3. [Setting up Python and your licensed CPLEX](#3-setting-up-python-and-your-licensed-cplex)
4. [Describing your problem: the `Instance`](#4-describing-your-problem-the-instance)
5. [Connecting your CPLEX](#5-connecting-your-cplex)
6. [What data goes into each stage](#6-what-data-goes-into-each-stage)
7. [Building a training set with your CPLEX](#7-building-a-training-set-with-your-cplex)
8. [Training the GNN](#8-training-the-gnn)
9. [Running the pipeline](#9-running-the-pipeline)
10. [Checking that it works on your problems](#10-checking-that-it-works-on-your-problems)
11. [Troubleshooting](#11-troubleshooting)
12. [Scope and limitations](#12-scope-and-limitations)

---

## 1. The method in one page

The problem is cardinality-constrained index tracking. Choose weights `w` for at most `K` of
`N` names to minimise ex-ante tracking variance against a benchmark `b`, under a factor risk
model `Σ = B Σ_f Bᵀ + diag(d)`:

```
minimise    1e4 · (w − b)ᵀ Σ (w − b)                       tracking variance, in %²
subject to  Σᵢ wᵢ = 1                                      fully invested
            Σᵢ zᵢ ≤ K                                      at most K names
            ℓᵢ zᵢ ≤ wᵢ ≤ uᵢ zᵢ                              min buy-in / max position; wᵢ = 0 if not held
            lo ≤ A w ≤ hi                                  factor bands, alpha floor, sector bands
            ½ Σᵢ |wᵢ − wᵢ^prev| ≤ T                         turnover (optional)
            zᵢ ∈ {0, 1}
```

The hard part is choosing which names to hold (`z`). Once `z` is fixed, the weights are a small
convex QP. The pipeline uses a network to choose the names and a convex solve to set the
weights. It calls CPLEX only when it cannot prove the answer is good:

```mermaid
flowchart LR
    IN["Inputs<br/>b, B, Σ_f, d,<br/>limits, K"] --> R["1. Relaxation<br/>(CPLEX, convex)<br/>z̄, w̄ and bound L"]
    R --> G["2. GNN<br/>pᵢ = P(hold i)"]
    G --> S["3. 16 samples<br/>16 distinct K-name sets"]
    S --> Q["4. QP layer<br/>(PyTorch ADMM, no CPLEX)<br/>best feasible weights"]
    Q --> C{"5. Cascade<br/>(f − L)/f ≤ 1%?"}
    R -. "bound L" .-> C
    C -- yes --> A["Return candidate<br/>(certified within 1%)"]
    C -- no --> F["6. Fix-70% repair<br/>(CPLEX MIP, 30% of z free,<br/>warm-started)"]
    F --> X{"repair<br/>feasible?"}
    X -- yes --> RR["Return repair"]
    X -- no --> FB["7. Full CPLEX solve<br/>(warm-started)"]
```

Results from the research. The write-up of these results is not part of the repository, so the
numbers are given here in full. The pipeline is 16 samples, 1% cascade, fix-70% repair,
unverified. All times are single-threaded. "Accepted" is the share of instances returned
without a CPLEX MIP solve.

| Test set | Method | Accepted | Optimal (gap ≤ 0.01%) | Within 1% | Worst gap | Median time | Speed-up |
|---|---|---|---|---|---|---|---|
| 50–100 assets, synthetic (150) | GNN-relax pipeline | 31% | 96.0% | 98.0% | 76.3% (one outlier; Section 9.2) | 0.10 s | 4.1× |
| | CPLEX, 0.01% gap | – | 100% | 100% | 0.00% | 0.43 s | 1.0× |
| | CPLEX, 1% gap | – | 88.7% | 100% | 0.99% | 0.34 s | 1.2× |
| Nasdaq-100 (100 dates) | GNN-relax pipeline | 30% | 92.0% | 99.0% | 1.48% | 0.20 s | 4.0× |
| | CPLEX, 0.01% gap | – | 100% | 100% | 0.00% | 0.73 s | 1.0× |
| | CPLEX, 1% gap | – | 76.0% | 100% | 0.55% | 0.55 s | 1.5× |
| 200 assets (40) | GNN-relax pipeline | 85% | 62.5% | 100% | 0.42% | 36 ms | 30.6× |
| | CPLEX, 0.01% gap | – | 100% | 100% | 0.00% | 1.47 s | 1.0× |
| | CPLEX, 1% gap | – | 37.5% | 100% | 0.60% | 0.15 s | 8.7× |
| 300 assets (40) | GNN-relax pipeline | 100% | 72.5% | 100% | 0.26% | 54 ms | 50.3× |
| | CPLEX, 0.01% gap | – | 100% | 100% | 0.00% | 2.55 s | 1.0× |
| | CPLEX, 1% gap | – | 37.5% | 100% | 0.60% | 0.26 s | 11.2× |

Every portfolio was feasible. The 50–100-asset and Nasdaq-100 sets mix three constraint levels
(basic; + factor bands and alpha floor; + sector bands and turnover). The 200- and 300-asset
sets use the factor level only. The speed-up grows with universe size. The free CPLEX edition
stopped the research at 300 assets, which is where a full license becomes useful.

---

## 2. What is in the repository and what you need

| Path | What it is | Do you need it? |
|---|---|---|
| `mip/formulation.py` | `Instance` (the problem data), `objective()`, `check()` (constraint checker), `Label` (a reference solution), `pool_marginals()`, `save_dataset()` / `load_dataset()` | **Yes.** Every part of the pipeline reads an `Instance`. |
| `mip/solver.py`, `mip/base.py`, `mip/cplex_solver.py` | The solver interface (`solver.py`: `solve_mip`, `solve_relaxation`, `solve_support_qp`, `PortfolioModel`, `MIPConfig`, `REFERENCE`), the models as solver-neutral data (`base.py`: big-M / split / **perspective**) and the CPLEX backend (`cplex_solver.py`; `scip_solver.py` is the optional SCIP backend) | **Yes**, either used directly on your license (Mode A) or as the reference your own model is checked against (Mode B). |
| `neural_network/features.py` | `encode()`: turns an `Instance` and its relaxation into the bipartite graph | **Yes** |
| `neural_network/models.py` | `BipartiteGNN` (the architecture) | **Yes** (do not change it) |
| `neural_network/train.py` | `TrainConfig`, `train()`, `save_model()`, `load_model()`, `predict()` | **Yes** |
| `neural_network/qp_layer.py` | Batched ADMM QP solver in PyTorch plus exact polish (stage 4) | **Yes** |
| `neural_network/decode.py` | `sample_supports()`, `decode_sample()` (stages 3–4) | **Yes** |
| `hybrid/methods.py` | `cascade_fix()` (stages 5–7, plus the optional verification), `confident_fixings()`, `flipped_region_bound()` | **Yes** |
| `stats/metrics.py` | `evaluate()`: gap, feasibility and support metrics against a reference | **Yes**, for evaluation |
| `experiments/common.py` | `label_instance()` / `label_many()` (CPLEX labelling), `Predictor` | Useful (labelling) |
| `experiments/make_datasets.py`, `experiments/train_models.py` | Synthetic dataset generation and the training recipes (`gnn_relax` is the model in the paper) | Useful (pre-training, reproduction) |
| `data/synthetic.py` | Synthetic instance generator, `portfolio_targets()` | Useful (pre-training) |
| `results/models/gnn_relax.pt` | **The trained GNN-relax model from the paper** (6-factor, synthetic 50/100-asset training) | Useful as a starting point |
| `run_new_dataset.ipynb` | Notebook that runs every method on a parquet dataset that has **exactly** six Fama-French-style factors | A worked example only; see the note below |
| `data/dataloader.py`, `data/nasdaq.py`, `data/build_dataset.py`, `data/real_instances.py`, `data/features.md` | The Yahoo/Fama-French/N-PORT Nasdaq-100 research dataset | **No.** The pipeline never reads these columns. It reads only an `Instance`. |
| `experiments/exp0`–`exp7`, `experiments/run_all.py`, `portfolio/` | Research experiments and backtests | No (reference only) |

**The pipeline never touches raw data columns.** Your data only has to produce one `Instance`
per optimisation problem (Section 4). Your column names, file formats and vendors do not matter
once that mapping exists.

**What a fresh clone does *not* contain:**

- **No datasets.** `data/cache/` is git-ignored, so the research's labelled instance files and
  the Nasdaq-100 panel are not in the repository. The synthetic sets can be regenerated with
  `python -m experiments.make_datasets --only train,val,test` (they need only CPLEX). The
  Nasdaq-100 sets (`real_train`, `real_test`) need the panel, which `data/build_dataset.py`
  downloads and builds from public sources. You don't need either for your own integration.
- **The trained models are included** in `results/models/`, among them `gnn_relax.pt`, the
  paper's model.
- **No plotting/report helpers.** `stats/style.py` and `stats/report.py` are not published.
  Two things depend on them: `run_new_dataset.ipynb` (it imports `stats.style` in Section 3,
  so the notebook stops there) and the final `report` step of `experiments/run_all.py`.
  Nothing in the pipeline, the training code or `stats/metrics.py` needs them.
- **No model document or report source.** The results and settings you need are written out
  in this guide.

---

## 3. Setting up Python and your licensed CPLEX

### 3.1 Python environment

The research ran on Python 3.9.6, `numpy` 2.0.2, `torch` 2.8.0 and CPLEX 22.1.2. Use a Python
version that **your** CPLEX release supports (IBM lists the supported versions for each release).

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas polars torch matplotlib     # what the pipeline itself needs
# pip install -r requirements.txt                   # only if you also want the research data tools
# pip install pyscipopt                             # optional: the free SCIP backend (Section 3.4)
```

### 3.2 Use your licensed CPLEX, not the Community Edition

`pip install cplex` (and `requirements.txt`) installs the **Community Edition**. It refuses
models with more than 1000 variables or 1000 constraints, which caps the perspective model at
about 300 assets. Replace it with the Python API from your licensed CPLEX Optimization Studio:

```bash
pip uninstall -y cplex docplex        # remove the Community Edition wheel
# then install the Python API that ships with your CPLEX Studio. Follow IBM's
# "Setting up the Python API" page for your version (a setup.py or pip install
# under <CPLEX_STUDIO_DIR>/cplex/python/), or put that directory on PYTHONPATH.
```

Check that Python loads the licensed library and that it accepts a model above the
Community Edition limit:

```python
import cplex, numpy as np
print(cplex.__file__)                      # must point into your CPLEX Studio install
print(cplex.Cplex().get_version())

from data.synthetic import SynthSpec, generate
from mip.solver import MIPConfig, get_solver, model_size, solve_mip
print(get_solver())                        # must print "cplex": MIP_SOLVER is unset or "cplex"
inst = generate(SynthSpec(n_assets=600, level="factor"), seed=0)
print(model_size(inst))                    # (1806, 1815): above the 1000 limit
res = solve_mip(inst, MIPConfig(time_limit=120))
print(res.status, res.objective)           # an optimal status, not CommunityEditionLimit
```

Then run the numerical self-checks. They compare the three formulations with each other,
the relaxation bounds with the optimum, and the PyTorch QP layer with the solver's QP:

```bash
python -m tests.test_core cplex  # CPLEX only, about a minute
python -m tests.test_core        # every installed solver; with pyscipopt also SCIP, and SCIP vs CPLEX
```

### 3.3 CPLEX settings that must stay as they are

`mip/cplex_solver.py` contains settings that are part of the method's correctness:

- **Perspective model: `miqcpstrat = 1` and `qcpconvergetol = 1e-9`.** With CPLEX's default
  (outer approximation, looser cone tolerance), CPLEX sometimes reported "integer optimal"
  for portfolios up to 1.5% worse than the true optimum on these problems.
- **The retry ladder for error 3019** ("failure to solve MIP subproblem"). The solve is retried
  with looser cone tolerances instead of failing.
- **Scoring.** Every portfolio is scored with the project's own `objective()` and `check()`,
  never with the number CPLEX reports.
- **Threads.** The research used `threads=1` for CPLEX and `torch.set_num_threads(1)` for the
  network, so that times are comparable. With your license you may use more threads in
  production. When you measure speed-ups, give the pipeline and the CPLEX baseline the **same**
  thread count.

### 3.4 The optional SCIP backend

The repository can also run the free, open-source SCIP solver (through `pip install
pyscipopt`) in place of CPLEX. With your own CPLEX licence you do not need it, but it can be
useful for a cross-check, or for colleagues without a licence. Every solver call goes through
`mip/solver.py`, which uses CPLEX unless one of these says otherwise (first match wins):

1. a `solver="scip"` argument: `solve_mip(...)`, `solve_relaxation(...)`, `solve_support_qp(...)`,
   `PortfolioModel(...)` and every function in `hybrid/methods.py` accept it;
2. `MIPConfig(solver="scip")`;
3. the environment variable `MIP_SOLVER=scip` (the experiment scripts' `--solver scip` sets it).

Both backends build the same models from `mip/base.py`, and `python -m tests.test_core` checks
that they reach the same optima. What differs:

- SCIP has no counterpart of the CPLEX settings in Section 3.3 (`miqcpstrat`,
  `qcpconvergetol`, the retry ladder). `mip/scip_solver.py` instead rescales the model so that
  SCIP's feasibility tolerance cannot turn into a large objective error.
- SCIP solves continuous problems (the relaxation in stage 1 and the support QPs) with cutting
  planes, so their solves stop at a 1e-4 relative gap. The reported bound `L` is SCIP's dual
  bound, a valid lower bound at most 0.01% below the true relaxation value.
- SCIP solves the stage-1 relaxation about 50× slower than CPLEX's barrier, which removes most of the pipeline's
  speed-up. With `pip install clarabel` and `--relax-solver clarabel` (or `RELAX_SOLVER=clarabel`, or
  `solve_relaxation(..., relax_solver="clarabel")`), the free interior-point solver Clarabel solves the relaxation
  instead: it matches CPLEX's barrier to about 1e-8 in a few milliseconds. In our comparison, SCIP + Clarabel made the
  pipeline 3.5–5× faster than SCIP alone, at the same accuracy.
- SCIP proves MIP gaps of 1e-5 at best on these models; smaller requested gaps (the labelling
  config `REFERENCE` asks for 1e-6) are raised to 1e-5.
- SCIP is slower than CPLEX on these models, much slower on the continuous solves. Do not mix
  SCIP and CPLEX run times; `experiments/compare_solvers.py` times the pipeline against each.
- Experiment results of a SCIP run go to `results/raw_scip/` (and `results/custom/<name>_scip/`
  from the notebook), never to `results/raw/`.

For this integration, keep CPLEX: make sure `MIP_SOLVER` is not set to `scip` in the shell
or the notebook that runs your pipeline.

---

## 4. Describing your problem: the `Instance`

### 4.1 The fields

An `Instance` (`mip/formulation.py`) is one optimisation problem: one account, one rebalance
date and one set of mandate limits. All arrays follow **one asset order**. Keep the asset IDs in
`meta["tickers"]` so you can map results back.

| Field | Shape | Meaning | Units / rules | Typical source in your stack |
|---|---|---|---|---|
| `name` | str | Unique ID of this problem | Make it unique per problem (the predictor cache is keyed on it) | `f"{account}-{date}-{scenario}"` |
| `B` | (N, k) | Factor exposures (loadings) | Any scale | Risk-model vendor exposures (Barra, Axioma, Northfield, in-house) |
| `Sigma_f` | (k, k) | Factor covariance | **Annualised, decimal** (0.04 = 20% vol²). Symmetric PSD. | Risk-model factor covariance |
| `d` | (N,) | Specific (idiosyncratic) variance | **Annualised decimal variance, strictly > 0** | Specific risk, squared |
| `b` | (N,) | Benchmark weights | ≥ 0, **sum to 1**. Names outside the benchmark but in the universe get 0. | Index constituents and weights |
| `K` | int | Maximum number of names held | 1 ≤ K < N | Mandate |
| `lower` | (N,) or scalar | Minimum weight of a **held** name (min buy-in) | ≥ 0 | Mandate / trading desk |
| `upper` | (N,) or scalar | Maximum weight of a name | > 0 (see 4.4 for restricted names) | Mandate, liquidity caps |
| `A` | (m, N) | Coefficients of linear band constraints | One row per band | Exposures, alpha scores, 0/1 group memberships |
| `lo`, `hi` | (m,) | Band limits `lo ≤ A w ≤ hi` | ±inf allowed for factor/alpha rows; **finite** for sector rows | Mandate (often benchmark exposure ± tolerance) |
| `row_kind` | list of m str | `"factor"`, `"alpha"` or `"sector"`: tells the GNN how to read the row | See 4.3 | Your mapping |
| `w_prev` | (N,) or None | Current holdings | Weights, sum ≤ 1 | Holdings system |
| `max_turnover` | float or None | One-way turnover limit `½ Σ|w − w_prev| ≤ T` | Requires `w_prev` | Mandate |
| `meta` | dict | Anything else: `date`, `tickers`, `sector` labels, your scenario ID | Not used by the solver or the GNN | Your keys |

`OBJ_SCALE = 1e4`, so `objective(inst, w)` is tracking variance in %² and its square root is
annualised tracking error in percent. Gaps and thresholds are relative, so this scale only
matters when you compare numbers with your own model (Section 5.4).

### 4.2 Mapping your risk model

- **You have a factor model (the usual case).** Use your exposures as `B`, your factor
  covariance as `Sigma_f` and specific variances as `d`. Any number of factors `k` works for
  CPLEX and the QP layer. The **shipped** encoder and model accept exactly `k = 6`. For any
  other `k`, the encoder's slot counts must be made configurable before training
  (Section 8.2; your agent does this). The GNN's weights do not change shape when you do this.
- **Check `Sigma_f`.** `Instance.R` takes an eigen-decomposition of `Sigma_f` and **clips
  negative eigenvalues to zero without warning**. A factor covariance estimated with missing
  data can have small negative eigenvalues. Fix them before building the instance (nearest PSD
  matrix or eigenvalue floor) so the repository's objective equals yours.
- **You have only a full N×N covariance.** The encoder needs a factor structure. Build a
  statistical factor model: take the top-`k` eigenvectors of Σ as `B` with their eigenvalues on
  the diagonal of `Sigma_f`, and put the remainder `diag(Σ − B Σ_f Bᵀ)` (floored at a small
  positive value) in `d`. The `Instance` objective is then an approximation of yours. Use
  **Mode B** (Section 5.3) so that your exact model makes the decisions that need exactness.
- **Units.** Use annualised decimal variances everywhere. The GNN features are scale-free, but
  CPLEX tolerances (`absmipgap = 1e-9`, the cone tolerance) were tuned at this scale.

### 4.3 Mapping your constraints

The GNN reads each band row with a type. There are exactly three band types, plus the built-in
rows (budget, cardinality, risk factors, turnover). Do **not** add new types, because that
changes the network's input width. Map your constraints onto the existing types:

| Your constraint | Express it as | `row_kind` |
|---|---|---|
| Style/factor exposure band (value, momentum, size, beta, ...) | `A` row = exposures `B[:, j]`, `lo/hi` = benchmark exposure ± tolerance | `"factor"` |
| Any other linear band with continuous coefficients (ESG score, liquidity score, dividend yield, country beta, ...) | `A` row = the score per asset | `"factor"` |
| Minimum alpha / expected return floor | `A` row = alpha score, `lo` = floor, `hi = +inf` | `"alpha"` (one row; any further alpha-like rows → `"factor"`) |
| Sector / industry / country / region active-weight band (0/1 membership) | `A` row = membership, `lo/hi` finite (use 0 and 1 when unbounded) | `"sector"` |
| Max names | `K` | – |
| Min buy-in, max position | `lower`, `upper` | – |
| One-way turnover limit | `w_prev`, `max_turnover` | – |
| Two-way turnover | `max_turnover` = two-way limit / 2 | – |
| Restricted / no-buy list | `upper[i] = 0` and `lower[i] = 0` (the name stays in the universe so its benchmark weight still counts as active risk) | – |
| Must-hold names, round lots, min trade size, transaction costs in the objective, per-trade limits, tax rules | **Cannot be expressed in an `Instance`** | Use Mode B (Section 5.3) |
| Long/short, leverage, negative weights | Out of scope (Section 12) | – |

**Encoder slot limits (shipped encoder):** at most 6 factor bands, 1 alpha row, 12 sector
rows and exactly 6 risk factors. A 7th factor band silently overwrites the alpha slot, and
sector rows beyond 12 (smallest by benchmark weight) are silently dropped from the network's
view. CPLEX still enforces them, so the result stays correct, but the network can't see them.
Section 8.2 covers raising these limits.

### 4.4 A worked example

```python
import numpy as np
from mip.formulation import Instance, check, objective

def build_instance(date, account, data) -> Instance:
    """`data` is whatever your systems give you; this function is the only place that
    knows your column names."""
    univ = data.universe(date)                          # list of asset IDs, fixed order
    n = len(univ)
    B = data.exposures(date, univ, factors=FACTORS)     # (n, k)
    Sigma_f = data.factor_cov(date, FACTORS)            # (k, k), annualised
    d = data.specific_vol(date, univ) ** 2              # (n,), annualised variance
    b = data.benchmark_weights(date, univ); b = b / b.sum()

    rows, lo, hi, kinds = [], [], [], []
    for j, f in enumerate(BANDED_FACTORS):              # exposure bands around the benchmark
        a = B[:, FACTORS.index(f)]
        rows.append(a); lo.append(a @ b - TOL[f]); hi.append(a @ b + TOL[f]); kinds.append("factor")
    alpha = data.alpha(date, univ)
    rows.append(alpha); lo.append(alpha @ b + ALPHA_EDGE); hi.append(np.inf); kinds.append("alpha")
    for s in data.sectors(date, univ).unique():
        m = (data.sectors(date, univ) == s).astype(float)
        rows.append(m); lo.append(max(0.0, m @ b - 0.05)); hi.append(m @ b + 0.05); kinds.append("sector")

    upper = np.full(n, 0.05); lower = np.full(n, 0.002)
    restricted = data.restricted(account, univ)          # boolean mask
    upper[restricted] = 0.0; lower[restricted] = 0.0

    return Instance(
        name=f"{account}-{date}", B=B, Sigma_f=Sigma_f, d=d, b=b, K=40,
        lower=lower, upper=upper, A=np.vstack(rows), lo=np.array(lo), hi=np.array(hi),
        row_kind=kinds, w_prev=data.holdings(account, date, univ), max_turnover=0.20,
        meta={"date": str(date), "account": account, "tickers": univ},
    )
```

### 4.5 Checks to run on every instance you build

- `d > 0`, `b ≥ 0`, `b.sum() ≈ 1`, no NaN in any array (fill missing exposures before this step).
- `min eig(Sigma_f) ≥ −1e-10 · max eig(Sigma_f)`.
- `np.allclose(inst.Sigma, B @ Sigma_f @ B.T + np.diag(d))`.
- Sector rows have finite `lo` and `hi`.
- **Fidelity check against your own risk numbers.** For your current production portfolio
  `w`, `inst.tracking_error(w)` must match the tracking error your risk system reports (after
  unit conversion), and `check(inst, w)["feasible"]` must agree with your compliance check.
- The instance is feasible. `solve_mip` returns a solution, or the labeller drops the instance.

---

## 5. Connecting your CPLEX

### 5.1 Where the pipeline calls CPLEX

These are the only six places where CPLEX is used. Everything else is NumPy/PyTorch. All six
go through `mip/solver.py` (Section 3.4), so they run on CPLEX unless SCIP is chosen.

| # | Call (today) | Where | When | Input | Output that the pipeline uses |
|---|---|---|---|---|---|
| C1 | `solve_mip(inst, REFERENCE)` + `solve_support_qp` + `solve_relaxation` inside `label_instance()` | `experiments/common.py` | **Training-label generation** (offline) | `Instance` | Optimal `w`, `z`, objective, bound, **solution pool** → `Label` |
| C2 | `solve_relaxation(inst)` | `mip/solver.py` (CPLEX backend: `mip/cplex_solver.py`) | **Stage 1** (every inference, and once per training instance) | `Instance` | Fractional `z̄`, `w̄` (GNN input) and lower bound `L` (cascade) |
| C3 | `solve_mip(inst, SUBMIP, fix_zero, fix_one, start)` | `hybrid/methods.cascade_fix` | **Stage 6** (when the cascade rejects) | `Instance` + fixings + warm start | Repaired `w`, `z`, its bound inside the fixed region |
| C4 | `solve_mip(inst, SUBMIP, start)` | `hybrid/methods.cascade_fix` | **Stage 7** (repair infeasible; verified fallback) | `Instance` + warm start | Full-problem `w` |
| C5 | `flipped_region_bound(inst, zeros, ones)` | `hybrid/methods.py` | **Verification** (optional, Section 9.2) | `Instance` + fixings | Lower bound on every portfolio that overturns a fixing |
| C6 | `solve_support_qp(inst, support)` | `mip/solver.py` (CPLEX backend: `mip/cplex_solver.py`) | Label polishing (C1); optional candidate polish in Mode B | `Instance` + support | Exact weights for a fixed set of names |

Stage 4 (the QP layer) **does not** use CPLEX. It is the PyTorch solver in
`neural_network/qp_layer.py`.

`SUBMIP` = perspective formulation, branch-and-cut, 60 s limit, 1e-4 relative gap, 1 thread.
`REFERENCE` = perspective, branch-and-cut, 120 s, 1e-6 gap, solution pool on.

### 5.2 Choose an integration mode

```mermaid
flowchart TD
    Q1{"Can your production problem be written<br/>exactly as an Instance? (Section 4.3)"}
    Q1 -- yes --> A["Mode A: run the repository's CPLEX models<br/>on your license. Use your own model to<br/>cross-check them."]
    Q1 -- "no: extra constraints or objective<br/>terms, or a full covariance" --> B["Mode B: your CPLEX model is the<br/>source of truth. Wrap it in a backend<br/>and the pipeline calls it at C1–C6."]
```

**Mode A** is simpler and reproduces the research exactly. **Mode B** keeps your model as the
authority. The GNN, the samples and the QP layer still run on the `Instance` view of the
problem, and every decision that must be exact (labels, bounds, repair, final feasibility) is
made by your model.

### 5.3 Mode A: the repository's models on your license

With the licensed library installed (Section 3.2), the repository's `PortfolioModel` runs on
your CPLEX without code changes. Your own CPLEX code is then used for one job: showing that
both models describe the same problem. Run this once, and again after every change to your
data mapping:

1. Build 20–50 instances from your data, then solve each one with **both** your model and
   `solve_mip(inst, MIPConfig(mip_gap=1e-6, time_limit=600))`.
2. The optimal objectives must agree to about 1e-5 relative, after converting units (see
   5.4). The portfolios should be the same or tied.
3. For a few random feasible portfolios, your objective function and `objective(inst, w)`
   must agree to rounding, and your feasibility check must agree with `check(inst, w)`.

If they disagree, the mapping in Section 4 is wrong, or your problem has a feature the
`Instance` can't express, and you need Mode B.

### 5.4 Mode B: bring your own CPLEX model

You provide a **solver backend**: a Python object that builds your CPLEX model for a given
`Instance` and offers the five operations below. The pipeline then calls your backend wherever
the table in 5.1 calls the repository's solver. `AGENT_INTEGRATION_GUIDE.md` gives the exact
code-level contract. The operations are:

| Operation | Replaces | What your model must do | Returns |
|---|---|---|---|
| `relax(inst, fix_zero, fix_one, flip=None)` | C2, C5 | Relax `z` to [0, 1] and solve. With `flip=(zeros, ones)`, add the row `Σ_{i∈zeros} zᵢ + Σ_{i∈ones} (1 − zᵢ) ≥ 1` first | `z̄`, `w̄`, **lower bound** (the relaxed optimum), status |
| `solve(inst, fix_zero, fix_one, start, time_limit, mip_gap, pool)` | C1, C3, C4 | Fix those `zᵢ` by bounds, add the MIP start, solve | `w`, `z`, objective, best bound, status, (optionally) the solution pool |
| `solve_support(inst, support)` | C6 | Fix `z` to the support and solve the continuous problem | `w`, objective, status |
| `objective(inst, w)` | `formulation.objective` in the cascade | Your objective evaluated at `w` | float |
| `is_feasible(inst, w)` | `formulation.check` | Your full constraint check | bool |

#### How to provide the model

Use whichever fits how your CPLEX code is written:

- **Python `cplex` API.** Call your own builder function and keep the column indices of `z` and
  `w` in the `Instance` asset order.
- **docplex.** Build the `Model`, then use the underlying `cplex.Cplex` object (docplex's
  `get_cplex()`), or export with `export_as_sav()` and load the file.
- **C++, Java, OPL or another language.** Have your system write the model for each problem
  as a `.sav` (preferred, exact) or `.lp` file. Load it with `cplex.Cplex("problem.sav")` and
  look up the `z` and `w` columns by name (for example `z_<ticker>`). This works for any
  CPLEX model, whatever language built it.

#### What the five operations do in CPLEX terms

- **Relax:** `c.set_problem_type(c.problem_type.QCP)` for a MIQCP (`QP` for a MIQP, `LP` for a
  MILP). The relaxed objective value is a valid lower bound only if the solve status is
  optimal. Treat anything else as "no bound".
- **Fix:** `c.variables.set_upper_bounds([(z_col[i], 0.0) for i in zeros])` and
  `set_lower_bounds([(z_col[i], 1.0) for i in ones])`.
- **Warm start:** `c.MIP_starts.add(cplex.SparsePair(ind=z_cols, val=z_start),
  c.MIP_starts.effort_level.solve_fixed)`. When `z` covers every integer variable in your
  model, `solve_fixed` lets CPLEX complete the continuous part. Otherwise use `repair` or
  `solve_MIP`.
- **Bound:** `c.solution.MIP.get_best_objective()`.
- **Pool:** `c.solution.pool.get_num()`, `get_values(s, z_cols)`, `get_objective_value(s)`.
  Keep distinct `z` vectors, best first.

#### Correctness rules for Mode B

The 1% acceptance test `(f − L)/f ≤ 1%` proves something only when all of the following hold:

1. **The same problem.** `f` (the candidate's objective) and `L` (the relaxation bound) are
   computed on the same model, in the same units. In Mode B, both come from your backend.
2. **The full, positive objective.** Many tracking models minimise
   `wᵀΣw − 2bᵀΣw` and drop the constant `bᵀΣb`. That objective can be negative, and then the
   ratio means nothing. Add the constant back (CPLEX: `c.objective.set_offset(...)`) so the
   objective **equals** the tracking variance.
3. **A feasible candidate.** The QP layer only knows the constraints in the `Instance`. If
   your model has more, check each candidate with `is_feasible`. When it fails, re-solve that
   support's weights with `solve_support`, or treat the candidate as missing (the pipeline then
   repairs).
4. **A strong relaxation.** The GNN reads `z̄` and the cascade uses `L`. Both come from the
   **perspective** relaxation, which gives the "relax" in GNN-relax its effect: it raised the
   share of exactly optimal network portfolios at 300 assets from 2.5% to 73%. A big-M model's
   relaxation has a bound near zero and `z̄ᵢ ≈ wᵢ/uᵢ`, which carries almost no information.
   If your model is big-M, either:
   - add the perspective reformulation to it. Split `wᵢ = bᵢzᵢ + aᵢ`, replace `dᵢaᵢ²` by
     `dᵢsᵢ` with the rotated cone `aᵢ² ≤ sᵢzᵢ`, and add the fixed charge `dᵢbᵢ²(1 − zᵢ)`. See
     `build_spec` in `mip/base.py` for the exact construction. Or:
   - keep using the repository's `solve_relaxation(inst)` for stage 1. Its bound is valid for
     your problem **only if** your problem is a restriction of the `Instance` problem: your
     feasible set lies inside the `Instance`'s, and your objective is ≥ the `Instance`
     objective everywhere (extra constraints and extra non-negative cost terms are fine, a
     subtracted alpha term is not).
5. **The same relaxation in training and inference.** The GNN learns from `z̄`/`w̄`. Labels
   must store the relaxation computed exactly as stage 1 will compute it in production.

### 5.5 Using solutions you already have as training labels

If your production system already solves these problems, its solutions can become labels, with
care:

- You need the **exact inputs** for each past problem (point-in-time risk model, benchmark,
  limits, holdings), so the `Instance` can be rebuilt.
- The solution must be **optimal or close** (gap ≤ 1e-4). Production runs stopped at a time
  limit or a loose gap would teach the network suboptimal names.
- The best inclusion target is the **pool marginal**: how often each asset appears among the
  near-optimal portfolios CPLEX visited, weighted by `exp(−(obj − best)/(0.01·best))`. If you
  only stored the final portfolio, the target falls back to that one `z`, which is weaker. It is
  usually worth **re-solving with the pool switched on**.
- Compute and store the relaxation (`relax_z`, `relax_w`, `relax_bound`) for each one.

```python
import numpy as np
from mip.formulation import Label, check, objective, pool_marginals

def label_from_existing(inst, w_opt, bound, pool_ws, relax):      # relax = (z̄, w̄, L)
    assert check(inst, w_opt, tol=1e-5)["feasible"]
    obj = objective(inst, w_opt)
    z = (w_opt > 1e-7).astype("int8")
    pool = sorted({(objective(inst, w), (w > 1e-7).astype("int8").tobytes()) for w in [w_opt, *pool_ws]})
    pool = [(o, np.frombuffer(zb, dtype="int8")) for o, zb in pool]
    return Label(w=w_opt, z=z, objective=obj, bound=bound, gap=max(0.0, (obj - bound) / obj),
                 status="imported", proven_optimal=(obj - bound) / obj <= 1e-4, runtime=0.0, nodes=0,
                 pool=pool, marginals=pool_marginals(pool, obj),
                 relax_z=relax[0], relax_w=relax[1], relax_bound=relax[2])
```

---

## 6. What data goes into each stage

| Stage | Input | Output | Shapes |
|---|---|---|---|
| **1. Relaxation** (CPLEX) | The whole `Instance`, with `z ∈ [0, 1]` in the perspective model | `z̄` (how strongly the relaxation wants each name), `w̄` (relaxed weights), `L` (relaxed optimum = lower bound) | (N,), (N,), scalar |
| **2. GNN** | `encode(inst, (z̄, w̄))`: asset features, row features, edge weights, edge mask | `p` = P(name i is held), `ŵ` = rough weights | asset (N×18), row (R×13), edge/mask (R×N) → (N,), (N,) |
| **3. Sampling** | `p`, `K`, seed | 16 distinct sets of exactly K names: the top-K set, plus 15 sets drawn by Gumbel-perturbing the logits of `p` | 16 index arrays |
| **4. QP layer** (PyTorch) | `Instance`, the 16 sets, `ŵ` as warm start | For each set, the optimal weights when exactly those names are held (or "infeasible"). The best feasible one is the **candidate** `w_c`. | (N,) |
| **5. Cascade** | `f(w_c)`, `L` | Accept if `(f − L)/f ≤ 0.01` | – |
| **6. Fix-70% repair** (CPLEX) | `Instance`; the 70% of binaries with largest `|pᵢ − 0.5|` fixed (to 1 if `pᵢ > 0.5`, at most K of them; else 0); MIP start = `w_c` | Repaired portfolio, CPLEX's bound inside the fixed region | (N,) |
| **7. Fallback** (CPLEX) | `Instance`, MIP start | Full-problem portfolio | (N,) |
| **Output** | – | `w`, the path taken (`accept`, `fix`, `fallback`, `verified fallback`), the bounds | – |

`R` (the number of row nodes) is 28 in the shipped encoder: budget, cardinality, 6 factor
bands, alpha, 12 sector slots, 6 risk factors and turnover. Rows that don't apply to an instance
are masked out.

### 6.1 The 18 asset features (per name *i*)

All features are scale-free. Multiplying every variance by a constant, or reordering the
assets, leaves them unchanged. This is why one trained network works at any `N`.

| # | Feature | Formula |
|---|---|---|
| 1 | `log_rel_bench` | `clip(log(N·bᵢ), −6, 4)/2` |
| 2 | `bench_x_K` | `clip(K·bᵢ, 0, 5)` |
| 3 | `rel_idio_vol` | `√dᵢ / √median(d) − 1` |
| 4 | `log_rel_excl_cost` | `clip(log(eᵢ/mean(e)), −9, 6)/3` with `eᵢ = dᵢbᵢ²` (cost of leaving name i out) |
| 5–6 | `rank_bench`, `rank_excl_cost` | percentile ranks of `b` and `e` |
| 7–8 | `upper_x_K`, `lower_x_K` | `clip(K·uᵢ, 0, 5)/5`, `K·ℓᵢ` |
| 9 | `bench_over_upper` | `clip(bᵢ/uᵢ, 0, 3)` |
| 10 | `factor_risk_share` | factor variance / total variance of name i |
| 11 | `beta_to_bench` | `(Σb)ᵢ / (bᵀΣb) − 1` |
| 12 | `K_over_N` | `K/N` |
| 13–15 | `has_prev`, `prev_x_K`, `held_prev` | whether there are previous holdings, `clip(K·wᵢ^prev, 0, 5)`, `1[wᵢ^prev > 0]` |
| 16–18 | `has_relax`, `relax_z`, `relax_w_x_K` | whether a relaxation was supplied, `z̄ᵢ`, `clip(K·w̄ᵢ, 0, 5)`. **These three make the model "GNN-relax".** |

### 6.2 The 13 row features and the edges

Each row node has a 7-way one-hot type (budget, cardinality, factor, alpha, sector, risk,
turnover) plus up to 6 numbers:

| Row type | Edge weight to asset i | Extra row features |
|---|---|---|
| budget | 1 | – |
| cardinality | 1 | `K/N` |
| factor / alpha | `(aᵢ − mean a)/sd a` | distance from benchmark exposure to `lo` and `hi` in sd units (×10, clipped), has-`lo`, has-`hi`, benchmark exposure in sd units |
| sector | membership (edges only to members) | `10(lo − aᵀb)`, `10(hi − aᵀb)`, 1, 1, benchmark weight of the group |
| risk (one per rotated factor, largest first) | `(rᵢ − mean r)/√median(d)` | share of total factor variance, benchmark exposure |
| turnover | `K·wᵢ^prev` (edges only to held names) | `T` |

The network passes messages between assets and rows three times. Each round, rows gather from
their assets, then assets gather from their rows. A message has a learned part and a
coefficient-weighted part. The two output heads read the concatenation of every round's asset
states.

---

## 7. Building a training set with your CPLEX

### 7.1 What a training example is

One example is `(Instance, Label)`. The `Label` holds the optimal `w` and `z`, the objective
and bound, the **solution pool**, the **pool marginals** (the inclusion targets), and the
**relaxation** (`relax_z`, `relax_w`, `relax_bound`) that the GNN-relax model reads as input.

### 7.2 How many, and how varied

- The paper's model was trained on **3,931 instances** (4,000 generated, the infeasible ones
  dropped) and validated on 387. Aim for **several thousand**.
- **Vary the things that vary in production:** dates (market regimes), accounts/mandates, `K`,
  band tolerances, position limits, turnover limits, and whether previous holdings exist. The
  research drew 4 random constraint sets per real date (`real_train` in
  `experiments/make_datasets.py`), with levels in the proportion basic 20% / factor 60% /
  full 20%.
- **Keep K/N in your production range.** Performance dropped when K/N moved outside the
  training range (the `ood_cardinality` test).
- **Splits must be chronological.** Train on early dates, validate on the next block, test on
  the latest dates. The research used the last 40 training dates as validation. Use only
  point-in-time inputs (risk model, benchmark and alpha as known on that date).
- **Large universes.** The GNN generalises upward: trained on 50 and 100 assets, it kept its
  accuracy at 200, 300 and on the Nasdaq-100. If labelling full-size problems with CPLEX is
  too slow, label **sub-universes**: random or largest-cap subsets of a few hundred names,
  with the benchmark renormalised and K scaled to keep K/N. Then **validate on full-size
  problems**.
- **Synthetic pre-training (recommended when you have few real dates).** `data/synthetic.py`
  generates unlimited instances (`SynthSpec` sets the number of factors, sectors, the K range,
  band widths and turnover). Pre-train on synthetic instances shaped like your problem, then
  fine-tune on your real instances. This is how the research's Nasdaq-100 model was built
  (`gnn_real`: initialised from the synthetic model, 20 epochs at learning rate 5e-4).

### 7.3 Labelling with your CPLEX

In Mode A, the repository's labeller runs on your license:

```python
from experiments.common import label_many
from mip.formulation import save_dataset

instances = [build_instance(d, acct, data) for d in train_dates for acct in accounts]
instances, labels, info = label_many(instances, workers=8, desc="my-train")
save_dataset("data/cache/instances/my_train.pkl", instances, labels, info)
print(info)   # generated / feasible / proven_optimal / numerical_retries / seconds
```

`label_instance()` solves each instance with `REFERENCE` (perspective, 1e-6 gap, 120 s, pool
on), re-solves the weights exactly on the optimal support, computes the pool marginals, and
solves and stores the relaxation. Infeasible instances are dropped. Labelling is not timed, so
use as many workers and threads as you like. The research labelled 4,000 instances of 50–100
assets in about 20 minutes with 8 processes. Larger problems take much longer, so plan for it
and raise the 120 s limit (your agent will make it configurable).

In Mode B, the same steps run through your backend (`solve` with `pool=True` and
`mip_gap=1e-6`, then `solve_support`, then `relax`).

**Before training, check:** the share of labels proven optimal (drop or down-weight labels
whose gap is above 1e-4), that every label has a relaxation, and that every `label.w` passes
`check()` (and your own feasibility check in Mode B).

---

## 8. Training the GNN

### 8.1 The configuration of the paper's model

The paper's `gnn_relax` was trained with:

```python
from neural_network.train import TrainConfig, train, save_model, load_model
from mip.formulation import load_dataset

tr = load_dataset("data/cache/instances/my_train.pkl")
va = load_dataset("data/cache/instances/my_val.pkl")
cfg = TrainConfig(model="gnn", relax_features=True,          # GNN-relax
                  hidden=64, rounds=3,                        # architecture: do not change
                  epochs=40, batch_size=32, lr=2e-3, weight_decay=1e-5,
                  beta_w=1.0, constraint="none", label="marginal", seed=0)
model, history = train(cfg, (tr["instances"], tr["labels"]), (va["instances"], va["labels"]))
save_model("results/models/gnn_relax_mine.pt", model, cfg, history)
```

- **Loss:** binary cross-entropy of the inclusion logits against the pool marginals, plus a
  squared error on `K·w`. Raw network outputs are never treated as portfolios. Stages 3–4 do
  that.
- **Model selection:** the epoch with the lowest validation `bce + mse` is kept.
- **What to watch:** `recall@K` in the log, the share of the optimal names found among the
  network's top K. It should rise steadily and plateau.
- **Fine-tuning instead of training from scratch:** pass
  `init=load_model("results/models/gnn_relax.pt")[0].state_dict()` with `epochs=20, lr=5e-4`.
  The weights load even if you raise the encoder's slot counts (8.2), because the network's
  shapes don't depend on them. Whether the warm start helps on your data is an empirical
  question, so compare against training from scratch on your validation set.

### 8.2 More than six factors, more bands or more groups

The shipped encoder has fixed slots: 6 factor bands, 1 alpha row, 12 sector rows, 6 risk
factors and 1 turnover row. Unused slots are masked. To use your risk model as it is, the slot
counts become settings stored with each trained model, for example 40 factor bands, 2 alpha
rows, 70 group rows and 75 risk factors. The integration agent makes this change
(`AGENT_INTEGRATION_GUIDE.md`, Phase 3). The default settings reproduce the current encoder
exactly, so `gnn_relax.pt` and the research results are unaffected. **The architecture does
not change.** The asset and row feature widths (18 and 13), the hidden size, the 3 rounds and
the heads stay the same. Only the number of row nodes in the graph changes, which the GNN
handles natively.

### 8.3 Compute and memory

Each message-passing step creates a tensor of size batch × rows × assets × 64. With 28 rows and
100 assets this is small. With 160 rows and 3,000 assets at batch size 32 it is about 4 GB per
layer, so reduce `batch_size`, train on sub-universes (7.2), or use a GPU
(`TrainConfig(device="cuda")`). Inference is one instance at a time and stays light.
Batches are grouped by universe size `N`, so many different `N` values mean smaller batches.
That is harmless, but training gets a little slower.

---

## 9. Running the pipeline

### 9.1 The paper's configuration (Mode A)

```python
import torch
from mip.solver import solve_relaxation
from neural_network.features import encode
from neural_network.train import load_model, predict
from neural_network.decode import decode_sample
from hybrid.methods import cascade_fix

torch.set_num_threads(1)
model, cfg, _ = load_model("results/models/gnn_relax_mine.pt")

def gnn_relax_pipeline(inst, verify=False, threshold=0.01, coverage=0.7, n_samples=16, seed=0):
    rel = solve_relaxation(inst)                                            # 1. relaxation: z̄, w̄, L
    hint = (rel.z, rel.w) if rel.feasible else None
    p, w_hat = predict(model, inst, encode(inst, hint))                     # 2. GNN
    cand = decode_sample(inst, p, w_hat, n_samples=n_samples, seed=seed).w  # 3-4. samples + QP layer
    return cascade_fix(inst, p, cand, threshold=threshold, coverage=coverage,  # 5-7. cascade, repair, fallback
                       verify=verify, certificate="flipped", relaxation=rel)

out = gnn_relax_pipeline(inst)
w = out.w                       # the portfolio, in inst asset order (inst.meta["tickers"])
print(out.info["path"], out.runtime)
```

`cand` is `None` when none of the 16 sets admits a feasible portfolio. The pipeline then goes
straight to the repair. Pass `relaxation=rel` so the relaxation is solved once and reused by
the cascade.

In **Mode B**, the same sequence runs through your backend (the agent builds this as
`integration/pipeline.py`, tested to give identical results to the code above when the backend
is the repository's own solver).

### 9.2 Verified or unverified

An **accepted** portfolio is always proven within 1% of the optimum. A **repaired** one is
not, because CPLEX proves it optimal only among portfolios that keep the fixed decisions. In the
research this produced one 76.3% outlier among 150 instances.

| Preset | Settings | When to use it |
|---|---|---|
| `paper` (the results table in Section 1) | `verify=False` | Throughput-bound batch jobs (backtests, scenario sweeps) where outliers are checked afterwards. 4× faster than CPLEX in the median, 6–8× in the mean. |
| `certified` (recommended for production) | `verify=True, certificate="flipped"` | Every portfolio must be within 1%. It adds one extra relaxation solve, and only when the plain bound fails to certify the repair. It also solves the full problem when certification still fails. Same worst gap as the strictest variant, about 3× faster than CPLEX in the median at 50–100 names. At 200–300 names it certified every repaired portfolio without a full solve. |

The `"relax"` certificate (the stage-1 bound only) is too loose: two thirds of instances fell
back to a full solve. Don't use it.

### 9.3 Parameters you may tune (on validation data, never on test)

| Parameter | Paper | Effect |
|---|---|---|
| `n_samples` | 16 | More samples give fewer missing candidates and a smaller gap, for a few milliseconds each. 1 → 16 cut "no feasible candidate" from 12.8% to 5.4%. |
| `threshold` | 0.01 | Higher accepts more often, so it's faster but less exact. For exact optima at a few hundred names, the research found 0.1% with 80% fixing gave 97.5% optimal, at most 0.034% off, and 5.8× faster. |
| `coverage` | 0.7 | The share of binaries fixed in the repair. Higher is faster but riskier (at 90%, 7.5% of portfolios were no longer optimal). **At 1,000+ names use 0.8 or more**: 70% of 3,000 still leaves 900 free binaries. |
| `SUBMIP.time_limit` | 60 s | Raise it for large universes. |
| CPLEX threads | 1 | Your choice in production. Keep the baseline at the same setting when you compare. |

---

## 10. Checking that it works on your problems

1. **Self-tests on your CPLEX:** `python -m tests.test_core cplex` (without the argument it also
   tests SCIP when `pyscipopt` is installed).
2. **Reproduce the research (optional, about an hour).** Regenerate the synthetic test sets and
   run the paper's pipeline with the shipped model. Back up `results/raw/` first, because this
   overwrites the CSV files there.
   ```bash
   python -m experiments.make_datasets --only test,test_n200,test_n300
   python -m experiments.exp6_pipeline --relax-pipeline --only test,test_n200,test_n300
   ```
   `results/raw/pipeline_relaxpipe_test.csv` should show about 96% of instances within 0.01%.
3. **Your test set.** On held-out (later) dates, compute these metrics for the pipeline and for
   your CPLEX baseline at a 0.01% gap and at a 1% gap, with the same threads:
   - **accepted**: share returned without calling CPLEX's MIP;
   - **optimal**: share with gap ≤ 0.01% to the reference;
   - **within 1%**, **worst gap**;
   - **median and mean time**, and **speed-up** = per-instance CPLEX time / pipeline time
     (median);
   - **feasible**: must be 100%, checked with `check()` and, in Mode B, with your own check.

   `stats.metrics.evaluate(inst, label, w)` returns the gap, feasibility and support metrics
   against a reference `Label`.
4. **Compare against simple baselines:** top-K benchmark names + QP (`hybrid.methods.bench_topk`)
   and relaxation rounding + QP (`hybrid.methods.relax_round`). The pipeline should beat both
   clearly. If it doesn't, the network is not learning (check `recall@K` and the label
   quality).
5. **Shadow-run before switching:** run the pipeline next to your production solver for a
   period and compare the portfolios, the tracking error and the times.

---

## 11. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `CommunityEditionLimit` / CPLEX error 1016 | The Community Edition wheel is still the one being imported | `pip uninstall cplex`, install your Studio's Python API, check `cplex.__file__` |
| `ValueError: The encoder expects 6 factors` | `k ≠ 6` with the shipped encoder | Configurable encoder slots (Section 8.2) |
| NaN in network outputs | NaN or inf in inputs; a sector row with an infinite `lo`/`hi`; `d = 0`; `upper = 0` together with `b = 0` | Validate instances (Section 4.5); give sector bands finite limits |
| Repository objective ≠ your risk system's tracking error | Units (annual vs daily, vol vs variance), a non-PSD `Sigma_f` being clipped, wrong asset order | Section 4.2 and 4.5 fidelity check |
| Many instances dropped as infeasible | Bands too tight for `K` names, or `lower·K > 1` | Check the mandate mapping, widen tolerances in synthetic training draws |
| Almost no candidates accepted | Weak relaxation (big-M in Mode B), or a network trained on a different problem distribution | Perspective relaxation; retrain or fine-tune on representative data |
| Cascade accepts portfolios your system calls suboptimal | Bound and objective from different models or units; missing `bᵀΣb` constant | Section 5.4 rules 1–2 |
| CPLEX error 3019 | Barrier failed on a cone subproblem | The retry ladder handles it. If it keeps happening, check scaling (annualised decimals) |
| Training runs out of memory | Large `N` × many rows × batch | Smaller `batch_size`, sub-universes, GPU |
| Good validation, poor live results | Look-ahead in training data, or a regime shift | Chronological splits, point-in-time inputs, periodic re-training |

---

## 12. Scope and limitations

- **Problem class:** long-only, fully invested, cardinality-constrained **tracking-variance
  minimisation** with linear constraints and an optional turnover limit. Mean-variance
  objectives with a return term, long/short books, leverage and absolute-risk portfolios
  (no benchmark) are not what the network was designed or trained for. Mode B can carry extra
  constraints and cost terms, but the GNN and the QP layer still optimise the tracking-variance
  core.
- **Candidates hold exactly K names.** If the optimum holds fewer (possible with large
  minimum buy-ins), only the repair can find it.
- **Tested range.** The research tested 50–300 names. The 200- and 300-name tests used factor
  constraints only, without sector or turnover limits. The settings were tuned on the same test
  sets that are reported. **Behaviour at 1,000+ names with every constraint type has not been
  measured.** The trends from 200 to 300 names (a better candidate, a tighter bound, more
  acceptances) suggest it improves, but you need to verify that on your own validation and test
  sets before relying on it.
- **No look-ahead protection beyond what your data provides.** The pipeline uses whatever
  inputs you give it.

---

---

## References

1. V. Nair et al. *Solving Mixed Integer Programs Using Neural Networks.* arXiv:2012.13349, 2020.
2. Q. Han et al. *A GNN-Guided Predict-and-Search Framework for Mixed-Integer Linear Programming.* arXiv:2302.05636, 2023.
3. M. Paulus and A. Krause. *Learning to Dive in Branch and Bound.* arXiv:2301.09943, 2023.
4. N. Ranabhat et al. *Large-Scale Portfolio Optimization with Variational Neural Annealing.* arXiv:2507.07159, 2025.
5. B. Amos and J. Z. Kolter. *OptNet: Differentiable Optimization as a Layer in Neural Networks.* ICML 2017.
6. R. Sambharya et al. *End-to-End Learning to Warm-Start for Real-Time Quadratic Optimization.* L4DC 2023.
7. A. Frangioni and C. Gentile. *Perspective Cuts for a Class of Convex 0–1 Mixed Integer Programs.* Math. Programming 106(2), 2006.
8. O. Günlük and J. Linderoth. *Perspective Reformulations of Mixed Integer Nonlinear Programs with Indicator Variables.* Math. Programming 124, 2010.
9. B. Stellato et al. *OSQP: An Operator Splitting Solver for Quadratic Programs.* Math. Programming Computation 12, 2020.
10. F. Fioretto, T. Mak and P. Van Hentenryck. *Predicting AC Optimal Power Flows: Combining Deep Learning and Lagrangian Dual Methods.* AAAI 2020.
11. M. Gasse et al. *Exact Combinatorial Optimization with Graph Convolutional Neural Networks.* NeurIPS 2019.
12. D. Bertsimas and B. Stellato. *Online Mixed-Integer Optimization in Milliseconds.* INFORMS J. on Computing 34(4), 2022.
