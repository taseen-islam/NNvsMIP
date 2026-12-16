# Agent Integration Guide: GNN-relax pipeline on a user's own data and CPLEX

**Audience: an AI coding agent (for example Claude Code) working in a clone of this repository.**
The human-facing explanation is [`INTEGRATION_GUIDE.md`](INTEGRATION_GUIDE.md). Read it once
before starting; this file tells you exactly what to build, in what order, how to test it, and
what you must never change.

**Solver layer.** Import solver functions from `mip.solver`, not from a backend module. It runs
CPLEX (`mip/cplex_solver.py`, the default) or SCIP (`mip/scip_solver.py`), chosen in this order:
a `solver=` argument, then `MIPConfig.solver`, then `$MIP_SOLVER`, then `"cplex"`. Both build the
same model from `mip/base.py` (`build_spec`), and `from mip.cplex_solver import ...` still works.
This guide is about the user's CPLEX, so keep the default: never pass `solver="scip"`, and make
sure `MIP_SOLVER` is unset or `cplex` in every environment that runs the integration (invariant 11).
The SCIP backend is an optional free alternative, described in the README and in Section 3.4 of
`INTEGRATION_GUIDE.md`.

---

## 0. Goal and definition of done

**Goal.** Make the GNN-relax pipeline of this repository (relaxation → bipartite GNN → 16
sampled supports → QP layer → 1% cascade → fix-70% repair → CPLEX fallback, optionally verified
with the flipped-region certificate) run end to end on **the user's own data**, **trained on the
user's own CPLEX-labelled problems**, and calling **the user's own licensed CPLEX** (and, if the
user has one, **the user's own CPLEX model**) at every point where the pipeline uses CPLEX.

**Fixed (do not change):** the GNN architecture, the encoder feature definitions, the QP layer,
the sampling scheme, the cascade/repair/fallback logic and its default parameters, and the CPLEX
correctness settings. **Supplied by the user:** data, CPLEX installation, labels, optionally the
CPLEX model.

**Done means all of the following hold** (details in Phase 8):

1. `python -m tests.test_core cplex` passes with the user's licensed CPLEX, and a model above
   1000 variables solves. (If `pyscipopt` is installed, `python -m tests.test_core` also checks
   SCIP and SCIP vs CPLEX; report its result, but it is not part of done.)
2. The default encoder is bit-identical to the original; `results/models/gnn_relax.pt`
   produces identical predictions before and after your changes.
3. With the repository's solver as backend, the new pipeline reproduces
   `hybrid.methods.cascade_fix` exactly (same path, same weights).
4. The user's problem is represented faithfully: in Mode A, the user's model and the
   repository's model give the same optimum; in Mode B, the backend passes its contract tests.
5. A GNN-relax model trained on the user's labels exists, with its config and training history.
6. An evaluation report on held-out user problems exists, in the format of Appendix A (the
   research results table), with 100% feasible portfolios and every failure reported honestly.
7. Nothing under `results/raw/`, `results/models/` (except new files) or the existing research
   scripts' behaviour has changed. User data is not committed.

**What the clone contains.** The repository is the public `nn_code` branch of
`github.com/taseen-islam/NNvsMIP`. Work only from what is in the clone. Do not look for, or ask
for, the research's model document, LaTeX report or cached datasets; everything you need from
them is in this file and in `INTEGRATION_GUIDE.md`. Specifically:

- `data/cache/` is git-ignored: **no datasets and no Nasdaq-100 panel** are present.
  Regenerate synthetic sets with `python -m experiments.make_datasets --only <names>` (CPLEX
  only, no downloads). Do not build the Nasdaq-100 panel (`data/build_dataset.py` downloads
  from Yahoo and other public sources) unless the user asks.
- `results/models/*.pt` **are present**, including `gnn_relax.pt` (the paper's model) and
  `gnn.pt` (used by `tests/test_core.py`).
- `stats/` contains only `metrics.py` (no `__init__.py`, so `stats` is an implicit namespace
  package; `from stats.metrics import ...` works). **`stats/style.py` and `stats/report.py` are
  not published**, so `run_new_dataset.ipynb` fails at its `from stats.style import ...` line
  (Section 3 of the notebook), and the final `report` step of `experiments/run_all.py` fails.
  Neither is needed for the integration. Do not use the notebook as the integration path, and do
  not recreate those modules unless the user asks.
- `papers/` holds only the project proposal PDF. `README.md` mentions `papers/paper/`,
  `stats/report.py` and helper scripts that are not in the clone; ignore those lines.
8. `integration/README.md` tells the user how to run everything.

---

## 1. Non-negotiable rules

1. **Architecture is frozen.** `neural_network/models.py::BipartiteGNN` keeps `hidden=64`,
   `rounds=3`, input widths `N_ASSET = 18` and `N_ROW = 13`, the `_HalfConv` update, the skip
   concatenation and both heads. Do not add features, row types or layers. More row *nodes*
   (more slots) are allowed; more row *types* or features are not.
2. **Defaults are frozen.** Every existing function keeps its signature defaults and its
   behaviour when called as today. Add new optional parameters only, with defaults that
   reproduce current behaviour exactly. Prefer putting new code in a new `integration/` package.
3. **Do not modify** `mip/formulation.py::Instance` or `Label` fields (pickled datasets depend on
   them), `results/raw/*`, existing `results/models/*.pt`, `experiments/exp*.py`.
   Do not run `experiments/exp*.py` or `experiments/run_all.py` without first copying
   `results/raw/` aside: they overwrite tracked result files.
4. **CPLEX correctness settings stay:** for the perspective (or any conic) model,
   `mip.strategy.miqcpstrat = 1` and `barrier.qcpconvergetol = 1e-9`; `mip.tolerances.absmipgap
   = 1e-9`; the `RETRY_LADDER` on error 3019 (`mip/cplex_solver.py:72-76`, `:287-294`,
   `:316-322`).
5. **Score with the problem's own functions**, never with a solver's reported number:
   `mip.formulation.objective` / `check` in Mode A; the backend's `objective` / `is_feasible`
   in Mode B.
6. **Certificate soundness.** A gap `(f − L)/f` may only be used to accept a portfolio when `f`
   and `L` come from the same model, the same units, with constant terms included, `L` is from a
   solve with optimal status, and the portfolio is feasible for the user's model.
7. **No look-ahead.** Train/validation/test splits are chronological; inputs are point-in-time.
8. **Privacy.** User data, model files, label pickles and license material stay local:
   `data/cache/` is git-ignored; put any other user artefacts under a git-ignored path. Never
   send user data to external services. Do not read or commit `.env`. Do not commit or push
   unless the user asks.
9. **Report outcomes faithfully.** If a test fails or a number is worse than the paper's, say so
   with the output.
10. **Ask, don't guess,** on anything in Phase 0 that the user has not answered. Record every
    answer in `integration/INTEGRATION_SPEC.md`.
11. **The solver is CPLEX.** Import solver functions from `mip.solver`. Check
    `mip.solver.get_solver() == "cplex"` at the start of every entry point you write (labelling,
    training, pipeline, evaluation) and record it in the spec. `MIP_SOLVER` is inherited by
    worker processes, so a stray `MIP_SOLVER=scip` would switch every solve silently.

---

## 2. Repository map (the symbols you will use)

| Symbol | Location | Role |
|---|---|---|
| `Instance` | `mip/formulation.py:39-146` | Problem data. `R` (`:116-126`) eigen-rotates `Sigma_f` and **clips negative eigenvalues**. |
| `objective`, `check` | `mip/formulation.py:149-215` | Objective (×`OBJ_SCALE = 1e4`) and constraint residuals |
| `Label`, `pool_marginals`, `save_dataset`, `load_dataset` | `mip/formulation.py:225-274` | Reference solution; inclusion targets (temperature 0.01) |
| `get_solver`, `set_solver`, `backend`, `solver_errors` | `mip/solver.py` | Solver choice: `solver=` argument > `MIPConfig.solver` > `$MIP_SOLVER` > `"cplex"`; the interface to import |
| `MIPConfig`, `REFERENCE` | `mip/base.py:41-83` | Solve settings; labelling config (perspective, bc, 120 s, gap 1e-6, pool) |
| `PortfolioModel` | `mip/cplex_solver.py:106-226` (model data: `build_spec`, `mip/base.py:172-262`; hooks: `ModelBase`, `mip/base.py:330-432`) | CPLEX model (`bigm`/`split`/`perspective`), `fix`, `add_start`, `add_trust_region`, `add_flip_row`, `_pool`, `solve` |
| `solve_mip`, `solve_relaxation`, `solve_support_qp` | `mip/cplex_solver.py:260-358` (import them from `mip/solver.py`) | CPLEX calls C1–C4, C6 |
| `encode`, `collate` | `neural_network/features.py:54-165` | Bipartite encoding; slot layout `:30-47` |
| `BipartiteGNN` | `neural_network/models.py:62-81` | The architecture (218,050 parameters) |
| `TrainConfig`, `train`, `EncodedSet`, `save_model`, `load_model`, `predict` | `neural_network/train.py` | Training/inference |
| `solve_supports` | `neural_network/qp_layer.py:222-264` | Stage 4, batched ADMM + polish (no CPLEX) |
| `sample_supports`, `decode_sample` | `neural_network/decode.py:70-106` | Stages 3–4 |
| `confident_fixings`, `flipped_region_bound`, `cascade_fix`, `SUBMIP` | `hybrid/methods.py:48, 93-101, 205-283` | Stages 5–7 + verification (CPLEX calls C3–C5) |
| `label_instance`, `label_many`, `Predictor` | `experiments/common.py:105-257` | Labelling (C1), timed inference |
| `RUNS["gnn_relax"]` | `experiments/train_models.py:37` | Training recipe of the paper's model |
| `SynthSpec`, `generate`, `generate_many`, `portfolio_targets` | `data/synthetic.py` | Synthetic instances for pre-training |
| `evaluate`, `Outcome` | `stats/metrics.py` | Metrics against a reference label |

Research-only (ignore for integration): `data/dataloader.py`, `data/nasdaq.py`,
`data/build_dataset.py`, `data/real_instances.py`, `portfolio/`, `experiments/exp0-5,7`,
`experiments/run_all.py`, `run_new_dataset.ipynb` (six Fama-French factors only, and it
needs the unpublished `stats/style.py`).

---

## 3. The reference pipeline (the behaviour you must reproduce)

This is the GNN-relax pipeline of the research, expressed with the existing code. Every
new implementation must be equivalent to it when the backend is the repository's solver.

```python
torch.set_num_threads(1)
model, cfg, _ = load_model(MODEL_PATH)              # cfg.relax_features must be True

def reference_pipeline(inst, verify=False, threshold=0.01, coverage=0.7, n_samples=16, seed=0):
    rel = solve_relaxation(inst)                                    # 1  C2: z̄, w̄, L (perspective, QCP)
    hint = (rel.z, rel.w) if rel.feasible else None
    p, w_hat = predict(model, inst, encode(inst, hint))             # 2  GNN: p (N,), ŵ (N,)
    cand = decode_sample(inst, p, w_hat, n_samples=n_samples,       # 3  top-K + Gumbel(temperature 1.0) supports
                         seed=seed).w                               # 4  QP layer; best feasible by objective; may be None
    return cascade_fix(inst, p, cand, threshold=threshold,          # 5  accept if (f − L)/f ≤ threshold
                       coverage=coverage, config=SUBMIP,            # 6  fix most-confident 70% (≤ K ones), C3, MIP start = cand
                       verify=verify, certificate="flipped",        # 7  infeasible repair → full solve C4
                       relaxation=rel)                              #    verify: flipped-region C5, then full solve if still > threshold
```

Presets:

| Preset | Arguments | Source |
|---|---|---|
| `paper` | `verify=False` | Appendix A, Table A1 (the headline results) |
| `certified` (default for production unless the user says otherwise) | `verify=True, certificate="flipped"` | Appendix A, Table A2 |
| `exact_large` | `threshold=0.001, coverage=0.8` | Appendix A (a few hundred names: 97.5% optimal, worst 0.034%, 5.8× faster than CPLEX) |

`SUBMIP = MIPConfig(formulation="perspective", algorithm="bc", time_limit=60.0, mip_gap=1e-4)`,
threads 1. For universes of 1,000+ names, expose `coverage` (recommend ≥ 0.8) and
`time_limit` as configuration; do not change the defaults in `hybrid/methods.py`.

Logic of `cascade_fix` (`hybrid/methods.py:221-283`), step by step, which your backend-based
version must mirror exactly:

1. `bound = rel.bound if rel.feasible else nan`; `start = (cand, cand > 1e-7)` if `cand` else `None`.
2. If `cand` and `bound` finite and `(objective(cand) − bound)/objective(cand) ≤ threshold` →
   return `cand`, path `"accept"`, `certified_gap`.
3. `zeros, ones = confident_fixings(p, K, coverage)`; `res = solve(fix_zero=zeros,
   fix_one=ones, start=start)`; path `"fix"`, `cert = bound`.
4. If `not res.feasible` → `res = solve(start=start)` (full problem), path `"fallback"`.
5. Elif `verify`: `cert = bound if finite else −inf`. If `certificate == "flipped"` and
   `(res.objective − cert)/res.objective > threshold`: `l_in = res.bound if finite else −inf`;
   `l_out = flipped bound` (relaxation with row `Σ_{zeros} z + Σ_{ones}(1 − z) ≥ 1`;
   optimal → its value, infeasible → `+inf`, otherwise `−inf`); `cert = max(cert, min(l_in,
   l_out))`. If still `(res.objective − cert)/res.objective > threshold` →
   `full = solve(start=(res.w, res.z))`; if feasible, `res = full`, path `"verified fallback"`.
6. If `res.w is None` and `cand` exists → return `cand`, status `"repair failed, candidate kept"`.

---

## 4. Phase 0: discovery (talk to the user first)

Ask these (use a structured question tool if available; offer the recommended default where one
exists). Write the answers to `integration/INTEGRATION_SPEC.md`, create it from the template at
the end of this section, and show the user the filled spec before Phase 2.

1. **Data.** Where the data lives (paths, database, files), formats, the asset identifier, the
   date range, how often problems are solved, the typical universe size `N` and holdings `K`.
2. **Risk model.** Factor model or full covariance? Number of factors `k`? Units of exposures,
   factor covariance (annual/daily, variance/vol) and specific risk? Point-in-time?
3. **Benchmark.** Source of benchmark weights; are off-benchmark names investable?
4. **Constraints.** The full mandate: cardinality, min buy-in, max position, which factor bands
   (and tolerances), alpha floor, sector/industry/country bands, turnover, restricted lists,
   must-hold names, round lots, costs, anything else. Do they vary by account/date?
5. **Their CPLEX code.** Language and location of the user's CPLEX model; can it produce a
   `cplex.Cplex` object or a `.sav`/`.lp` file per problem? Does its objective include the
   constant `bᵀΣb`? Is it big-M or perspective? CPLEX version and thread budget.
6. **Existing solutions.** Do they have historical solved problems (inputs + solutions + gaps,
   ideally pools) usable as labels?
7. **Deployment.** Latency target, throughput, and whether every portfolio must be certified
   within 1% (`certified` preset) or throughput matters most (`paper` preset).
8. **Compute.** CPU cores, GPU availability, acceptable labelling time.
9. **Splits.** Training/validation/test date ranges (default: chronological 70/15/15 by date,
   validation = the block right after training).

**Decide the integration mode** from answers 4–5 and record it:

- **Mode A**: every constraint and the objective map exactly onto `Instance` (see the mapping
  table in `INTEGRATION_GUIDE.md` §4.3). The repository's `PortfolioModel` runs on the user's
  license; the user's model is used for equivalence testing (Phase 4.4).
- **Mode B**: anything does not map (must-hold names, lots, costs in the objective, full
  covariance approximated by factors, a different objective form). The user's CPLEX model is the
  source of truth through a backend; the `Instance` is the GNN's view of the problem.

Spec template:

```markdown
# Integration spec
- Mode: A | B (reason)
- Data sources: ...            - Asset id: ...           - Dates: ...
- Universe size N: ... (range)  - K: ... (range, K/N)
- Risk model: factor k=... | full cov; units: exposures ..., Sigma_f ..., specific ...
- Constraint mapping (constraint → Instance field / row_kind / backend-only): ...
- Encoder slots: n_factor_bands=..., n_alpha=..., max_sectors=..., n_risk=...
- User CPLEX: version ..., model source (builder fn | .sav | docplex), z/w column naming ..., objective offset included: yes/no, formulation: bigm|perspective
- Stage-1 relaxation source: repo perspective relaxation | user model (perspective-strength? yes/no) — justification of bound validity
- Labels: fresh CPLEX labels | imported solutions (+ pools?) | both; reference gap ..., time limit ...
- Splits: train ..., val ..., test ...
- Preset: paper | certified | exact_large; threads: ...
- Open questions: ...
```

---

## 5. Phase 1: environment and licensed CPLEX

1. Create a virtual environment with a Python version supported by the user's CPLEX release.
   Install `numpy pandas polars torch matplotlib` (plus anything the user's data access needs).
2. Remove the Community Edition: `pip uninstall -y cplex docplex`. Install the Python API from
   the user's CPLEX Studio (IBM "Setting up the Python API" for that version; a `setup.py` /
   `pip install` under `<CPLEX_STUDIO_DIR>/cplex/python/`, or `PYTHONPATH`). Ask the user for
   the install path; do not download CPLEX yourself.
3. Verify and record in the spec:
   ```python
   import cplex; print(cplex.__file__, cplex.Cplex().get_version())
   from data.synthetic import SynthSpec, generate
   from mip.solver import MIPConfig, get_solver, model_size, solve_mip
   assert get_solver() == "cplex", "unset MIP_SOLVER"
   inst = generate(SynthSpec(n_assets=600, level="factor"), seed=0)
   assert max(model_size(inst)) > 1000                  # (1806, 1815)
   r = solve_mip(inst, MIPConfig(time_limit=120)); assert r.feasible, r.status
   ```
   `cplex.__file__` must point into the user's Studio, not `site-packages/cplex` from the wheel.
4. `python -m tests.test_core cplex` must print `ok` for every test. (On macOS, numpy may print
   spurious `divide by zero encountered in matmul` warnings from Accelerate; ignore them.)
5. Do not use `run_new_dataset.ipynb` or `experiments/run_all.py` as checks: they depend on
   `stats/style.py` / `stats/report.py`, which are not in the public repository (Section 0).
6. Optional reproduction check of the shipped model on your CPLEX (about an hour; back up
   `results/raw/` first, because the script overwrites tracked CSVs, then restore it):
   `python -m experiments.make_datasets --only test,test_n200,test_n300`, then
   `python -m experiments.exp6_pipeline --relax-pipeline --only test,test_n200,test_n300`.
   Compare `results/raw/pipeline_relaxpipe_*.csv` with Appendix A (about 96% optimal on
   `test`). Small differences across CPLEX versions are expected; report them.

---

## 6. Phase 2: the data adapter (user data → `Instance`)

Create `integration/instance_builder.py`. It is the **only** module that knows the user's
column names, files or databases.

```python
def build_instance(key: ProblemKey, source: DataSource, spec: MandateSpec) -> Instance: ...
def build_instances(keys: list[ProblemKey], ...) -> list[Instance]: ...
```

- `ProblemKey` identifies one problem (e.g. date, account, scenario). `Instance.name` must be
  unique per problem (e.g. `f"{account}-{date}-{scenario}"`); `Predictor` caches on the name
  and object identity.
- All arrays in one fixed asset order; store IDs in `meta["tickers"]`, plus `meta["date"]`,
  `meta["account"]`, `meta["source"]` and anything needed to rebuild the user's CPLEX model for
  Mode B (e.g. `meta["model_ref"]`). Never put CPLEX objects or large raw tables in `meta`
  (instances are pickled).
- Units: annualised decimal variances for `Sigma_f` and `d`; weights in decimals.
- Constraint mapping exactly as recorded in the spec; use only `row_kind ∈ {"factor", "alpha",
  "sector"}`; sector rows need finite `lo` and `hi`; restricted names get `upper = lower = 0`.
- Point-in-time: for date `t`, use only data known at `t`.

Create `integration/validate.py::validate_instance(inst, encoder_spec) -> list[str]` returning
problems (empty = OK). Check at least:

- no NaN/inf in `B, Sigma_f, d, b, lower, upper, A`; `d > 0`; `b ≥ 0`; `|Σb − 1| < 1e-9`;
  `upper > 0` or (`upper == 0` and `lower == 0`); `lower ≤ upper`; `1 ≤ K < N`;
- `Sigma_f` symmetric and `min eig ≥ −1e-10 · max eig` (otherwise `Instance.R` silently
  differs from the user's covariance; fix with an eigenvalue floor *before* building);
- `np.allclose(inst.Sigma, B @ Sigma_f @ B.T + np.diag(d), rtol=1e-10, atol=1e-14)`;
- sector rows: finite `lo`, `hi`, 0/1 coefficients;
- slot counts fit `encoder_spec` (count of `"factor"`, `"alpha"`, `"sector"` rows; `inst.k ≤
  n_risk`);
- turnover: `w_prev` present when `max_turnover` is set.

**Fidelity test** (`tests/test_integration.py::test_instance_fidelity`): for ≥ 20 real problems,
for the user's current/production portfolio (or random feasible portfolios if none),
`inst.tracking_error(w)` equals the user's risk-system tracking error within 1e-6 relative after
unit conversion, and `check(inst, w)["feasible"]` agrees with the user's compliance result. If
the user cannot provide reference numbers, compute the tracking error independently from the
raw source data (not through `Instance`) and compare.

---

## 7. Phase 3: configurable encoder slots (only if needed)

Needed when any of: `inst.k ≠ 6`, more than 6 `"factor"` rows, more than 1 `"alpha"` row, more
than 12 `"sector"` rows. Known defects of the fixed layout that this phase removes:
`encode` raises for `k ≠ 6` (`features.py:64-65`); a 7th factor band is written into the alpha
slot (`features.py:124`, `_FIRST[kind] + counts[kind]`); sector rows beyond 12 are silently
dropped (`features.py:126`); a sector row with infinite `lo`/`hi` yields inf features
(`features.py:127`); `b / upper` divides by zero for restricted names (`features.py:84`).

**Step 0, before editing anything:** generate golden fixtures with the original code:
encodings (`asset, row, edge, mask, A, lo, hi, band_scale, R, d`) for ≥ 30 synthetic instances
(`generate(SynthSpec(n_assets=n, level=l), seed=s)` for `n ∈ {50, 100}`, `l ∈ {basic, factor,
full}`, with and without a relaxation hint), and the `gnn_relax.pt` outputs `p, w` on them. Save
with `np.savez` under `tests/fixtures/` (git-ignore it if large).

**Changes** (in `neural_network/features.py`, additive):

```python
@dataclass(frozen=True)
class EncoderSpec:
    n_factor_bands: int = 6
    n_alpha: int = 1
    max_sectors: int = 12
    n_risk: int = 6
    strict: bool = False        # True: raise instead of truncating

DEFAULT_SPEC = EncoderSpec()

def slot_types(spec: EncoderSpec) -> list[str]:
    return (["budget", "cardinality"] + ["factor"] * spec.n_factor_bands + ["alpha"] * spec.n_alpha
            + ["sector"] * spec.max_sectors + ["risk"] * spec.n_risk + ["turnover"])

def encode(inst, relax=None, spec: EncoderSpec | None = None) -> dict: ...
```

- `spec=None` → `DEFAULT_SPEC` and **exactly** the current behaviour, including the
  `k != N_FACTORS` error. Keep the module constants `N_FACTORS`, `MAX_SECTORS`, `SLOT_TYPE`,
  `N_ROWS` (the MLP uses `N_ROWS`).
- With an explicit spec: compute the slot layout from `slot_types(spec)`; raise `ValueError` if
  factor rows > `n_factor_bands` or alpha rows > `n_alpha` (never overflow into another slot);
  sectors > `max_sectors` → raise if `strict`, else keep the current largest-benchmark-weight
  truncation; `inst.k > n_risk` → raise if `strict`, else encode the `n_risk` largest rotated
  factors (the existing `order` already sorts largest first); fewer rows than slots → masked
  (zero) slots as today; loss arrays use `max_bands = n_factor_bands + n_alpha + max_sectors`.
- `bench_over_upper`: `np.clip(np.divide(b, upper, out=np.where(b > 0, np.inf, 0.0),
  where=upper > 0), 0, 3)`. Identical for `upper > 0`.
- Sector rows with non-finite limits: raise `ValueError` with the row index (validation should
  have caught it).
- `N_ASSET` and `N_ROW` do not change.

In `neural_network/train.py`: add `encoder: dict = field(default_factory=dict)` to `TrainConfig`
(an empty dict means `DEFAULT_SPEC`); `EncodedSet.__init__` takes `spec` and passes it to
`encode`; `train()` builds the spec from `cfg.encoder` and passes it. Old checkpoints still load
because `TrainConfig(**blob["config"])` fills the default. `predict(model, inst, encoded)` is
unchanged (callers encode with the right spec). Add a helper
`encoder_spec(cfg) -> EncoderSpec`.

**Tests** (`tests/test_integration.py`):
- `test_default_encoder_is_unchanged`: the fixtures match `encode(inst, rel)` and
  `encode(inst, rel, EncoderSpec())` with `np.array_equal` (exact, not approximate).
- `test_gnn_relax_predictions_unchanged`: `gnn_relax.pt` reproduces the fixture `p, w` exactly.
- `test_custom_spec`: a `SynthSpec(n_factors=12, n_sectors=20, level="full")` instance encodes
  with `EncoderSpec(n_factor_bands=12, max_sectors=20, n_risk=12)`; row count =
  `len(slot_types(spec))`; the GNN runs on it; overflow cases raise.
- `test_old_checkpoints_load`: every `results/models/*.pt` loads.

---

## 8. Phase 4: the solver backend (connecting the user's CPLEX)

### 8.1 Contract

Create `integration/backend.py`. All methods return `mip.solver.SolveResult` so the
existing result handling applies.

```python
class SolverBackend(Protocol):
    name: str
    def relax(self, inst, fix_zero=(), fix_one=(), flip: tuple | None = None) -> SolveResult:
        """Continuous relaxation (z in [0,1]). w, z fractional (unrounded); bound = optimal relaxed
        value; proven_optimal = solved to optimality; infeasible = proven infeasible.
        flip=(zeros, ones) adds  sum_{zeros} z_i + sum_{ones} (1 - z_i) >= 1  before solving."""
    def solve(self, inst, config: MIPConfig, fix_zero=(), fix_one=(), start: tuple | None = None) -> SolveResult:
        """MIP. w (zeros where z=0), z rounded, objective = self.objective(inst, w), bound = best
        bound, gap, proven_optimal, feasible, infeasible, nodes, runtime (model build + solve),
        pool = [(objective, z int8)] distinct, best first, when config.pool."""
    def solve_support(self, inst, support) -> SolveResult:
        """Continuous problem with z fixed to the support (all support names held)."""
    def objective(self, inst, w) -> float:
        """The problem's own objective, full value including constants, same units as bounds."""
    def is_feasible(self, inst, w, tol: float = 1e-5) -> bool:
        """All of the problem's constraints."""
```

Runtimes must include model construction (as `PortfolioModel.build_time` does) so speed
comparisons are honest. Respect `config.threads`, `time_limit`, `mip_gap`, and set
`absmipgap = 1e-9`.

### 8.2 `RepoCplexBackend` (Mode A, and the reference for every parity test)

- `relax`: `flip is None` → `solve_relaxation(inst, "perspective", fix_zero, fix_one)`. With
  `flip`: build `PortfolioModel(inst, "perspective", relax=True)`, add the row exactly as
  `flipped_region_bound` does (`model.add_flip_row(zeros, ones)`, `hybrid/methods.py:213-215`), solve with `MIPConfig()`, return
  the `SolveResult`.
- `solve`: `solve_mip(inst, config, fix_zero=..., fix_one=..., start=start)`.
- `solve_support`: `solve_support_qp(inst, support)`.
- `objective`: `mip.formulation.objective`; `is_feasible`: `check(inst, w, tol=tol)["feasible"]`.

### 8.3 `UserCplexBackend` (Mode B)

Constructed from a user-supplied factory:

```python
@dataclass
class UserModel:
    cpx: cplex.Cplex           # a fresh model for this instance (never shared between calls)
    z_cols: list[int]          # column of z_i for asset i, in Instance asset order
    w_cols: list[int]          # column of w_i (the weight, not an auxiliary active-weight variable)

BuildFn = Callable[[Instance], UserModel]      # e.g. load inst.meta["model_ref"] as .sav, or call the user's builder
```

Model sources to support (whichever the user has): the user's Python builder; docplex (obtain
the underlying `cplex.Cplex`, e.g. docplex's `get_cplex()`, or `export_as_sav()` then load; check
the API of the installed docplex version); a `.sav`/`.lp` file written by the user's C++/Java/OPL
system, loaded with `cplex.Cplex(path)` and columns found by name. A cached base model may be
copied with `cplex.Cplex(base)` (copy constructor), then modified.

Operations on `cpx`:

- silence streams as `PortfolioModel` does; `parameters.threads`, `timelimit`,
  `mip.tolerances.mipgap`, `mip.tolerances.absmipgap = 1e-9`; if the model has quadratic
  constraints, `barrier.qcpconvergetol = 1e-9` and `mip.strategy.miqcpstrat = 1`; implement the
  same 3019 retry ladder.
- relax: `pt = cpx.problem_type`; `cpx.set_problem_type({pt.MILP: pt.LP, pt.MIQP: pt.QP,
  pt.MIQCP: pt.QCP}[cpx.get_problem_type()])`. Bound valid only if status is optimal (1).
- fix: `variables.set_upper_bounds([(z_cols[i], 0.0) ...])`, `set_lower_bounds([(z_cols[i], 1.0) ...])`.
- flip row: `linear_constraints.add(lin_expr=[[ [z_cols[i] for i in zeros] + [z_cols[i] for i in
  ones], [1.0]*len(zeros) + [-1.0]*len(ones) ]], senses="G", rhs=[1.0 - len(ones)])`.
- MIP start: `MIP_starts.add(cplex.SparsePair(ind=z_cols, val=z_start),
  MIP_starts.effort_level.solve_fixed)` when `z` covers every integer variable of the model,
  otherwise `effort_level.repair` (include `w_cols` values too).
- bound: `solution.MIP.get_best_objective()`; pool: `solution.pool.get_num()`,
  `get_values(s, z_cols)`, `get_objective_value(s)`, deduplicate by `z`, sort ascending.
- `objective` / `is_feasible`: user-provided pure Python functions (fast, no CPLEX call). If
  the user has none, implement them from the same source data and verify them against
  `cpx.solution.get_objective_value()` on solved problems.
- `solve_support`: fix every `z` (support → 1, others → 0) and solve the resulting continuous
  problem.

Stage-1 relaxation source in Mode B (record the decision in the spec):
- **User model is perspective-strength** (perspective reformulation or equivalent conic
  strengthening) → use `UserCplexBackend.relax`.
- **User model is big-M** → either help the user add the perspective reformulation (construction
  in `PortfolioModel`: `w = b z + a`, cone `a_i² ≤ s_i z_i`, objective `d_i s_i + d_i b_i²(1 −
  z_i)`), or use `RepoCplexBackend.relax` on the `Instance` **only if** the user's problem is a
  restriction of the `Instance` problem (feasible set inside, objective ≥ `Instance` objective
  everywhere, in the same units). Document why the bound is valid. Otherwise the certificate is
  unsound: tell the user, and use the `relax` of their model despite its weakness.
- The same relaxation source must be used for training labels (`relax_z`, `relax_w`) and at
  inference.

Candidate feasibility in Mode B: the QP layer enforces only the `Instance` constraints. After
`decode_sample`, if `not backend.is_feasible(inst, cand)`, re-solve that support with
`backend.solve_support`; if still infeasible, try the next-best of the 16 supports (re-run
`solve_supports` results ordered by `Instance` objective) up to `max_polish` (default 3); if
none is feasible, `cand = None`. Report polish count and time.

### 8.4 Backend tests (`tests/test_integration.py`)

- `test_repo_backend_parity`: on ≥ 20 synthetic instances (levels basic/factor/full, n 50/100),
  `RepoCplexBackend` results equal `solve_relaxation`, `solve_mip` (with fixings and starts),
  `solve_support_qp` and `flipped_region_bound` outputs exactly (same objective, same `z`).
- **Mode A** `test_user_model_equivalence`: on ≥ 20 user problems, the user's model and
  `solve_mip(inst, MIPConfig(mip_gap=1e-6, time_limit=600))` give optimal objectives equal to
  1e-5 relative (after unit conversion), and both optimal portfolios pass both feasibility
  checks.
- **Mode B** `test_user_backend_contract`, on ≥ 20 user problems:
  - `backend.objective(w_opt)` equals CPLEX's reported optimum within 1e-6 relative (catches a
    missing constant `bᵀΣb` or a scale mismatch); objective > 0 at every feasible point tested;
  - `relax().bound ≤ solve().objective + 1e-6·|objective|`;
  - flipped bound validity: `relax(flip=(zeros, ones)).bound ≤` the optimum of the MIP with the
    same flip row added as an integer constraint;
  - fixing works: a `solve` with `fix_one` returns those names held, `fix_zero` not held;
  - a MIP start from the optimal solution gives an immediate incumbent;
  - `is_feasible(w_opt)` is True; `is_feasible` rejects deliberately violated portfolios (one per
    constraint type).

---

## 9. Phase 5: labelled datasets

Create `integration/labeling.py`:

```python
def label_with(backend: SolverBackend, inst: Instance, ref: MIPConfig = REFERENCE) -> Label | None
def label_many_with(backend_factory: str, instances, ref: MIPConfig, workers: int, threads_per_worker: int) -> tuple[list, list, dict]
```

`label_with` mirrors `experiments/common.py::label_instance` (`:48-67`) exactly: MIP with
`pool=True` → `solve_support` on the optimal support, keep it if its objective ≤ MIP objective +
1e-9 → pool fallback `[(obj, z)]`, set `pool[0]` objective to `obj` → `gap` → relaxation
(`relax_z`, `relax_w`, `relax_bound`) → `Label(..., marginals=pool_marginals(pool, obj))`.
Returns `None` when infeasible. Make `ref` configurable (time limit, threads; keep `mip_gap =
1e-6`, `pool=True`). Parity test: with `RepoCplexBackend` and `REFERENCE`, identical to
`label_instance` on 10 instances (objective, `z`, `marginals`, `relax_bound`).

Parallelism: CPLEX objects cannot be pickled and module-level settings do not reach `spawn`
workers. Pass a **string factory path** (e.g. `"integration.backend:make_user_backend"`) plus
plain-data config to each worker and build the backend inside the worker. Keep
`workers × threads_per_worker ≤ cores`. Errors travel back as text, as in `_label_safe`.

Imported solutions (if the user has them): `integration/labeling.py::label_from_existing(inst,
w_opt, bound, pool_ws, relax)` as in `INTEGRATION_GUIDE.md` §5.5; require `check`/`is_feasible`
to pass; mark `proven_optimal = gap ≤ 1e-4`. Prefer re-solving with the pool on.

Create `integration/datasets.py` to build and save datasets with `save_dataset` under
`data/cache/instances/<user_prefix>_{train,val,test}.pkl`:

- chronological splits from the spec; problems of one date never straddle splits;
- per date, several constraint draws around the user's mandate (the research used 4 draws per
  date with levels basic/factor/full in proportion 0.2/0.6/0.2, `experiments/make_datasets.py:28-48`);
  vary `K` within the production K/N range, band tolerances, position limits, turnover, presence
  of `w_prev`;
- optional sub-universe sampling for large `N` (random or top-by-benchmark subsets, renormalise
  `b`, scale `K` to keep K/N; rebuild every array, not just slice), with full-size problems kept
  for validation and test;
- drop labels with `gap > 1e-4` from training (keep a count), and any label without a
  relaxation; write a JSON summary (generated, feasible, proven optimal, retries, seconds).

Optional synthetic pre-training set (strongly recommended when real training problems are
fewer than ~3,000): `data.synthetic.generate_many` with a `SynthSpec` matched to the user
(`n_factors = k`, `n_sectors`, `k_frac` range, `upper_mult`, `lower_mult`, `band`,
`sector_band`, `turnover`, sizes near the user's or the sub-universe size). Note that
`portfolio_targets` bands **every** factor; if the user bands only a subset, write a small target
generator in `integration/` that mirrors the user's mandate instead of editing
`data/synthetic.py`. Label with `RepoCplexBackend` (synthetic problems are `Instance`-exact).

---

## 10. Phase 6: training

Create `integration/train.py` (CLI). Base config = the paper's `gnn_relax`
(`experiments/train_models.py:37`):

```python
TrainConfig(model="gnn", relax_features=True, hidden=64, rounds=3, epochs=40, batch_size=32,
            lr=2e-3, weight_decay=1e-5, beta_w=1.0, constraint="none", label="marginal",
            seed=0, encoder=asdict(spec))
```

Recipe:
1. **Pre-train** on synthetic train/val (if built), then
2. **fine-tune** on user train/val: `init=` pre-trained state dict, `epochs=20, lr=5e-4` (the
   `gnn_real` recipe), and
3. if there are enough real problems, also train **from scratch** on user data; and if the
   encoder spec is the default, also fine-tune from the shipped `results/models/gnn_relax.pt`.
   (Weights are shape-compatible under any encoder spec, so a warm start from it is always
   possible; treat it as one more candidate.)
4. Select the final model by validation `bce + beta_w·mse`, then confirm on validation with the
   **full pipeline** (optimal share and median time), not just the loss.

Save to `results/models/gnn_relax_<user_prefix>.pt` (new files only) with `save_model`; write the
history CSV next to the user's outputs. Report `recall@K` per epoch. Memory: the message tensor is
`batch × rows × N × 64` floats; reduce `batch_size` or use `device="cuda"` for large `N`.
`EncodedSet` batches per universe size, which is expected.

Never select hyperparameters, thresholds or coverage on the test split.

---

## 11. Phase 7: the production pipeline

Create `integration/pipeline.py`:

```python
@dataclass
class PipelineConfig:
    preset: str = "certified"          # "paper" | "certified" | "exact_large"
    threshold: float = 0.01
    coverage: float = 0.7
    n_samples: int = 16
    temperature: float = 1.0
    seed: int = 0
    submip: MIPConfig = SUBMIP
    torch_threads: int = 1
    max_polish: int = 3                # Mode B only

class GNNRelaxPipeline:
    def __init__(self, model_path, backend: SolverBackend, cfg: PipelineConfig): ...
    def run(self, inst) -> PipelineResult: ...
```

`run` implements Section 3's step list through the backend (stage 1 `backend.relax`; stage 2
`predict(model, inst, encode(inst, hint, spec))`; stages 3–4 `decode_sample` (+ Mode B polish);
stage 5 using `backend.objective`; stages 6–7 and verification using `backend.solve` /
`backend.relax(flip=...)`). The relaxation is solved once and reused. `PipelineResult` holds
`w`, `z`, `path` (`accept`/`fix`/`fallback`/`verified fallback`/`candidate kept`), `objective`,
`certified_gap` or `certificate_bound`, per-stage seconds (`relax`, `gnn`, `qp`, `repair`,
`verify`, `total`), number of distinct supports, polish count, and the CPLEX statuses.

Also provide `run_batch(instances) -> DataFrame` and writers for weights
(`date, account, ticker, weight`) and per-instance diagnostics, to `results/custom/<user_prefix>/`
(never `results/raw/`).

**Parity test** `test_pipeline_matches_cascade_fix`: with `RepoCplexBackend`, `preset` paper and
certified, on ≥ 30 synthetic instances (n 50/100, all levels; `torch.set_num_threads(1)`, CPLEX
threads 1), `GNNRelaxPipeline.run(inst).w` equals the Section 3 `reference_pipeline(inst)` output
to 1e-9 and the paths are identical, using `results/models/gnn_relax.pt`.

---

## 12. Phase 8: evaluation and acceptance

Create `integration/evaluate.py`. On the **test** split (later dates), with a reference label
per problem (backend `solve` at gap 1e-6, or the imported optimum):

| Method | How |
|---|---|
| GNN-relax pipeline (chosen preset; also the other preset) | `GNNRelaxPipeline` |
| CPLEX, 0.01% gap | `backend.solve(inst, replace(SUBMIP, mip_gap=1e-4))`, same threads |
| CPLEX, 1% gap | `backend.solve(inst, replace(SUBMIP, mip_gap=1e-2))`, same threads |
| Top-K benchmark + QP, relaxation rounding + QP (Mode A) | `hybrid.methods.bench_topk`, `relax_round` |

Report per test set (and per universe-size bucket / constraint level): **accepted** share,
**optimal** share (`gap ≤ 1e-4` vs reference), **within 1%**, **worst gap**, mean gap,
**feasible** share (`check` and, in Mode B, `is_feasible`), **median and mean time**,
**median per-instance speed-up** vs CPLEX at 0.01%, path counts (`accept`/`fix`/`fallback`/
`verified fallback`), and full-solve share. Use `stats.metrics.evaluate(inst, label, w)` for
gap and support metrics in Mode A; in Mode B compute the gap with `backend.objective`. Write
`results/custom/<user_prefix>/report.md` with the table, the configuration, the CPLEX version
and threads, and Appendix A's Table A1 for comparison.

**Acceptance criteria** (state each as pass/fail in your final message to the user):

1. Phase 1 checks pass.
2. Encoder and checkpoint parity tests pass (exact).
3. Backend parity tests pass; Mode A equivalence or Mode B contract tests pass.
4. Pipeline parity with `cascade_fix` passes.
5. 100% of returned portfolios are feasible for the user's problem.
6. With `certified`: every portfolio within 1% of the reference (any exception is a bug in the
   certificate chain: investigate before reporting).
7. The pipeline beats `bench_topk` and `relax_round` on validation; if not, report it and stop
   to discuss with the user (label quality, distribution mismatch, encoder slots).
8. `git status` shows only: new files under `integration/`, `tests/test_integration.py`,
   `tests/fixtures/` (or git-ignored), the additive edits to `neural_network/features.py` and
   `neural_network/train.py`, new model files, and outputs under `results/custom/`. No user data
   is tracked.

Do not claim speed-ups or accuracy you have not measured. The research never tested more than
300 names; say so if the user's universe is larger.

---

## 13. Phase 9: handover

Write `integration/README.md` for the user: environment setup, how to (re)build datasets, label,
train, run the pipeline on one problem and in batch, run the tests, where outputs go, the chosen
mode/preset and why, known limitations, and how to retrain (cadence, which dates). Keep
`integration/INTEGRATION_SPEC.md` current. Summarise in your final message: what was built, test
results (with numbers), the evaluation table, open issues, and decisions the user should review.

---

## 14. Pitfalls checklist (each has bitten this code or will)

| Pitfall | Where | What to do |
|---|---|---|
| Community Edition wheel shadows the licensed CPLEX | `pip install cplex` / `requirements.txt` | Uninstall; check `cplex.__file__` |
| `MIP_SOLVER=scip` in the environment switches every solve, also in workers, to SCIP | `mip/solver.py` | Unset it; assert `get_solver() == "cplex"` (invariant 11) |
| SCIP results look worse or slower than the paper's | `mip/scip_solver.py` | Expected: SCIP is slower, its relaxation bound stops at a 1e-4 gap and its MIP gap at 1e-5; compare like with like (`experiments/compare_solvers.py`) |
| `encode` raises for `k ≠ 6`; 7th factor band overwrites alpha slot; >12 sectors dropped; inf sector limits → inf features; `b/upper` divide-by-zero | `neural_network/features.py:64,84,124,126-127` | Phase 3 |
| Negative eigenvalues of `Sigma_f` silently clipped | `mip/formulation.py:125` | Validate and repair before building |
| Missing constant `bᵀΣb` in the user's objective | User model | Offset; contract test |
| Big-M relaxation is useless as hint and bound | User model | Perspective, or justified repo relaxation |
| Relaxation used in training ≠ inference | Labels vs stage 1 | One source, recorded in spec |
| `label_instance` uses module-level `REFERENCE`; monkeypatching doesn't reach spawn workers | `experiments/common.py` | `integration/labeling.py` with explicit config |
| CPLEX objects are not picklable | multiprocessing | Build backends inside workers from a factory path |
| `Predictor` caches by name + object; `torch.set_num_threads(1)` is global | `experiments/common.py:221-257` | Unique names; set threads deliberately |
| `decode_sample` may return `w=None`; `sample_supports` may return < 16 sets | `neural_network/decode.py` | Handle `None` (pipeline goes to repair) |
| Candidates hold exactly `K` names | `top_k` / QP layer | The repair handles optima with fewer names |
| QP layer ignores Mode B extra constraints | `neural_network/qp_layer.py` | `is_feasible` + `solve_support` polish |
| Relaxation re-solved inside `cascade_fix` | `hybrid/methods.py:257` | Pass `relaxation=rel` |
| Experiments overwrite tracked CSVs | `experiments/exp*.py` → `results/raw/` (`results/raw_scip/` with `--solver scip`) | Back up or write to `results/custom/` |
| Changing `Instance`/`Label` breaks pickles | `mip/formulation.py` | Don't |
| Message-passing memory `B×R×N×64` | `neural_network/models.py:55` | Smaller batches, sub-universes, GPU |
| Speed-ups with different thread counts | timing | Same threads for pipeline and baselines |
| Tuning on test | evaluation | Tune on validation only |
| Spurious numpy matmul warnings on macOS | numpy + Accelerate | Ignore (also filtered in places) |
| `stats.style` / `stats.report` imports fail | `run_new_dataset.ipynb`, `experiments/run_all.py` | Not in the public repo; not needed. Don't use these entry points. |
| Missing `data/cache/instances/*.pkl` | git-ignored | Regenerate with `experiments.make_datasets` or build the user's own |

---

## Appendix A: research results to compare against

These come from the research write-up, which is not in the repository. Single thread; reference
= perspective branch-and-cut to a 1e-6 gap; "optimal" = gap ≤ 0.01%; speed-up = median
per-instance ratio to CPLEX at a 0.01% gap timed in the same run. Every portfolio was feasible.

**Table A1: GNN-relax pipeline (16 samples, 1% cascade, fix-70% repair, unverified) vs CPLEX.**

| Test set | Method | Accepted | Optimal | Within 1% | Worst gap | Median time | Speed-up |
|---|---|---|---|---|---|---|---|
| 50–100 assets (150, mixed levels) | GNN-relax pipeline | 31% | 96.0% | 98.0% | 76.3%* | 0.10 s | 4.1× |
| | CPLEX 0.01% gap | – | 100% | 100% | 0.00% | 0.43 s | 1.0× |
| | CPLEX 1% gap | – | 88.7% | 100% | 0.99% | 0.34 s | 1.2× |
| Nasdaq-100 (100 dates, mixed levels) | GNN-relax pipeline | 30% | 92.0% | 99.0% | 1.48% | 0.20 s | 4.0× |
| | CPLEX 0.01% gap | – | 100% | 100% | 0.00% | 0.73 s | 1.0× |
| | CPLEX 1% gap | – | 76.0% | 100% | 0.55% | 0.55 s | 1.5× |
| 200 assets (40, factor level) | GNN-relax pipeline | 85% | 62.5% | 100% | 0.42% | 36 ms | 30.6× |
| | CPLEX 0.01% gap | – | 100% | 100% | 0.00% | 1.47 s | 1.0× |
| | CPLEX 1% gap | – | 37.5% | 100% | 0.60% | 0.15 s | 8.7× |
| 300 assets (40, factor level) | GNN-relax pipeline | 100% | 72.5% | 100% | 0.26% | 54 ms | 50.3× |
| | CPLEX 0.01% gap | – | 100% | 100% | 0.00% | 2.55 s | 1.0× |
| | CPLEX 1% gap | – | 37.5% | 100% | 0.60% | 0.26 s | 11.2× |

\* One 50-asset full-level instance where the repair's fixed decisions excluded the optimum;
without it the mean gap is 0.10%. This is what verification (Table A2) prevents.

**Table A2: verification variants (50–100 assets / Nasdaq-100).**

| Variant | Optimal | Worst gap | Full solves | Median speed-up | Mean speed-up |
|---|---|---|---|---|---|
| Unverified (`paper`) | 96.0% / 92.0% | 76.3% / 1.48% | 0.7% / 0% | 4.1× / 4.0× | 5.7× / 7.9× |
| Verified, relaxation bound | 98.7% / 97.0% | 0.42% / 0.11% | 67% / 67% | 1.0× / 1.0× | 1.2× / 1.2× |
| Verified, flipped region (`certified`) | 98.7% / 95.0% | 0.42% / 0.11% | 35% / 24% | 2.9× / 3.4× | 1.4× / 1.5× |

At 200 and 300 assets all three variants returned the same portfolios; only the relaxation
bound needed full solves (2 of 40 at 200 assets).

**Ablations worth reproducing on the user's data:** reading the relaxation raised exactly optimal
network portfolios at 300 assets from 2.5% to 73% (GNN vs GNN-relax); 16 samples instead of 1
cut "no feasible candidate" from 12.8% to 5.4% and the mean candidate gap from 7.3% to 2.2%;
fixing 90% instead of 70% left 7.5% of portfolios non-optimal; at a few hundred names a 0.1%
threshold with 80% fixing gave 97.5% optimal, worst 0.034%, 5.8× faster than CPLEX. The model
was trained on 3,931 synthetic instances of 50 and 100 assets and never saw 200- or 300-asset
problems. Untested: universes above 300 names, and sector/turnover constraints above 190 names.
