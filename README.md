# Neural-Network Optimizer Alternatives to Mixed Integer Programming for Portfolio Optimization

Taseen Islam

Hunter College STAPM Masters
MATH 685 Research

The proposal is `papers/NNvsMIP_Project_Proposal.pdf`. The report that carries it out is the
LaTeX project in `papers/paper/` (`main.tex`).

## What is here

| Folder | Contents |
|---|---|
| `mip/` | The optimization problem (`formulation.py`) and its CPLEX models: big-M, split and perspective formulations, branch-and-bound and branch-and-cut, relaxations, fixed-support QPs (`cplex_solver.py`). **MIP-only baseline.** |
| `neural_network/` | Graph encoding (`features.py`), the MLP and the bipartite GNN (`models.py`), training with penalty / Lagrangian constraint terms (`train.py`), the solver-free QP constraint layer (`qp_layer.py`) and decoders (`decode.py`). **NN-only methods.** |
| `hybrid/` | Fix-and-solve, trust-region predict-and-search, MIP start, learned dive, cascade, and two non-learned heuristics (`methods.py`). **NN + MIP methods.** |
| `data/` | The Nasdaq-100 loader (existing), the synthetic instance generator (`synthetic.py`) and the real-data instance builder (`real_instances.py`). |
| `portfolio/` | Backtesting and performance measurement (existing). |
| `experiments/` | One script per experiment of the proposal. |
| `stats/` | Metrics (`metrics.py`) and the tables and figures of the report (`report.py`). |
| `results/raw/` | One CSV per experiment, one row per instance and method. |
| `results/models/` | Trained networks. |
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

## Running it

```bash
pip install -r requirements.txt
python -m tests.test_core            # about a minute
python -m experiments.run_all        # everything, about three hours on an Apple M4
python -m stats.report               # papers/paper/tables, figures, numbers.json
python papers/check_latex.py         # structural checks of the LaTeX source
python papers/make_overleaf_zip.py    # papers/NNvsMIP_Project_Report_overleaf.zip
```

Each experiment can be run on its own (`python -m experiments.exp1_accuracy`), and each has
options to make it smaller (`--limit`, `--per-set`, `--scale`).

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
