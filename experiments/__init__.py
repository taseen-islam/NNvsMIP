"""Experiment scripts. Run them from the repository root, in this order:

    python -m experiments.make_datasets      instances + CPLEX reference labels
    python -m experiments.exp0_mip_baseline  Section 3.1: formulations and tree searches
    python -m experiments.train_models       Section 3.2: MLP, GNN, constraint-aware GNNs
    python -m experiments.exp1_accuracy      Experiments 1-2: accuracy and constraint satisfaction
    python -m experiments.exp2_hybrid        Section 3.3: NN + MIP hybrids
    python -m experiments.exp3_sensitivity   Experiment 3: conditioning and perturbations
    python -m experiments.exp4_runtime       Experiment 4: run time and generalization
    python -m experiments.exp5_backtest      Experiment 5: realized portfolio performance
    python -m stats.report                   tables and figures for the paper

`python -m experiments.run_all` runs everything.
"""
