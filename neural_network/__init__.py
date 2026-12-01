"""Neural-network solvers for the tracking problem (Section 3.2 of the proposal).

    features   instance -> bipartite graph tensors
    models     MLPBaseline (feed-forward) and BipartiteGNN
    train      supervised training with optional penalty / Lagrangian constraint terms
    qp_layer   solver-free constraint layer (batched ADMM + polish)
    decode     ways to turn network outputs into a portfolio, from raw to fully constrained
"""
