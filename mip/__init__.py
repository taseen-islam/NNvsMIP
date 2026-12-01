"""Mixed-integer formulation of the factor-based tracking portfolio and its CPLEX solvers.

    formulation   the `Instance` data class, the objective, and the constraint checker
    cplex_solver  CPLEX models (big-M, split, perspective), branch-and-bound /
                  branch-and-cut settings, relaxations, fixed-support QPs and the
                  hooks the hybrid methods use (fixing, trust region, MIP start)
"""

from .formulation import OBJ_SCALE, Instance, check, objective, support_of
from .cplex_solver import (
    MIPConfig,
    SolveResult,
    solve_mip,
    solve_relaxation,
    solve_support_qp,
)

__all__ = [
    "OBJ_SCALE", "Instance", "check", "objective", "support_of",
    "MIPConfig", "SolveResult", "solve_mip", "solve_relaxation", "solve_support_qp",
]  # fmt: skip
