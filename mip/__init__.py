"""Mixed-integer formulation of the factor-based tracking portfolio and its solvers.

    formulation   the `Instance` data class, the objective, and the constraint checker
    solver        the interface to use: solve_mip, solve_relaxation, solve_support_qp,
                  PortfolioModel, with the backend chosen by `solver=`, MIPConfig.solver,
                  $MIP_SOLVER or the default "cplex"
    base          solver-neutral parts: MIPConfig, SolveResult, the models as data
    cplex_solver  CPLEX backend (big-M, split, perspective), branch-and-bound /
                  branch-and-cut settings, relaxations, fixed-support QPs and the
                  hooks the hybrid methods use (fixing, trust region, MIP start)
    scip_solver   the same in SCIP (PySCIPOpt)
"""

from .formulation import OBJ_SCALE, Instance, check, objective, support_of
from .solver import (
    MIPConfig,
    SolveResult,
    get_solver,
    set_solver,
    solve_mip,
    solve_relaxation,
    solve_support_qp,
)

__all__ = [
    "OBJ_SCALE", "Instance", "check", "objective", "support_of",
    "MIPConfig", "SolveResult", "solve_mip", "solve_relaxation", "solve_support_qp",
    "get_solver", "set_solver",
]  # fmt: skip
