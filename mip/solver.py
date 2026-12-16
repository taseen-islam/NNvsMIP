"""The MIP solver layer: one interface, two backends (CPLEX and SCIP).

Import solver functions from here, not from a backend module:

    from mip.solver import MIPConfig, solve_mip, solve_relaxation, solve_support_qp

Which backend runs, first match wins:

    1. the `solver=` argument of a function below          solve_mip(inst, cfg, solver="scip")
    2. `MIPConfig.solver`                                    MIPConfig(solver="scip")
    3. the MIP_SOLVER environment variable                   MIP_SOLVER=scip python -m ...
    4. "cplex"

The experiment scripts take `--solver {cplex,scip}`, which calls `set_solver`;
that sets MIP_SOLVER, so worker processes and subprocesses inherit the choice.

Continuous relaxations can use a different solver: Clarabel, a free interior-point
conic solver (`clarabel_relax.py`). First match wins: the `relax_solver=` argument of
`solve_relaxation`, `MIPConfig.relax_solver`, $RELAX_SOLVER (`--relax-solver`), and
otherwise the MIP solver. MIP solves, support QPs and models built with
`PortfolioModel` always use the MIP solver.
Backends are imported on first use: CPLEX runs need no PySCIPOpt and SCIP runs
need no CPLEX.
"""

from __future__ import annotations

import importlib
import os

from .base import (  # noqa: F401  (re-exported)
    ALGORITHMS,
    DEFAULT_SOLVER,
    FORMULATIONS,
    RELAX_SOLVER_ENV,
    RELAX_SOLVERS,
    REFERENCE,
    SOLVER_ENV,
    SOLVERS,
    CommunityEditionLimit,
    MIPConfig,
    ModelBase,
    SolveResult,
    SolverError,
    get_relax_solver,
    get_solver,
    model_size,
)
from .formulation import Instance


def set_solver(name: str | None) -> str:
    """Make `name` the default backend of this process and of every process it
    starts (by setting MIP_SOLVER). None keeps the current choice. Returns the
    backend now in use."""
    name = get_solver(name)
    os.environ[SOLVER_ENV] = name
    return name


def set_relax_solver(name: str | None) -> str | None:
    """Make `name` ("clarabel", or None/"none" for the MIP solver) the relaxation solver of
    this process and of every process it starts. Returns it."""
    name = get_relax_solver(name or "none")
    os.environ[RELAX_SOLVER_ENV] = name or "none"
    return name


def backend(solver: str | None = None):
    """The backend module (`mip.cplex_solver` or `mip.scip_solver`)."""
    name = get_solver(solver)
    try:
        return importlib.import_module(f"mip.{name}_solver")
    except ImportError as err:
        package = {"cplex": "cplex", "scip": "pyscipopt"}[name]
        raise ImportError(f"the {name!r} MIP solver needs the {package!r} package: pip install {package}") from err


def _pick(solver: str | None, config: MIPConfig | None = None) -> str:
    return get_solver(solver or (config.solver if config is not None else None))


def solve_mip(
    inst: Instance,
    config: MIPConfig = MIPConfig(),
    fix_zero=(),
    fix_one=(),
    trust_region: tuple | None = None,
    start: tuple | None = None,
    solver: str | None = None,
) -> SolveResult:
    """Solve an instance.

    fix_zero, fix_one  inclusion variables fixed in advance (neural diving)
    trust_region       (zero_idx, one_idx, delta) predict-and-search neighbourhood
    start              (w, z) passed as a MIP start
    solver             "cplex" or "scip" (default: config.solver, then $MIP_SOLVER, then "cplex")
    """
    return backend(_pick(solver, config)).solve_mip(inst, config, fix_zero, fix_one, trust_region, start)


def solve_relaxation(inst: Instance, formulation: str = "perspective", fix_zero=(), fix_one=(),
                     config: MIPConfig = MIPConfig(), solver: str | None = None,
                     relax_solver: str | None = None) -> SolveResult:  # fmt: skip
    """Continuous relaxation (z in [0, 1]). `bound` is a valid lower bound on
    the optimal value; `z` and `w` are the fractional solution.

    relax_solver  "clarabel" to solve it with Clarabel (default: config.relax_solver,
                  then $RELAX_SOLVER, then the MIP solver chosen by `solver`)
    """
    if get_relax_solver(relax_solver or config.relax_solver) == "clarabel":
        try:
            from . import clarabel_relax
        except ImportError as err:  # pragma: no cover
            raise ImportError("relax_solver='clarabel' needs the 'clarabel' package: pip install clarabel") from err
        return clarabel_relax.solve_relaxation(inst, formulation, fix_zero, fix_one, config)
    return backend(_pick(solver, config)).solve_relaxation(inst, formulation, fix_zero, fix_one, config)


def solve_support_qp(inst: Instance, support, threads: int = 1, solver: str | None = None) -> SolveResult:
    """Best weights when the set of names held is fixed (a convex QP).
    `support` is a boolean mask or an index list."""
    return backend(_pick(solver)).solve_support_qp(inst, support, threads)


def PortfolioModel(inst: Instance, formulation: str = "perspective", relax: bool = False,  # noqa: N802
                   solver: str | None = None) -> ModelBase:  # fmt: skip
    """A model of one instance in the chosen backend; see `base.ModelBase` for
    what it offers (fix, add_trust_region, add_flip_row, add_row, add_start, solve)."""
    return backend(_pick(solver)).PortfolioModel(inst, formulation, relax)


def solver_errors() -> tuple:
    """Exception types a solve can raise, for `except` clauses that must not
    stop a long run (SolverError, plus CPLEX's own errors when CPLEX is installed)."""
    errors = [SolverError]
    try:
        import cplex

        errors.append(cplex.exceptions.CplexError)
    except ImportError:
        pass
    return tuple(errors)
