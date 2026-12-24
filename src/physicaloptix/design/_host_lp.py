"""Host-side linear program: the only module that calls the LP solver.

Arrays cross into NumPy here and come back as NumPy; nothing in this module
is traced. The solver is HiGHS through ``scipy.optimize.linprog``.
"""

import dataclasses

import numpy as np
import scipy
from scipy.optimize import linprog

# HiGHS primal and dual feasibility tolerance. Rows are scaled to a unit
# bound, so it is a fraction of the field bound.
FEASIBILITY_TOLERANCE = 1e-10  # tol: algorithm, fraction of the scaled row bound

# HiGHS meets its tolerance on an internally scaled model, so a point it
# returns as optimal can exceed the unit rows by more than that tolerance.
ROW_TOLERANCE = 1e-8  # tol: algorithm, accepted excess over a unit row

# HiGHS treats a matrix entry of this magnitude as a model error.
_MAX_ENTRY = 1e15

SOLVER_NAME = f"HiGHS via scipy.optimize.linprog {scipy.__version__}"


@dataclasses.dataclass(frozen=True, eq=False)
class HostLP:
    """Result of one host linear program.

    Attributes:
        status: ``"optimal"`` or ``"failure"``.
        message: Termination message or failed input check.
        x: Raw solution vector, or None when the solve failed.
        dual_objective: Minimized dual objective, for diagnostics only.
    """

    status: str
    message: str
    x: np.ndarray | None = None
    dual_objective: float | None = None


def solve_box_lp(cost, rows):
    """Minimize ``cost @ x`` with ``|rows @ x| <= 1`` and ``0 <= x <= 1``.

    Args:
        cost: Cost vector, shape (m,).
        rows: Constraint rows scaled to a unit bound, shape (k, m).

    Returns:
        The solver result.
    """
    cost = np.asarray(cost, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(cost).all() or not np.isfinite(rows).all():
        return HostLP("failure", "nonfinite objective or constraint matrix")
    if max(np.max(abs(cost)), np.max(abs(rows), initial=0.0)) >= _MAX_ENTRY:
        return HostLP("failure", "model error: coefficient outside solver range")
    # Both signs of every finite row vanish at zero, and the box includes
    # zero. Status 2 cannot certify infeasibility for this formulation.
    zero_feasible = np.all(rows @ np.zeros_like(cost) == 0)
    result = linprog(
        cost,
        A_ub=np.concatenate([rows, -rows]),
        b_ub=np.ones(2 * rows.shape[0]),
        bounds=(0.0, 1.0),
        method="highs",
        options={
            "primal_feasibility_tolerance": FEASIBILITY_TOLERANCE,
            "dual_feasibility_tolerance": FEASIBILITY_TOLERANCE,
        },
    )
    message = str(result.message)
    if result.status == 2 and zero_feasible:
        return HostLP("failure", f"{message} (zero vector is feasible)")
    if result.status != 0 or "model error" in message.lower():
        return HostLP("failure", message)
    if result.x is None or not np.isfinite(result.x).all():
        return HostLP("failure", "solver returned no finite vector")
    # Each signed inequality and upper bound has right hand side one.
    dual = float(np.sum(result.ineqlin.marginals) + np.sum(result.upper.marginals))
    return HostLP("optimal", message, result.x, dual)
