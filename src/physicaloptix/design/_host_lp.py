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

SOLVER_NAME = f"HiGHS via scipy.optimize.linprog {scipy.__version__}"


@dataclasses.dataclass(frozen=True)
class HostLP:
    """Result of one host linear program.

    Attributes:
        status: ``"optimal"``, ``"infeasible"`` or ``"failure"``.
        message: The solver's termination message.
        x: Solution vector, or None unless optimal.
        objective: Minimized objective at ``x``, or NaN.
        duality_gap: Absolute primal minus dual objective, or NaN.
        row_excess: Largest ``|rows @ x|`` minus one, or NaN.
    """

    status: str
    message: str
    x: np.ndarray | None
    objective: float
    duality_gap: float
    row_excess: float


def solve_box_lp(cost, rows):
    """Minimize ``cost @ x`` with ``|rows @ x| <= 1`` and ``0 <= x <= 1``.

    Args:
        cost: Cost vector, shape (m,).
        rows: Constraint rows scaled to a unit bound, shape (k, m).

    Returns:
        The solver result.
    """
    cost = np.asarray(cost)
    rows = np.asarray(rows)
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
    if result.status == 0:
        dual = float(np.sum(result.ineqlin.marginals) + np.sum(result.upper.marginals))
        return HostLP(
            status="optimal",
            message=str(result.message),
            x=np.clip(result.x, 0.0, 1.0),
            objective=float(result.fun),
            duality_gap=abs(float(result.fun) - dual),
            row_excess=float(np.max(np.abs(rows @ result.x)) - 1.0),
        )
    status = "infeasible" if result.status == 2 else "failure"
    nan = float("nan")
    return HostLP(status, str(result.message), None, nan, nan, nan)
