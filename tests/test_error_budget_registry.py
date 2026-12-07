"""Static Bonferroni allocations for the stochastic decisions of this library.

Every test that accepts or rejects on a random draw takes its level from
``register``, which looks the decision up in ``ALLOCATIONS``. The families sum
to at most ``TOTAL_LEVEL``, and the source check below fails when a test
registers a name the table does not hold or a table row has no test.
"""

import ast
from dataclasses import dataclass
from math import fsum
from pathlib import Path

import pytest

TOTAL_LEVEL = 1e-3


@dataclass(frozen=True)
class Decision:
    """An individual decision and its total allocation across all tails."""

    name: str
    tails: int
    level: float

    @property
    def tail_level(self):
        """Level of one tail."""
        return self.level / self.tails


@dataclass(frozen=True)
class Allocation:
    """A static family with a level shared equally among its named decisions."""

    names: tuple[str, ...]
    tails: int
    level: float


ALLOCATIONS = {
    "field draw mean": Allocation(("field draw mean",), 2, 1e-4),
    "field draw variance": Allocation(("field draw variance",), 2, 1e-4),
    "field factor mean": Allocation(("field factor mean",), 2, 1e-4),
    "field factor variance": Allocation(("field factor variance",), 2, 1e-4),
    "speckle autocorrelation": Allocation(("speckle autocorrelation",), 2, 1e-4),
    "mixed saddlepoint frequency": Allocation(
        ("mixed saddlepoint frequency",), 2, 1e-4
    ),
}
UNSPENT_LEVEL = TOTAL_LEVEL - fsum(row.level for row in ALLOCATIONS.values())


def register(name, *, tails, level):
    """Look up a decision without changing the budget during collection.

    Args:
        name: Decision name held by ``ALLOCATIONS``.
        tails: Number of tails the test uses.
        level: Total level the test spends on the decision.

    Returns:
        The registered decision.

    Raises:
        ValueError: The name is unknown or the request differs from the table.
    """
    for row in ALLOCATIONS.values():
        if name in row.names:
            if tails != row.tails or level != row.level / len(row.names):
                raise ValueError(f"mismatched stochastic allocation for {name}")
            return Decision(name, tails, level)
    raise ValueError(f"unknown stochastic decision {name}")


def test_stochastic_error_budget():
    """The allocations are distinct and sum to at most the library budget."""
    names = [name for row in ALLOCATIONS.values() for name in row.names]
    assert len(names) == len(set(names))
    assert all(row.tails > 0 and row.level > 0 for row in ALLOCATIONS.values())
    assert fsum(row.level for row in ALLOCATIONS.values()) <= TOTAL_LEVEL


def test_register_validates_each_request():
    """A misspelled name or a changed budget must fail."""
    name, level = "field factor mean", 1e-4
    assert register(name, tails=2, level=level).tail_level == level / 2
    with pytest.raises(ValueError, match="unknown"):
        register("field factor unknown", tails=2, level=level)
    with pytest.raises(ValueError, match="mismatched"):
        register(name, tails=1, level=level)
    with pytest.raises(ValueError, match="mismatched"):
        register(name, tails=2, level=2 * level)


def _is_register(func):
    return (isinstance(func, ast.Name) and func.id == "register") or (
        isinstance(func, ast.Attribute) and func.attr == "register"
    )


def test_registry_matches_test_sources():
    """Check that each table row is registered exactly once in the tests."""
    used = []
    registry = Path(__file__)
    for path in registry.parent.rglob("*.py"):
        if path == registry:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and _is_register(node.func)):
                continue
            arg = (
                node.args[0]
                if node.args
                else next(kw.value for kw in node.keywords if kw.arg == "name")
            )
            assert isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            used.append(arg.value)
    names = [name for row in ALLOCATIONS.values() for name in row.names]
    assert sorted(used) == sorted(names)
