from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from typing import TextIO

    from gamspy._algebra.expression import Expression
    from gamspy._multi_objective import _ResolvedObjective
    from gamspy._symbols import Parameter, Variable

import gamspy as gp
from gamspy._options import FreezeOptions
from gamspy.exceptions import GamspyException

logger = logging.getLogger("MULTI-OBJECTIVE")

# Sensible default across LP/NLP/MIP-family problems
DEFAULT_ACCEPTED_MODEL_STATUSES = {
    gp.ModelStatus.OptimalGlobal,
    gp.ModelStatus.OptimalLocal,
    gp.ModelStatus.Integer,
}


def level_of(var: Variable) -> float:
    """Reads a scalar Variable's solved level, right after a successful solve."""
    records = var.records
    assert records is not None, (
        f"Expected records for {var.name!r} after a successful solve."
    )
    return float(records["level"].iloc[0])


def sense_sign(obj: _ResolvedObjective) -> int:
    """+1 for a MAX-sense objective, -1 for MIN."""
    return 1 if obj.sense == gp.Sense.MAX else -1


def weighted_sum_expr(
    weights: Sequence[Parameter] | Sequence[float],
    terms: Sequence[Variable] | Sequence[Expression],
) -> Expression:
    """`weights[0]*terms[0] + weights[1]*terms[1] + ...`, built via `+=`."""
    expr = weights[0] * terms[0]
    for w, t in zip(weights[1:], terms[1:]):
        expr += w * t
    return expr


def _normalize_fallback_solvers(
    fallback_solver: str | list[str] | dict[str, dict | str | Path | None] | None,
) -> list[tuple[str, dict | str | Path | None]]:
    """Returns `(solver, solver_options)` pairs. Only the dict form gives
    fallback solvers options; otherwise they run with their defaults."""
    if fallback_solver is None:
        return []
    if isinstance(fallback_solver, dict):
        return list(fallback_solver.items())
    if isinstance(fallback_solver, str):
        fallback_solver = [s.strip() for s in fallback_solver.split(",") if s.strip()]
    return [(solver, None) for solver in fallback_solver]


def solve_with_fallback(
    model: gp.Model,
    solver: str | None,
    solver_options: dict | str | Path | None,
    fallback_solver: str | list[str] | dict[str, dict | str | Path | None] | None,
    on_failure: Literal["skip", "raise"],
    context: str,
    accepted_statuses: set[gp.ModelStatus] | None = None,
    debug: int = 0,
    output: TextIO | None = None,
    hint: str | None = None,
) -> bool:
    """
    Solve a frozen `model`, retrying with each solver in `fallback_solver` (in
    order) if the initial solve does not reach an accepted status. Returns
    True/False when `on_failure="skip"`; raises `GamspyException` on
    `on_failure="raise"` if no solver succeeds. A skipped failure is not
    logged here: the caller knows whether it is expected and logs it.

    `accepted_statuses` defaults to `DEFAULT_ACCEPTED_MODEL_STATUSES`; pass an
    explicit set for algorithms restricted to (or expecting different
    statuses for) a specific problem type.

    `output` is forwarded to `model.solve()` as-is.

    `hint`, if given, is appended to the raised `GamspyException` on
    `on_failure="raise"`
    """
    if accepted_statuses is None:
        accepted_statuses = DEFAULT_ACCEPTED_MODEL_STATUSES

    freeze_options = FreezeOptions(debug=True) if debug >= 2 else None

    def _accepted() -> bool:
        return (
            model.solve_status == gp.SolveStatus.NormalCompletion
            and model.status in accepted_statuses
        )

    model.solve(
        solver=solver,
        solver_options=solver_options,
        output=output,
        freeze_options=freeze_options,
    )
    if _accepted():
        return True

    for fallback, fallback_options in _normalize_fallback_solvers(fallback_solver):
        logger.warning(
            f"Unexpected solver status ({model.solve_status}) and/or model "
            f"status ({model.status}) for {context}. Retrying with fallback "
            f"solver {fallback!r}."
        )
        model.solve(
            solver=fallback,
            solver_options=fallback_options,
            output=output,
            freeze_options=freeze_options,
        )
        if _accepted():
            logger.debug(f"Fallback solver {fallback!r} succeeded for {context}.")
            return True

    if on_failure == "raise":
        message = (
            f"No solver succeeded for {context} "
            f"(solve_status={model.solve_status}, model_status={model.status})."
        )
        if hint:
            message += f" Hint: {hint}"
        raise GamspyException(message)

    return False
