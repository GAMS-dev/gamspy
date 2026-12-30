from __future__ import annotations

from dataclasses import dataclass

from gamspy.exceptions import ValidationError

# LastCuts is currently the only cut-selection strategy. If others are added
# later (e.g. a dominance-based one), factor out a shared base or Protocol at
# that point. Note that a dominance strategy's size parameter counts cuts per
# trial point, not iterations, so it would not share this class's field.


@dataclass(frozen=True)
class LastCuts:
    """Keep optimality cuts from the most recent iterations during training.

    Each SDDP iteration adds up to ``n_trials`` optimality cuts per stage
    transition. At the end of an iteration, ``LastCuts`` keeps the optimality
    cuts from the most recent ``keep_iter`` completed iterations.
    Feasibility cuts stay active throughout training.

    SDDP deactivates older optimality cuts during training and reactivates
    them at the end so the trained policy uses the full cut pool.

    Parameters
    ----------
    keep_iter : int
        How many completed iterations' optimality cuts to keep active.

    Notes
    -----
    Keeping only recent cuts is one of the cut-selection strategies studied by
    de Matos, Philpott and Finardi, *Improving the performance of Stochastic
    Dual Dynamic Programming*, Journal of Computational and Applied Mathematics
    290:196-208 (2015).

    Deactivating older optimality cuts can reduce the lower bound during
    training. SDDP checks convergence against the full cut pool.

    """

    keep_iter: int

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if isinstance(self.keep_iter, bool) or not isinstance(self.keep_iter, int):
            raise ValidationError("LastCuts keep_iter must be an int")
        if self.keep_iter < 1:
            raise ValidationError("LastCuts keep_iter must be >= 1.")
