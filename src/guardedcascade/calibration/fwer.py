"""Family-wise error rate (FWER) control for Learn-then-Test.

Each procedure returns a boolean mask of rejected nulls. With probability at least ``1 - δ``,
*no* true null is rejected, so every rejected configuration simultaneously has risk ≤ α.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

BoolArray = npt.NDArray[np.bool_]


def bonferroni(p: npt.ArrayLike, delta: float) -> BoolArray:
    """Reject ``H_j`` iff ``p_j ≤ δ / m``. Valid under arbitrary dependence."""
    pv = np.asarray(p, dtype=np.float64)
    if pv.size == 0:
        return np.zeros(0, dtype=bool)
    return np.asarray(pv <= delta / pv.size, dtype=bool)


def fixed_sequence(p: npt.ArrayLike, delta: float, order: npt.ArrayLike) -> BoolArray:
    """Test nulls in a pre-specified ``order`` at level δ each, stopping at the first failure.

    Valid under arbitrary dependence **provided the order does not depend on the data used
    to compute the p-values** (it may come from a disjoint split, or be fixed a priori).
    """
    pv = np.asarray(p, dtype=np.float64)
    idx = np.asarray(order, dtype=np.int64)
    rejected = np.zeros(pv.size, dtype=bool)
    for j in idx:
        if pv[j] <= delta:
            rejected[j] = True
        else:
            break
    return rejected
