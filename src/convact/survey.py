"""Matching designs for half-inclusion Horvitz–Thompson totals."""
import numpy as np

from .geometry import matching_oracle


def optimal_ht_design(values, *, complemented=False):
    """Return a signed matching and its design variances, one per variable.

    Rows of values are sites; columns are fixed finite-population variables.
    A one-dimensional input denotes one variable. Off-edge signs are independent.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("expected a nonempty finite site-by-variable matrix")
    gram = values @ values.T
    atom = matching_oracle(gram if complemented else np.maximum(gram, 0.0))

    # Each pair or unmatched site contributes one independent fair sign.
    remaining = np.ones(len(values), dtype=bool)
    variances = np.zeros(values.shape[1])
    for i, j, sign in atom:
        variances += (values[i] + sign * values[j]) ** 2
        remaining[[i, j]] = False
    variances += np.sum(values[remaining] ** 2, axis=0)
    return atom, variances
