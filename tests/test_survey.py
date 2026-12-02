from itertools import product

import numpy as np
import pytest

from convact.geometry import matching_matrix
from convact.references import dpp_pmf, signed_matchings
from convact.survey import optimal_ht_design


@pytest.mark.parametrize("complemented,pair,expected", [
    (False, ((0, 1, -1),), [10, 0]), (True, ((0, 2, 1),), [2, 2])
])
def test_three_site_corollary_by_inclusion_law(complemented, pair, expected):
    values = np.array([[2, 1], [1, 1], [-3, 0]])
    atom, variances = optimal_ht_design(values, complemented=complemented)
    assert atom == pair
    np.testing.assert_array_equal(variances, expected)
    # Construct a single real balanced marginal kernel, then enumerate probabilities.
    kernel = np.eye(3) / 2
    i, j, sign = pair[0]
    kernel[i, j] = kernel[j, i] = 0.5
    flips = np.ones(3)
    flips[j] = -sign
    signs, pmf = dpp_pmf(kernel, flips)
    indicators = (1 + signs) / 2
    np.testing.assert_allclose(pmf @ indicators, 0.5)
    estimates = 2 * indicators @ values
    np.testing.assert_allclose(pmf @ estimates, values.sum(0), atol=1e-14)
    np.testing.assert_allclose(pmf @ (estimates - values.sum(0))**2, expected)
    np.testing.assert_allclose(values.T @ matching_matrix(3, atom) @ values,
                               (estimates - values.sum(0)).T @ (pmf[:, None] * (estimates - values.sum(0))))


@pytest.mark.parametrize("m,r", [(1, 1), (3, 2), (4, 3), (5, 2)])
def test_total_variance_by_all_matching_atoms(m, r):
    rng = np.random.default_rng(360 + m)
    for values in [np.zeros((m, r)), rng.integers(-4, 5, size=(m, r))]:
        gram = values @ values.T
        for complemented in (False, True):
            atom, variances = optimal_ht_design(values, complemented=complemented)
            eligible = [a for a in signed_matchings(m)
                        if complemented or all(sign == -1 for _, _, sign in a)]
            scores = [np.sum(gram * matching_matrix(m, a)) for a in eligible]
            assert variances.sum() == min(scores)
            assert len(atom) <= m // 2
            edge_weight = sum(abs(gram[i, j]) for i, j, _ in atom)
            assert variances.sum() == gram.trace() - 2 * edge_weight


def test_fixed_size_and_zero_weight_edges():
    # With two sites, fixed size one requires exactly one selected, giving variance 4.
    values = np.array([1, -1])
    assert optimal_ht_design(values)[1].item() == 2
    assert optimal_ht_design(values, complemented=True)[1].item() == 0
    np.testing.assert_array_equal(2 * np.asarray([[1, 0], [0, 1]]) @ values, [2, -2])
    # Orthogonal site profiles have zero edge weight. Leaving them unmatched is optimal.
    assert optimal_ht_design(np.eye(2))[0] == ()


@pytest.mark.parametrize("complex_kernel", [False, True])
def test_ht_identity_for_dense_kernels_and_their_mixtures(complex_kernel):
    rng = np.random.default_rng(74127)
    u = np.array([[0., .4, -.2, .1], [.4, 0., .19, -.15],
                  [-.2, .19, 0., .3], [.1, -.15, .3, 0.]])
    if complex_kernel:
        u = u.astype(complex)
        u[0, 1] *= 1j
        u[1, 0] = u[0, 1].conjugate()
    kernel = (np.eye(4) + u) / 2
    second_kernel = (np.eye(4) - 0.6 * u) / 2
    values = rng.normal(size=(4, 3))
    for flips in product((-1, 1), repeat=4):
        signs, pmf = dpp_pmf(kernel, flips)
        _, other_pmf = dpp_pmf(second_kernel, flips)
        estimates = (1 + signs) @ values
        complemented = len(set(flips)) > 1
        optimal_sum = optimal_ht_design(values, complemented=complemented)[1].sum()
        for law in (pmf, 0.25 * pmf + 0.75 * other_pmf):
            variances = law @ (estimates - values.sum(0))**2
            observed_s = signs.T @ (law[:, None] * signs)
            np.testing.assert_allclose(variances, np.diag(values.T @ observed_s @ values))
            assert variances.sum() >= optimal_sum - 1.e-12
