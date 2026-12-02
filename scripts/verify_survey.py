"""Enumerate the complete sampling distribution for the three-site survey example."""
import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import numpy as np

from convact.survey import optimal_ht_design


def enumerate_ht(values, atom):
    """Sum HT total errors over all compatible bit words with exact rational masses."""
    m = len(values)
    totals = values.sum(axis=0)
    estimates = []
    sample_records = []
    mass = Fraction(1, 2 ** (m - len(atom)))
    for bits in product((0, 1), repeat=m):
        signs = 2 * np.array(bits) - 1
        if any(signs[i] * signs[j] != sign for i, j, sign in atom):
            continue
        estimate = 2 * np.asarray(bits) @ values
        estimates.append(estimate)
        sample_records.append({"inclusion_bits": list(bits), "probability": str(mass),
                               "ht_totals": estimate.tolist()})
    if len(estimates) * mass != 1:
        raise ArithmeticError("sampling probabilities do not sum to one")
    means = [mass * int(x) for x in np.sum(estimates, axis=0)]
    if means != totals.tolist():
        raise ArithmeticError("HT totals are biased in the example")
    variances = [mass * int(x) for x in np.sum((estimates - totals) ** 2, axis=0)]
    if any(v.denominator != 1 for v in variances):
        raise ArithmeticError("expected integer variances for these population values")
    return [v.numerator for v in variances], sample_records


def survey_example():
    values = np.array([[2, 1], [1, 1], [-3, 0]], dtype=int)
    gram = values @ values.T
    result = {"site_by_variable": values.tolist(), "gram": gram.tolist(),
              "population_totals": values.sum(axis=0).tolist(), "designs": {}}
    for family in ("independent", "ordinary", "complemented"):
        if family == "independent":
            atom = ()
            variance = np.sum(values**2, axis=0)
        else:
            atom, variance = optimal_ht_design(values, complemented=family == "complemented")
        individual, samples = enumerate_ht(values, atom)
        weight = sum(abs(int(gram[i, j])) for i, j, sign in atom)
        if individual != variance.tolist() or sum(individual) != int(gram.trace()) - 2 * weight:
            raise ArithmeticError("enumeration disagrees with the matching variance formula")
        result["designs"][family] = {"signed_edges_one_based": [[i + 1, j + 1, sign] for i, j, sign in atom],
                                      "variances": individual, "total_variance": sum(individual),
                                      "matching_weight": weight, "sample_law": samples}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/raw/survey.json"))
    path = parser.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(survey_example(), indent=2) + "\n")
