"""Signed matching vertices, an exact dyadic-weight blossom oracle, and sampling."""
from itertools import combinations
import numpy as np
import networkx as nx


def matching_oracle(G):
    """Minimize <G,S_M>. Edges are (left, right, correlation sign).

    NetworkX's primal-dual implementation performs integer arithmetic on
    weights. Scaling each binary64 magnitude by a common power of two
    preserves every matching-weight comparison exactly.
    """
    G = np.asarray(G, dtype=float)
    if G.ndim != 2 or G.shape[0] != G.shape[1] or not np.isfinite(G).all():
        raise ValueError("G must be finite and square")
    if not np.allclose(G, G.T, atol=1e-12, rtol=1e-12):
        raise ValueError("G must be symmetric")
    m = len(G)
    edges = []
    for i, j in combinations(range(m), 2):
        # Preserve an exactly symmetric floating element without overflow.
        g = float(G[i, j]) if G[i,j] == G[j,i] else float(G[i,j]/2 + G[j,i]/2)
        if g != 0.0:
            num, den = abs(g).as_integer_ratio()
            edges.append((i, j, num, den, -1 if g > 0 else 1))
    if not edges:
        return ()
    scale = max(e[3] for e in edges)
    graph = nx.Graph()
    graph.add_nodes_from(range(m))
    for i, j, num, den, sign in edges:
        graph.add_edge(i, j, weight=num*(scale//den), sign=sign)
    pairs = nx.max_weight_matching(graph, maxcardinality=False)
    return tuple(sorted((min(i,j), max(i,j), graph[i][j]["sign"]) for i,j in pairs))


def _validate_matching(m, atom):
    seen = set()
    for i,j,sig in atom:
        if not (0 <= i < j < m and sig in (-1,1)) or i in seen or j in seen:
            raise ValueError("invalid signed matching")
        seen.update((i,j))


def matching_matrix(m, atom):
    """Construct the balanced sign second moment of one signed matching."""
    _validate_matching(m, atom)
    out = np.eye(m)
    for i, j, sigma in atom:
        out[i,j] = out[j,i] = sigma
    return out


def _probabilities(weights, n):
    p = np.asarray(weights, dtype=float)
    if p.shape != (n,) or n < 1 or not np.isfinite(p).all() or np.min(p) < 0:
        raise ValueError("invalid mixture weights")
    if not np.isclose(p.sum(), 1., atol=2e-10, rtol=0):
        raise ValueError("weights do not sum to one")
    return p/p.sum()


def mixture_matrix(m, atoms, weights):
    weights = _probabilities(weights, len(atoms))
    S = np.eye(m)
    for atom, weight in zip(atoms,weights):
        _validate_matching(m, atom)
        for i,j,sigma in atom:
            S[i,j] += weight*sigma
            S[j,i] += weight*sigma
    return S


def sample_matching(m, atom, rng):
    """Sample one simultaneous sign per channel from a conditional vertex."""
    _validate_matching(m, atom)
    signs = 2*rng.integers(0,2,size=m,dtype=np.int8)-1
    for i,j,sigma in atom:
        signs[j] = sigma*signs[i]
    return signs


def sample_mixture(m, atoms, weights, rng):
    weights = _probabilities(weights, len(atoms))
    return sample_matching(m, atoms[rng.choice(len(atoms),p=weights)], rng)


def compress_mixture(m, atoms, weights, tol=1e-12):
    """Remove affine dependence without changing the second moment (up to roundoff).

    Exposed as a small, optional postprocessor. Its dense SVD costs are
    separate from the scalable pricing iterations.
    """
    weights = _probabilities(weights,len(atoms))
    keep = weights > 0
    weights = weights[keep].copy()
    atoms = [a for a,k in zip(atoms,keep) if k]
    ii,jj = np.triu_indices(m,1)
    while len(atoms)>1:
        columns = np.array([matching_matrix(m,a)[ii,jj] for a in atoms]).T
        matrix = np.vstack((np.ones(len(atoms)),columns))
        # Economy SVD for tall input; wide matrices require the last full row of V^T.
        _, sv, vh = np.linalg.svd(matrix,full_matrices=matrix.shape[1]>matrix.shape[0])
        rank = np.count_nonzero(sv > tol*max(1., sv[0]))
        if rank == len(atoms):
            break
        dep = vh[-1]
        positive = np.flatnonzero(dep > tol)
        drop = positive[np.argmin(weights[positive]/dep[positive])]
        weights -= (weights[drop]/dep[drop])*dep
        weights[drop] = 0
        if np.min(weights) < -1e-10:
            raise ArithmeticError("nullspace elimination lost feasibility")
        keep = weights > 0
        weights = weights[keep]
        atoms = [a for a,k in zip(atoms,keep) if k]
    return tuple(atoms), weights/weights.sum()
