"""Conditional-gradient design over signed-matching or complementary-pattern mixtures."""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigvalsh

from .geometry import compress_mixture, matching_matrix, matching_oracle, sample_matching


@lru_cache(maxsize=12)
def _patterns(m):
    if m > 16:
        raise ValueError("Exact cut pricing is restricted to m <= 16")
    words=np.arange(1 << (m-1),dtype=np.uint32)[:,None]
    shifts=np.arange(m-2,-1,-1,dtype=int)
    table=np.ones((len(words),m),dtype=float)
    table[:,1:]=2*((words >> shifts)&1).astype(float)-1
    return table


def _atom_matrix(m, atom, family):
    if family == "matching":
        return matching_matrix(m, atom)
    return np.outer(atom, atom)


def _price(G, family):
    if family == "matching":
        return matching_oracle(G)
    patterns = _patterns(len(G))
    values = np.einsum("ij,ij->i", patterns @ G, patterns)
    return tuple(patterns[np.argmin(values)].astype(int))


def _initial_stage(m, family):
    if family == "matching":
        return {(): 1.0}
    # Orthogonal Sylvester rows furnish exact identity without storing all patterns.
    k = 1 << (m-1).bit_length()
    design = {}
    for r in range(k):
        a = tuple(1 if (r & c).bit_count() % 2 == 0 else -1 for c in range(m))
        design[a] = design.get(a, 0.0) + 1.0/k
    return design


def _matrix_data(H, F, P, beta):
    H, F, P = (np.asarray(x, dtype=float) for x in (H,F,P))
    if H.ndim != 3 or H.shape != F.shape or min(H.shape) < 1 or H.shape[1:] != P.shape or P.shape[0]!=P.shape[1]:
        raise ValueError("Require H,F of shape (h,m,m) and P of shape (m,m)")
    if not np.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    for item in (H,F,P):
        if not np.all(np.isfinite(item)) or not np.allclose(item,np.swapaxes(item,-1,-2),atol=1e-10,rtol=1e-10):
            raise ValueError("Matrices must be finite and symmetric")
    # The caller may supply rank-deficient per-stage information Gramians.
    if min(np.linalg.eigvalsh(F).ravel()) < -1e-9 * max(1.0, np.abs(F).max()):
        raise ValueError("F must be positive semidefinite at every stage")
    np.linalg.cholesky(P)
    return H,F,P


def objective_gradient(H, F, P, beta, S):
    """Return objective and full symmetric matrix gradients, using a trace inner product."""
    H,F,P,S = (np.asarray(item,dtype=float) for item in (H,F,P,S))
    info = P + np.sum(F*S,axis=0)
    factor = cho_factor(info,lower=True,check_finite=False)
    logdet = 2*np.sum(np.log(np.diag(factor[0])))
    grad = H if beta == 0 else H-beta*F*cho_solve(factor,np.eye(len(P)),check_finite=False)
    return float(np.sum(H*S)-beta*logdet), grad


def _line_search(cost_direction, info, delta, beta, limit):
    """Minimize along the feasible ray and return step and objective difference."""
    if limit <= 0:
        return 0.0, 0.0
    if beta == 0:
        t = limit if cost_direction < 0 else 0.0
        return t,t*cost_direction
    # Generalized eigenvalues diagonalize log det(M+tD)-log det(M).
    ev = eigvalsh(delta, info, check_finite=False)
    def slope(t):
        return cost_direction - beta*np.sum(ev/(1+t*ev))
    if slope(0.0) >= 0:
        return 0.0,0.0
    if slope(limit) <= 0:
        t = limit
    else:
        left,right = 0.0,limit
        for _ in range(32):
            mid=(left+right)*0.5
            if slope(mid)<0:
                left=mid
            else:
                right=mid
        t=(left+right)*0.5
    value = t*cost_direction - beta*np.log1p(t*ev).sum()
    return float(t),float(value)


@dataclass
class DesignResult:
    S: np.ndarray
    atoms: tuple
    weights: tuple
    family: str
    objective: float
    gap: float
    iterations: int
    oracle_calls: int
    oracle_seconds: float
    elapsed_s: float
    status: str
    history: tuple

    def sample(self, stage, rng):
        """Draw a column, then a balanced sign vector from its complete law."""
        atoms,weights=self.atoms[stage],self.weights[stage]
        index=0 if len(atoms)==1 else rng.choice(len(atoms),p=weights)
        atom=atoms[index]
        if self.family=="matching":
            return sample_matching(self.S.shape[-1],atom,rng)
        return np.asarray(atom,dtype=int)*(1 if rng.random()<.5 else -1)


def shift_warm(result):
    """Shift one stage into the past, retaining the previous terminal mixture."""
    return [(result.atoms[min(t+1,len(result.atoms)-1)],
             result.weights[min(t+1,len(result.weights)-1)]) for t in range(len(result.atoms))]


def _simplex(atoms,weights):
    w=np.asarray(weights,dtype=float)
    if len(atoms)!=len(w) or len(w)==0 or not np.isfinite(w).all() or min(w)<0 or abs(w.sum()-1)>1e-9:
        raise ValueError("Invalid warm-start simplex")
    out={}
    for a,x in zip(atoms,w/w.sum(),strict=True):
        if x>0:
            out[a]=out.get(a,0.0)+x
    return out


def optimize(H,F,P,beta,*,max_iter=12,tol=1e-6,warm=None,family="matching",compress=False):
    """Profile a product of stagewise mixtures with signed matching or exact cut pricing.

    H and F include amplitude outer products; P includes prior and nominal
    information. The stopping gap is absolute in the units of this objective.
    Budget termination returns a feasible plan and a fresh final pricing gap.
    """
    start=perf_counter()
    H,F,P=_matrix_data(H,F,P,beta)
    h,m,_=H.shape
    if family not in ("matching","cut") or max_iter<0 or not np.isfinite(tol) or tol<0:
        raise ValueError("Invalid design family, iteration budget, or tolerance")
    if warm is not None and len(warm)!=h:
        raise ValueError("Warm start must supply a simplex per stage")
    mixtures=([_initial_stage(m,family) for _ in range(h)] if warm is None else
              [_simplex(a,w) for a,w in warm])
    matrices={}
    def materialize(atom):
        if atom not in matrices:
            matrices[atom]=_atom_matrix(m,atom,family)
        return matrices[atom]
    def assemble():
        return np.stack([sum(w*materialize(a) for a,w in mix.items()) for mix in mixtures])

    S=assemble()
    oracle_seconds=0.0
    calls=0
    history=[]
    for it in range(max_iter+1):
        value,grad=objective_gradient(H,F,P,beta,S)
        tic=perf_counter()
        atoms=[_price(g,family) for g in grad]
        oracle_seconds+=perf_counter()-tic
        calls+=h
        V=np.stack([materialize(a) for a in atoms])
        toward=V-S
        gap=max(0.0,-float(np.sum(grad*toward)))
        history.append((value,gap))
        if gap<=tol or it==max_iter:
            status="converged" if gap<=tol else "iteration_limit"
            break
        info=P+np.sum(F*S,axis=0)
        def best_step(direction,limit):
            return _line_search(np.sum(H*direction),info,np.sum(F*direction,axis=0),beta,limit)

        step,decrease=best_step(toward,1.0)
        donors=[max(mix,key=lambda key: np.sum(g*materialize(key))) for mix,g in zip(mixtures,grad)]
        # The extra pairwise move can remove an interior donor in one update.
        # Keeping the better of it and vanilla FW preserves the vanilla decrease.
        away=V-np.stack([materialize(a) for a in donors])
        changed=[t for t in range(h) if atoms[t]!=donors[t]]
        use_pair=False
        if changed and any(len(mix)>1 for mix in mixtures):
            limit=min(mixtures[t][donors[t]] for t in changed)
            alternative,delta=best_step(away,limit)
            if delta<decrease-1e-14:
                step,use_pair=alternative,True
        if step<=0:
            status="numerical_stall"
            break
        for t,mix in enumerate(mixtures):
            if use_pair:
                if atoms[t]==donors[t]:
                    continue
                old=donors[t]
                mix[old]-=step
                if mix[old]<=0:
                    del mix[old]
            elif step==1.0:
                mix.clear()
            else:
                for key in mix:
                    mix[key]*=1-step
            mix[atoms[t]]=mix.get(atoms[t],0.0)+step
        S=assemble()

    if compress:
        if family != "matching":
            raise ValueError("Optional support compression accepts signed matchings")
        mixtures=[dict(zip(*compress_mixture(m,tuple(mix),list(mix.values())))) for mix in mixtures]
        S=assemble()
    atoms_out=tuple(tuple(x) for x in mixtures)
    weights_out=tuple(np.array(list(x.values()))/sum(x.values()) for x in mixtures)
    return DesignResult(S,atoms_out,weights_out,family,value,gap,it,calls,oracle_seconds,
                        perf_counter()-start,status,tuple(history))
