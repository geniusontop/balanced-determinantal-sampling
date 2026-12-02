"""Small, enumerative references, kept separate from the matching optimizer."""
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.optimize import minimize


@lru_cache(maxsize=None)
def _matchings(nodes):
    if not nodes:
        return ((),)
    i, tail = nodes[0], nodes[1:]
    out = list(_matchings(tail))
    for pos, j in enumerate(tail):
        leftover = tail[:pos]+tail[pos+1:]
        for atom in _matchings(leftover):
            for sign in (-1,1):
                out.append(((i,j,sign),)+atom)
    return tuple(out)


def signed_matchings(m):
    return _matchings(tuple(range(m)))


def sign_vectors(m):
    return np.asarray(list(product((-1,1),repeat=m)), dtype=np.int8)


def atom_pmf(m, atom):
    signs = sign_vectors(m)
    mask = np.ones(len(signs),dtype=bool)
    for i,j,sg in atom:
        mask &= signs[:,i]*signs[:,j] == sg
    return signs, mask.astype(float)/mask.sum()


def exact_mixture_law(m, atoms, weights):
    signs = sign_vectors(m)
    probs = np.zeros(len(signs))
    for atom,w in zip(atoms,weights,strict=True):
        _,p = atom_pmf(m,atom)
        probs += w*p
    return signs, probs


def dpp_pmf(K, d):
    """Exact-pattern determinants with particle-hole row selection, including complex K."""
    K = np.asarray(K)
    d = np.asarray(d)
    m = len(d)
    if K.shape != (m,m) or not np.allclose(K,K.T.conj(),atol=1e-12):
        raise ValueError("expected Hermitian marginal kernel")
    eig = np.linalg.eigvalsh(K)
    if eig[0] < -2e-9 or eig[-1] > 1+2e-9 or not np.all(np.isin(d,(-1,1))):
        raise ValueError("invalid kernel or complement")
    signs = sign_vectors(m)
    # Determinant multilinearity applied to det(I-K + diag(t)K).
    probs = []
    for s in signs:
        latent = s*d > 0
        # Excluded rows come from I-K, included rows from K.
        value = np.linalg.det(np.where(latent[:,None], K, np.eye(m)-K))
        if abs(value.imag)>1e-9 or value.real < -2e-9:
            raise ArithmeticError("invalid exact-pattern mass")
        probs.append(max(0.,value.real))
    probs = np.asarray(probs)
    if abs(probs.sum()-1)>1e-8:
        raise ArithmeticError("unnormalized law")
    return signs,probs/probs.sum()


def _arguments(H,F,P,beta):
    H,F,P = (np.asarray(x,dtype=float) for x in (H,F,P))
    if H.ndim==2: H=H[None,:,:]
    if F.ndim==2: F=np.broadcast_to(F,H.shape)
    if H.ndim!=3 or H.shape!=F.shape or H.shape[1:]!=P.shape:
        raise ValueError("H,F carry stage axes, P is a precision matrix")
    if beta<0 or not np.isfinite(beta) or np.min(np.linalg.eigvalsh(P))<=0:
        raise ValueError("positive prior and nonnegative beta required")
    return H,F,P


def _value_gradient(H,F,P,beta,S):
    info = P+np.sum(F*S,axis=0)
    info = (info+info.T)/2
    chol = np.linalg.cholesky(info)
    inv = np.linalg.solve(chol.T,np.linalg.solve(chol,np.eye(len(P))))
    value = np.sum(H*S)-2*beta*np.log(np.diag(chol)).sum()
    return float(value), H-beta*F*inv


def solve_reference(H,F,P,beta,family="matching",tol=1e-11,maxiter=300):
    """Small simplex convex reference; unrestricted masses use antipodal reduction.

    The returned gap uses every vertex of the domain. Hence objective-gap
    lower-bounds the global optimum regardless of the SLSQP success flag.
    For unrestricted results unpack_reference_law restores all 2**m signs.
    """
    H,F,P=_arguments(H,F,P,beta)
    h,m,_=H.shape
    if family=="matching":
        atoms=signed_matchings(m)
        matrices=[]
        for atom in atoms:
            signs,q=atom_pmf(m,atom)
            matrices.append(signs.T@(q[:,None]*signs))
        matrices=np.asarray(matrices)
    elif family=="unrestricted":
        atoms=tuple((1,)+v for v in product((-1,1),repeat=m-1))
        vectors=np.asarray(atoms,dtype=float)
        matrices=vectors[:,:,None]*vectors[:,None,:]
    else:
        raise ValueError("family must be matching or unrestricted")
    n=len(atoms)
    def eval_weights(w):
        S=np.einsum("tk,kij->tij",w.reshape(h,n),matrices)
        obj,grad=_value_gradient(H,F,P,beta,S)
        return obj,np.einsum("tij,kij->tk",grad,matrices).ravel()
    eq=np.kron(np.eye(h),np.ones((1,n)))
    opt=minimize(eval_weights,np.full((h,n),1/n).ravel(),jac=True,method="SLSQP",
                 bounds=[(0.,1.)]*(h*n),constraints=[dict(type="eq",fun=lambda x:eq@x-1,jac=lambda x:eq)],
                 options={"ftol":tol,"maxiter":maxiter})
    weights=np.maximum(opt.x.reshape(h,n),0)
    weights/=weights.sum(axis=1,keepdims=True)
    S=np.einsum("tk,kij->tij",weights,matrices)
    obj,grad=eval_weights(weights.ravel())
    g=grad.reshape(h,n)
    gap=float(np.sum(weights*g)-np.sum(np.min(g,axis=1)))
    return dict(S=S,atoms=atoms,weights=weights,objective=obj,gap=max(0.,gap),
                success=bool(opt.success),message=str(opt.message),family=family,iterations=int(opt.nit))


def unpack_reference_law(result,stage):
    m=result["S"].shape[-1]
    if result["family"]=="matching":
        return exact_mixture_law(m,result["atoms"],result["weights"][stage])
    signs=sign_vectors(m)
    q=np.zeros(len(signs))
    w=result["weights"][stage]
    q[signs[:,0]==1]=w/2
    q[signs[:,0]==-1]=w[::-1]/2
    return signs,q


def solve_single_real(H,F,P,beta,seed=1709,starts=2,maxiter=120,max_patterns=32):
    """Multistart feasible-spectrum local reference over full single real kernels.

    Each stage has an independent dense real hollow contraction with zero
    diagonal and a complement vector. Sign orientations are exhaustively
    considered for tiny cases or subsampled at the declared cap. Final radial
    retraction removes optimization tolerance violations, and the returned
    feasible objective is recomputed. No global claim follows.
    """
    H,F,P=_arguments(H,F,P,beta)
    h,m,_=H.shape
    ii,jj=np.triu_indices(m,1)
    n=len(ii)
    rng=np.random.default_rng(seed)
    nbits=h*(m-1)
    if nbits<=16 and 2**nbits<=max_patterns:
        patterns=list(product((-1,1),repeat=nbits))
    else:
        patterns={tuple([1]*nbits)}
        while len(patterns)<min(max_patterns,2**nbits):
            patterns.add(tuple(rng.choice((-1,1),size=nbits)))
        patterns=sorted(patterns)
    def hollow(x):
        out=np.zeros((h,m,m))
        out[:,ii,jj]=out[:,jj,ii]=x.reshape(h,n)
        return out
    def constraints(x):
        vals=np.linalg.eigvalsh(hollow(x))
        return np.r_[1+vals[:,0],1-vals[:,-1]]
    best_obj=np.inf
    outcomes=[]
    for pattern in patterns:
        d=np.column_stack([np.ones(h,dtype=int),np.array(pattern).reshape(h,m-1)])
        orient=d[:,:,None]*d[:,None,:]
        def objgrad(x):
            U=hollow(x)
            S=np.eye(m)-orient*U**2
            try:
                val,G=_value_gradient(H,F,P,beta,S)
            except np.linalg.LinAlgError:
                # Continuation solely for infeasible line-search trials.
                info=P+np.sum(F*S,axis=0)
                eig,v=np.linalg.eigh(info)
                tau=1e-7
                logeig=np.log(np.maximum(eig,tau))+np.minimum(eig/tau-1,0)
                val=np.sum(H*S)-beta*logeig.sum()
                G=H-beta*F*((v/np.maximum(eig,tau))@v.T)
            jac=-4*G[:,ii,jj]*orient[:,ii,jj]*U[:,ii,jj]
            return val,jac.ravel()
        for start in range(starts):
            x=rng.uniform(-1,1,(h,n))
            scales=np.max(abs(np.linalg.eigvalsh(hollow(x))),axis=1)
            x*=.7/np.maximum(scales[:,None],1.)
            opt=minimize(objgrad,x.ravel(),jac=True,method="SLSQP",bounds=[(-1.,1.)]*x.size,
                         constraints=[dict(type="ineq",fun=constraints)],
                         options={"ftol":1e-11,"maxiter":maxiter})
            candidates=[np.zeros_like(x),x,np.asarray(opt.x).reshape(h,n)]
            for candidate in candidates:
                if not np.isfinite(candidate).all(): continue
                U=hollow(candidate)
                scales=np.maximum(1.,np.max(abs(np.linalg.eigvalsh(U)),axis=1))
                U=U/scales[:,None,None]
                S=np.eye(m)-orient*U**2
                val,_=_value_gradient(H,F,P,beta,S)
                if val<best_obj:
                    best_obj=val
                    best=dict(S=S,kernels=(U+np.eye(m))/2,complement=d.copy(),objective=val)
            outcomes.append(dict(start=start,orientation=list(map(int,pattern)),success=bool(opt.success),
                                 iters=int(opt.nit),message=str(opt.message)))
    best.update(statuses=outcomes,success=any(q["success"] for q in outcomes),sign_patterns=len(patterns),
                all_orientations=(len(patterns)==2**nbits))
    return best


def true_information(prior,regressor_gram,nominal,amplitudes,laws,max_paths=1000000):
    """Exact frozen independent-stage expected realized log determinant."""
    prior=np.asarray(prior,dtype=float)
    weights=[np.asarray(p) for _,p in laws]
    supports=[np.flatnonzero(p>0) for p in weights]
    from math import prod
    paths=prod(map(len,supports))
    if paths>max_paths:
        raise ValueError("exact path enumeration exceeds limit")
    expected=0.
    mean=prior.copy()
    deltas=[]
    for t,(signs,p) in enumerate(laws):
        u=nominal[t]+np.asarray(signs,dtype=float)*amplitudes[t]
        increments=regressor_gram[None,:,:]*(u[:,:,None]*u[:,None,:])
        mean+=np.einsum("k,kij->ij",p,increments)
        deltas.append(increments)
    for path in product(*supports):
        info=prior.copy()
        mass=1.
        for t,k in enumerate(path):
            info+=deltas[t][k]
            mass*=weights[t][k]
        expected+=mass*np.linalg.slogdet(info)[1]
    surrogate=float(np.linalg.slogdet(mean)[1])
    return dict(expected_logdet=float(expected),surrogate=surrogate,gap=surrogate-expected,paths=paths)
