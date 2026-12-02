"""Exact low-dimensional examples and their numerical evaluations."""
from itertools import combinations
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import minimize_scalar

from .references import dpp_pmf, exact_mixture_law, true_information


def triangle(lam=1.0):
    m=3
    edges=[((i,j,-1),) for i,j in combinations(range(m),2)]
    signs,q=exact_mixture_law(m,edges,np.full(3,1/3))
    S=signs.T@(q[:,None]*signs)
    U=np.array([[0.,1.,-1.],[-1.,0.,1.],[1.,-1.,0.]])*1j/np.sqrt(3.)
    _, qcomplex=dpp_pmf((np.eye(3)+U)/2,np.ones(3))
    # A centered DPP contraction with squared edge magnitudes 1/2,1/2,0.
    real=np.array([[0.,1.,1.],[1.,0.,0.],[1.,0.,0.]])/np.sqrt(2.)
    _,qreal=dpp_pmf((np.eye(3)+real)/2,np.ones(3))
    prior=lam*np.eye(3)
    gram=np.ones((3,3))
    def exact(ps):
        return true_information(prior,gram,np.zeros((len(ps),m)),np.ones((len(ps),m)),
                                [(signs,a) for a in ps])
    laws=[exact_mixture_law(m,[edge],[1.])[1] for edge in edges]
    t=lam+1
    objmix=t**3-t/3-2/27
    objreal=t**3-t/2
    return dict(lam=lam,S=S.tolist(),tracking=float(S.sum()),spectrum=np.linalg.eigvalsh(S).tolist(),
                signs=signs.tolist(),mixture_pmf=q.tolist(),best_real_pmf=qreal.tolist(),
                complex_kernel_spectrum=np.linalg.eigvalsh((np.eye(3)+U)/2).tolist(),
                complex_pmf_error=float(np.max(abs(qcomplex-q))),
                real_equal_magnitudes_radius=2/np.sqrt(3.),
                opt_mixture_logdet=float(np.log(objmix)),opt_single_real_logdet=float(np.log(objreal)),
                surrogate_advantage=float(np.log(objmix/objreal)),
                one_step_mixed=exact([q]),one_step_real=exact([qreal]),
                two_step_mixed=exact([q,q]),two_step_best_stationary_real=exact([qreal,qreal]),
                two_step_rotated_edges=exact(laws[:2]))


def path_four():
    B=np.array([[1.,1.,0.,0.],[0.,np.sqrt(2.),np.sqrt(2.),0.],[0.,0.,1.,1.]])
    H=B.T@B
    delta=.1
    out_dir=np.array([1.,0.,1.])
    inv_w=np.outer(out_dir,out_dir)+delta*np.eye(3)
    F=B.T@inv_w@B
    prior=np.diag(2.-delta*np.diag(H))
    b,k,c=1+delta,1+2*delta,3.
    def determinant(p,v):
        q=1-p
        return c**4-c**2*(2*b*b*p*p+k*k*q*q+v*v)+(b*b*p*p+k*q*v)**2
    def best_v(p):
        q=1-p
        return b*b*p*p*k*q/(c*c-k*k*q*q)
    optimum=minimize_scalar(lambda p:-determinant(p,best_v(p)),bounds=(0,1),method="bounded",
                            options={"xatol":1e-13})
    p=float(optimum.x)
    q=1-p
    v=best_v(p)
    S=np.eye(4)
    for i,j,x in [(0,1,-p),(2,3,-p),(1,2,-q),(0,3,v)]:
        S[i,j]=S[j,i]=x
    x=Polynomial([0.,1.])
    single=determinant(x,x-1.)
    candidates=[(0.,0.),(1.,0.)]
    for vroot in single.deriv().roots():
        if abs(vroot.imag)<1e-10 and 0<=vroot.real<=1:
            candidates.append((float(vroot.real),float(vroot.real)-1))
    ps,vs=max(candidates,key=lambda pair:determinant(*pair))
    real_best=determinant(ps,vs)
    mix_best=determinant(p,v)
    # Complete sign law for the maximizing mixture with optional equal edge (1,4).
    masses=[p,q-v,v]
    atoms=[((0,1,-1),(2,3,-1)),((1,2,-1),),((0,3,1),(1,2,-1))]
    signs,law=exact_mixture_law(4,atoms,masses)
    actual=true_information(prior,F,np.zeros((1,4)),np.ones((1,4)),[(signs,law)])
    return dict(B=B.tolist(),W=np.linalg.inv(inv_w).tolist(),prior=prior.tolist(),H=H.tolist(),F=F.tolist(),
                p=p,q=q,v=v,S=S.tolist(),mixture_atoms=atoms,mixture_weights=masses,
                tracking=float(np.sum(H*S)),minimum_tracking=float(H.trace()-4),
                mixture_logdet=float(np.log(mix_best)),single_logdet=float(np.log(real_best)),
                single_p=ps,single_v=vs,logdet_gap=float(np.log(mix_best/real_best)),
                determinant_residual=float(abs(mix_best-np.linalg.det(prior+F*S))),
                pmf_moment_error=float(np.max(abs(S-signs.T@(law[:,None]*signs)))),
                one_step_actual=actual)
