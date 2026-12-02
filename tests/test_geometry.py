from itertools import combinations,product
import numpy as np
import pytest
from numpy.testing import assert_allclose
from convact.geometry import (
    matching_oracle,matching_matrix,sample_matching,sample_mixture,compress_mixture,mixture_matrix,
)
from convact.examples import triangle,path_four
from convact.references import (
    signed_matchings,exact_mixture_law,unpack_reference_law,solve_reference,
    solve_single_real,dpp_pmf,true_information,
)


@pytest.mark.parametrize("m",[2,3,4,6,8])
def test_oracle_against_enumeration_including_old_quadratic_objective(m):
    rng=np.random.default_rng(1596+m)
    g=rng.normal(size=(m,m))
    g=(g.T+g)/2
    atom=matching_oracle(g);S=matching_matrix(m,atom)
    brute=min(np.trace(g)+2*sum(g[i,j]*sig for i,j,sig in a) for a in signed_matchings(m))
    assert_allclose(np.sum(S*g),brute,atol=5e-13)
    z,pmf=exact_mixture_law(m,[atom],[1.])
    z=(z+1)/2
    val0=(g.sum()+np.trace(g))/4
    assert_allclose(val0-pmf@np.einsum("ni,ij,nj->n",z,g,z),
                    .5*sum(abs(g[i,j]) for i,j,_ in atom),atol=5e-13)


def test_blind_seed_replay_and_compression():
    m=4
    atoms=signed_matchings(m)
    weights=np.ones(len(atoms))/len(atoms)
    aa,ww=compress_mixture(m,atoms,weights)
    assert len(aa)<=7 and min(ww)>=0
    assert_allclose(mixture_matrix(m,aa,ww),mixture_matrix(m,atoms,weights),atol=8e-13)
    r1,r2=np.random.default_rng(877),np.random.default_rng(877)
    assert np.array_equal([sample_mixture(m,aa,ww,r1) for _ in range(150)],
                          [sample_mixture(m,aa,ww,r2) for _ in range(150)])
    with pytest.raises(ValueError):
        sample_matching(3,((0,1,1),(0,2,-1)),r1)


def test_all_triangle_bodies_by_principal_minors():
    rng=np.random.default_rng(622)
    ij=np.triu_indices(3,1)
    for _ in range(40):
        mag=rng.dirichlet(np.ones(3))*rng.uniform(.45,1.1)
        real=mag.sum()+2*np.sqrt(mag.prod())<=1.
        complex_ok=mag.sum()<=1
        def contraction_ok(values):
            U=np.zeros((3,3),dtype=complex)
            U[ij]=values
            U+=U.T.conj()
            return np.linalg.norm(U,2)<=1+1e-13
        assert real == any(contraction_ok(np.sqrt(mag)*sg) for sg in product((-1,1),repeat=3))
        assert complex_ok == contraction_ok(1j*np.sqrt(mag))


def test_forest_realizability_and_path_obstruction():
    rng=np.random.default_rng(9441)
    m=7
    g=np.zeros((m,m),complex)
    for i in range(1,m):
        j=rng.integers(i); g[i,j]=rng.normal()+1j*rng.normal()
    g+=g.conj().T
    assert_allclose(np.linalg.eigvalsh(g),np.linalg.eigvalsh(abs(g)),atol=5e-14)
    bad=np.diag(np.ones(3),1)/np.sqrt(2)
    assert_allclose(np.linalg.norm(bad+bad.T,2),(1+np.sqrt(5))/(2*np.sqrt(2)))
    assert np.linalg.norm(bad+bad.T,2)>1
    star=np.zeros((m,m))
    star[0,1:]=np.sqrt(rng.dirichlet(np.ones(m-1)))
    assert_allclose(np.linalg.norm(star+star.T,2),1.)
    positive=[((i,j,1),) for i,j in combinations(range(3),2)]
    S=mixture_matrix(3,positive,np.full(3,1/3))
    assert np.prod(S[np.triu_indices(3,1)])>0


def test_triangle_surrogate_and_realized_orderings():
    for lam in [.1,1.,3.]:
        v=triangle(lam)
        assert_allclose(v["spectrum"],[1/3,4/3,4/3])
        assert_allclose(v["tracking"],1.)
        assert v["surrogate_advantage"]>0
        if lam==1.:
            assert_allclose(v["surrogate_advantage"],np.log(28/27))
        assert_allclose(v["one_step_real"]["expected_logdet"],v["one_step_mixed"]["expected_logdet"])
        same=lam*((lam+3)**2-9)
        diff=lam*((lam+3)**2-1)
        for label,r in [("two_step_mixed",1/3),("two_step_best_stationary_real",3/8),("two_step_rotated_edges",1/4)]:
            assert_allclose(v[label]["expected_logdet"],r*np.log(same)+(1-r)*np.log(diff),rtol=2e-14)
        assert v["complex_pmf_error"]<1e-14


def test_four_channel_gap_against_exhaustive_tracking_face_vertices():
    v=path_four();H=np.array(v["H"]); F=np.array(v["F"]); P=np.array(v["prior"])
    mats=np.array([matching_matrix(4,a) for a in signed_matchings(4)])
    cost=np.einsum("ijk,jk->i",mats,H)
    floor=mats[np.isclose(cost,cost.min())]
    assert len(floor)==4
    from scipy.optimize import minimize
    def obj(w): return -np.linalg.slogdet(P+F*np.tensordot(w,floor,1))[1]
    o=minimize(obj,np.ones(4)/4,method="SLSQP",bounds=[(0,1)]*4,
               constraints=[dict(type="eq",fun=lambda w:sum(w)-1)],options={"ftol":1e-13})
    assert o.success
    assert_allclose(-o.fun,v["mixture_logdet"],atol=3e-11)
    assert v["logdet_gap"]>.03
    p=v["single_p"];q=1-p
    U=np.zeros((4,4))
    U[np.ix_([0,2],[1,3])]=[[np.sqrt(p),-np.sqrt(q)],[np.sqrt(q),np.sqrt(p)]]
    U+=U.T.copy()
    signs,pmf=dpp_pmf((np.eye(4)+U)/2,np.ones(4))
    S=signs.T@(pmf[:,None]*signs)
    assert_allclose(np.sum(S*H),v["tracking"])
    assert_allclose(np.linalg.slogdet(P+S*F)[1],v["single_logdet"])
    assert_allclose(np.linalg.norm(np.array(v["B"])@np.array([1,-1,1,-1])),0.)


def test_full_pattern_reconstruction_and_local_single_spectrum():
    H=np.array([[1.,.3,-.15],[.3,.8,.12],[-.15,.12,.9]])
    F=np.ones_like(H)
    P=np.eye(3)
    cut=solve_reference(H,F,P,.5,"unrestricted")
    mix=solve_reference(H,F,P,.5,"matching")
    real=solve_single_real(H,F,P,.5,starts=1,maxiter=60)
    signs,pmf=unpack_reference_law(cut,0)
    assert_allclose(pmf@signs,0.,atol=2e-13)
    assert_allclose(signs.T@(pmf[:,None]*signs),cut["S"][0],atol=2e-13)
    assert cut["objective"]-cut["gap"]<=mix["objective"]+1e-10
    assert mix["objective"]-mix["gap"]<=real["objective"]+1e-10
    eigs=np.linalg.eigvalsh(real["kernels"])
    assert eigs.min()>-1e-12 and eigs.max()<1+1e-12
    exact=true_information(P,F,np.zeros((1,3)),np.ones((1,3)),[(signs,pmf)])
    assert exact["expected_logdet"]<=exact["surrogate"]+1e-12


def test_four_channel_polynomial_direct_rational_determinant_expansion():
    from fractions import Fraction
    from itertools import permutations
    from math import prod
    b,k,c=Fraction(11,10),Fraction(6,5),Fraction(3)
    for p in [Fraction(0),Fraction(1,9),Fraction(1,3),Fraction(1,2),Fraction(8,9),Fraction(1)]:
        q=1-p
        for v in [-q,Fraction(0),q/3,q]:
            matrix=[[c,-b*p,0,v],[-b*p,c,-k*q,0],[0,-k*q,c,-b*p],[v,0,-b*p,c]]
            det=Fraction(0)
            for perm in permutations(range(4)):
                sgn=(-1)**sum(perm[i]>perm[j] for i,j in combinations(range(4),2))
                det+=sgn*prod(matrix[i][col] for i,col in enumerate(perm))
            assert det==c**4-c*c*(2*b*b*p*p+k*k*q*q+v*v)+(b*b*p*p+k*q*v)**2
