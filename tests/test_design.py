import numpy as np
import pytest
from convact.design import objective_gradient, optimize, shift_warm
from convact.geometry import mixture_matrix


def instance(seed=873,h=2,m=4):
    rng=np.random.default_rng(seed)
    X=rng.normal(size=(h,3,m))
    H=X.transpose(0,2,1)@X/(8*m)
    Y=rng.normal(size=(h,2,m))
    F=Y.transpose(0,2,1)@Y
    P=.8*np.eye(m)
    return H,F,P,.7


def test_multistage_gradient_and_matrix_identity():
    H,F,P,beta=instance()
    S=np.array([np.eye(len(P)),np.eye(len(P))])
    rng=np.random.default_rng(31)
    v=rng.normal(size=S.shape); v=(v+v.transpose(0,2,1))/2
    for block in v:
        np.fill_diagonal(block,0)
    h=2e-6
    _,grad=objective_gradient(H,F,P,beta,S)
    slope=(objective_gradient(H,F,P,beta,S+h*v)[0]-objective_gradient(H,F,P,beta,S-h*v)[0])/(2*h)
    assert slope == pytest.approx(np.sum(grad*v),abs=2e-8)
    with pytest.raises(ValueError):
        optimize(H,-F,P,beta)


def test_warm_shift_and_compression():
    H,F,P,b=instance()
    r=optimize(H,F,P,b,max_iter=6)
    for i in range(len(H)):
        np.testing.assert_allclose(r.S[i],mixture_matrix(len(P),r.atoms[i],r.weights[i]),atol=2e-13)
    w=optimize(H,F,P,b,max_iter=0,warm=shift_warm(r),compress=True)
    np.testing.assert_allclose(w.S[0],r.S[1],atol=1e-12)
    assert r.oracle_calls==len(H)*(r.iterations+1)
    assert np.max(np.diff([q[0] for q in r.history])) < 1e-10


@pytest.mark.parametrize("family",["matching","cut"])
def test_three_way_example(family):
    H=F=np.ones((1,3,3))
    r=optimize(H,F,np.eye(3),.8,max_iter=100,tol=1e-8,family=family)
    target=4*np.eye(3)/3-np.ones((3,3))/3
    np.testing.assert_allclose(r.S[0],target,atol=2e-7)
    assert r.gap<1e-8
    draw=np.random.default_rng(707)
    samples=np.stack([r.sample(0,draw) for _ in range(8000)])
    np.testing.assert_allclose(samples.mean(0),0,atol=.035)
    np.testing.assert_allclose(samples.T.astype(float)@samples/len(samples),target,atol=.035)


def test_independent_vertex_linear_solver():
    H,F,P,b=instance()
    r=optimize(H,F,P,0,max_iter=2)
    assert r.gap<1e-9
    assert max(map(len,r.weights))==1


def test_optimizer_reference_and_bounds():
    from convact.references import solve_reference
    H,F,P,b=instance(h=2,m=3)
    low={}
    for family,ref_family in [('matching','matching'),('cut','unrestricted')]:
        r=optimize(H,F,P,b,max_iter=64,tol=1e-7,family=family)
        ref=solve_reference(H,F,P,b,family=ref_family)
        assert ref['gap']<1e-5
        assert r.objective >= ref['objective']-ref['gap']-1e-8
        assert r.objective-r.gap <= ref['objective']+1e-8
        assert r.objective-ref['objective'] < 2e-4
        low[family]=ref['objective']
    assert low['cut']<=low['matching']+1e-6
