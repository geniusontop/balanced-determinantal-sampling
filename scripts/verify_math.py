"""Independently enumerate matching atoms, DPP probabilities and small design optima."""
import argparse
from itertools import combinations,product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

from convact.geometry import (matching_oracle,matching_matrix,mixture_matrix,sample_mixture,
                              compress_mixture)
from convact.references import dpp_pmf, signed_matchings, exact_mixture_law
from convact.examples import triangle,path_four


def polytope_audit(seed=50241,trials=4):
    rng=np.random.default_rng(seed)
    rows=[]
    for m in (2,3,4,6,8):
        ii,jj=np.triu_indices(m,1)
        edges=list(zip(ii,jj))
        constraints=[np.array([int(k==i or k==j) for i,j in edges]) for k in range(m)]
        rhs=[1.]*m
        for r in range(3,m+1,2):
            for subset in combinations(range(m),r):
                constraints.append(np.array([int(i in subset and j in subset) for i,j in edges]))
                rhs.append((r-1)/2)
        constraints=np.asarray(constraints)
        rhs=np.asarray(rhs)
        counts=len(signed_matchings(m))
        err_lmo=err_poly=err_mom=err_decomp=0.
        for trial in range(trials):
            G=rng.normal(size=(m,m))
            G=(G+G.T)/2
            L=matching_oracle(G)
            actual=float(np.sum(G*matching_matrix(m,L)))
            exhaustive=min(float(np.trace(G)+2*sum(G[i,j]*sg for i,j,sg in a))
                           for a in signed_matchings(m))
            lp=linprog(-2*np.abs(G[ii,jj]),A_ub=constraints,b_ub=rhs,bounds=(0,None),method="highs")
            if not lp.success: raise RuntimeError(lp.message)
            err_lmo=max(err_lmo,abs(actual-exhaustive),abs(actual-(np.trace(G)+lp.fun)))
            for complex_case in (False,True):
                M=rng.normal(size=(m,m))
                if complex_case: M=M+1j*rng.normal(size=(m,m))
                M=(M+M.T.conj())/2
                np.fill_diagonal(M,0)
                M/=np.linalg.norm(M,2)
                d=rng.choice([-1,1],size=m)
                K=(M+np.eye(m))/2
                S=np.eye(m)-np.outer(d,d)*abs(M)**2
                err_poly=max(err_poly,float(np.max(constraints@abs(S[ii,jj])-rhs)),
                             actual-float(np.sum(G*S)))
                signs,p=dpp_pmf(K,d)
                err_mom=max(err_mom,np.max(abs(p@signs)),np.max(abs(S-signs.T@(p[:,None]*signs))))
                if m<=6 and trial==0:
                    atoms=signed_matchings(m)
                    columns=np.array([matching_matrix(m,atom)[ii,jj] for atom in atoms]).T
                    target=np.r_[1.,S[ii,jj]]
                    eq=np.vstack([np.ones(len(atoms)),columns])
                    dec=linprog(np.zeros(len(atoms)),A_eq=eq,b_eq=target,bounds=(0,None),method="highs")
                    if not dec.success: raise ArithmeticError(dec.message)
                    recon=mixture_matrix(m,atoms,dec.x/dec.x.sum())
                    err_decomp=max(err_decomp,np.max(abs(recon-S)))
            # Verify the previous uncentered quadratic reduction independently.
            val0=np.sum(G*(np.eye(m)+np.ones((m,m)))/4)
            val1=np.trace(G)*.25+G.sum()*.25 + .25*(actual-np.trace(G))
            required_saving=-lp.fun/4
            err_lmo=max(err_lmo,abs((val0-val1)-required_saving))
        rows.append(dict(m=m,trials=trials,enumerated_signed_vertices=counts,
                         max_oracle_discrepancy=err_lmo,max_facet_or_cost_violation=err_poly,
                         max_exact_DPP_moment_residual=err_mom,
                         max_reconstructed_mixture_error=err_decomp if m<=6 else None))
    return rows


def sampler_audit(seed=60357,n=20000):
    m=4
    rng=np.random.default_rng(seed)
    atoms=signed_matchings(m); weights=rng.dirichlet(np.ones(len(atoms)))
    signs,pmf=exact_mixture_law(m,atoms,weights)
    S=mixture_matrix(m,atoms,weights)
    compressed,wnew=compress_mixture(m,atoms,weights)
    draws=np.array([sample_mixture(m,atoms,weights,rng) for _ in range(n)],dtype=float)
    # Products are bounded in [-1,1]. Union bound for m means and m(m-1)/2 products.
    threshold=float(np.sqrt(2*np.log(2*(m+m*(m-1)/2)/.001)/n))
    return dict(m=m,n=n,seed=seed,mean_error=float(np.max(abs(draws.mean(axis=0)))),
                empirical_second_error=float(np.max(abs(draws.T@draws/n-S))),
                hoeffding_simultaneous_bound=threshold,
                exact_pmf_error=float(np.max(abs(S-signs.T@(pmf[:,None]*signs)))),
                original_support=len(atoms),compressed_support=len(compressed),
                compression_error=float(np.max(abs(S-mixture_matrix(m,compressed,wnew)))))


def structural_audit(m=5):
    """Visit every labeled five-vertex support graph, including disconnected cases."""
    import networkx as nx
    edges=list(combinations(range(m),2))
    graph_counts={"star_forests":0,"ordinary_hermitian_star_or_triangle":0,"total":0}
    path_res=star_res=0.
    for mask in range(1<<len(edges)):
        g=nx.Graph()
        g.add_nodes_from(range(m));g.add_edges_from(e for j,e in enumerate(edges) if mask&(1<<j))
        components=[g.subgraph(v) for v in nx.connected_components(g)]
        def star(c):
            return len(c)<=2 or (c.number_of_edges()==len(c)-1 and max(dict(c.degree()).values())==len(c)-1)
        def triangle(c): return len(c)==3 and c.number_of_edges()==3
        stars=all(star(c) for c in components)
        ok_h=all(star(c) or triangle(c) for c in components)
        graph_counts["total"]+=1
        graph_counts["star_forests"]+=int(stars)
        graph_counts["ordinary_hermitian_star_or_triangle"]+=int(ok_h)
        if stars:
            L=np.zeros((m,m))
            for c in components:
                if c.number_of_edges()==0: continue
                for i,j in c.edges():L[i,j]=L[j,i]=1/np.sqrt(c.number_of_edges())
            star_res=max(star_res,np.linalg.norm(L,2)-1)
        elif not ok_h:
            from itertools import permutations
            path=next(nodes for nodes in permutations(range(m),4)
                      if all(g.has_edge(i,j) for i,j in zip(nodes,nodes[1:])))
            L=np.zeros((m,m))
            for i,j in zip(path,path[1:]):L[i,j]=L[j,i]=np.sqrt(.5)
            path_res=max(path_res,abs(np.linalg.norm(L,2)-(1+np.sqrt(5))/(2*np.sqrt(2))))
    return dict(vertices=m,graph_counts=graph_counts,max_star_contraction_violation=star_res,
                max_path_witness_norm_error=path_res,triangle_uniform_real_radius=2/np.sqrt(3.),
                triangle_uniform_complex_radius=1.)

def path_four_unrestricted(path):
    """Independent unrestricted frontier reference at the same tracking target."""
    from scipy.optimize import minimize
    H,F,P=[np.array(path[k]) for k in ("H","F","prior")]
    vectors=np.array([(1,)+x for x in product((-1,1),repeat=3)],dtype=float)
    mats=vectors[:,:,None]*vectors[:,None,:]
    costs=np.einsum("kij,ij->k",mats,H)
    A=np.vstack([np.ones(len(vectors)),costs]); b=np.array([1.,4.])
    feasible=linprog(np.zeros(len(vectors)),A_eq=A,b_eq=b,bounds=(0,None),method="highs")
    if not feasible.success:raise RuntimeError(feasible.message)
    def obj(w):
        info=P+F*np.tensordot(w,mats,axes=1)
        gradient=-np.einsum("ij,kij->k",np.linalg.inv(info)*F,mats)
        return -np.linalg.slogdet(info)[1],gradient
    ans=minimize(obj,feasible.x,jac=True,method="SLSQP",bounds=[(0.,1.)]*len(vectors),
                 constraints=[dict(type="eq",fun=lambda w:A@w-b,jac=lambda w:A)],
                 options={"ftol":1e-14,"maxiter":200})
    value,gradient=obj(ans.x)
    # The trace equality plus unit mass implies each extreme mass has at
    # most two nonzero entries. Price those basic designs directly.
    target=b[1]
    extremal=[gradient[i] for i,c in enumerate(costs) if abs(c-target)<1e-12]
    for i,j in combinations(range(len(costs)),2):
        if (costs[i]-target)*(costs[j]-target)<0 and abs(costs[i]-costs[j])>1e-12:
            wi=(target-costs[j])/(costs[i]-costs[j])
            extremal.append(wi*gradient[i]+(1-wi)*gradient[j])
    gap=max(0.,float(gradient@ans.x-min(extremal)))
    return dict(regularized_logdet=float(-value),gap=gap,
                tracking=float(costs@ans.x),success=bool(ans.success),
                normalization_and_tracking_residual=float(np.max(abs(A@ans.x-b))),
                vectors=vectors.tolist(),class_weights=ans.x.tolist())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path("results/raw/math.json"))
    args=parser.parse_args()
    rec=dict(triangle=triangle(),path_four=path_four(),support_graphs=structural_audit(),polytope=polytope_audit(),
             sampling=sampler_audit())
    m=rec["sampling"];tri=rec["triangle"];four=rec["path_four"]
    four["unrestricted_same_tracking"]=path_four_unrestricted(four)
    passed=(max(r["max_reconstructed_mixture_error"] or 0. for r in rec["polytope"])<1e-9 and
            max(rec["support_graphs"]["max_star_contraction_violation"],rec["support_graphs"]["max_path_witness_norm_error"])<1e-9 and
            all(max(r[k] for k in ("max_oracle_discrepancy","max_facet_or_cost_violation","max_exact_DPP_moment_residual"))<1e-9
                for r in rec["polytope"]) and
            max(m["mean_error"],m["empirical_second_error"])<m["hoeffding_simultaneous_bound"] and
            max(m["compression_error"],m["exact_pmf_error"],tri["complex_pmf_error"],four["pmf_moment_error"])<1e-10 and
            four["logdet_gap"]>0 and
            tri["two_step_mixed"]["expected_logdet"]>tri["two_step_best_stationary_real"]["expected_logdet"])
    ref4=four["unrestricted_same_tracking"]
    passed=passed and ref4["success"] and ref4["gap"]<2e-7 and ref4["normalization_and_tracking_residual"]<1e-9
    passed=passed and ref4["regularized_logdet"]+ref4["gap"]>=four["mixture_logdet"]-1e-10
    rec["passed"]=bool(passed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    if not passed: raise RuntimeError("scientific audit failed")
    print("Mathematical and reference checks passed")


if __name__=="__main__":
    main()
