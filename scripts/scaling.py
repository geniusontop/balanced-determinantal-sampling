"""Time frozen synthetic design problems independently of closed-loop experiments.

Each dimension runs in a new interpreter. BLAS threads are pinned by the
parent process. Peak RSS includes the interpreter and references used at that
dimension. The solver times exclude interpreter setup and test-data generation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
from convact.design import optimize, objective_gradient
from convact.geometry import matching_oracle
from convact.references import solve_reference

PROTOCOL={
    "smoke": dict(dimensions=[3,8],repeats=1,iterations=2,seed=202680),
    "pilot": dict(dimensions=[4,16,64,128],repeats=1,iterations=1,seed=202681),
    "main": dict(dimensions=[2,3,4,6,8,16,32,64,128],repeats=3,iterations=6,seed=202682),
}


def generate(m,rep,seed):
    rng=np.random.default_rng([seed,m,rep])
    h=2
    def gram():
        X=rng.normal(size=(h,3,m))
        X/=np.linalg.norm(X,axis=1)[:,None,:]
        return X.transpose(0,2,1)@X
    H=.4*gram()/m
    F=gram()
    D=rng.normal(size=(m,2))
    P=np.diag(rng.uniform(.4,2.2,m))+.18*(D@D.T)
    return H,F,P,.65/m


def worker(mode,m):
    spec=PROTOCOL[mode]
    rows=[]
    # Exclude one-time graph library dispatch, log its wall cost separately.
    t0=perf_counter()
    matching_oracle(np.array([[1.,.2],[.2,1.]]))
    graph_start=perf_counter()-t0
    for rep in range(spec["repeats"]):
        H,F,P,beta=generate(m,rep,spec["seed"])
        origin=np.broadcast_to(np.eye(m),H.shape)
        initial=objective_gradient(H,F,P,beta,origin)[0]
        for family in (["matching","cut"] if m<=16 else ["matching"]):
            r=optimize(H,F,P,beta,family=family,max_iter=spec["iterations"],tol=1e-6)
            rng=np.random.default_rng([spec["seed"],m,rep,45])
            tic=perf_counter(); s=r.sample(0,rng); sample_s=perf_counter()-tic
            row=dict(dimension=m,replicate=rep,family=family,horizon=len(H),seed=[spec["seed"],m,rep],
                     objective=r.objective,fw_gap=r.gap,objective_independent=initial,
                     iterations=r.iterations,oracle_calls=r.oracle_calls,status=r.status,
                     oracle_s=r.oracle_seconds,solver_s=r.elapsed_s,sample_s=sample_s,
                     solve_and_sample_s=r.elapsed_s+sample_s,support=list(map(len,r.atoms)),
                     sampled_action=s.tolist(),mixtures=[
                         dict(atoms=atoms,weights=w.tolist()) for atoms,w in zip(r.atoms,r.weights)],
                     history=r.history)
            if m<=4:
                tic=perf_counter()
                ref=solve_reference(H,F,P,beta,"matching" if family=="matching" else "unrestricted")
                row.update(reference_objective=ref["objective"],reference_gap=ref["gap"],
                           reference_success=ref["success"],reference_s=perf_counter()-tic)
                if row["objective"]<ref["objective"]-ref["gap"]-1e-8 or row["objective"]-r.gap>ref["objective"]+1e-8:
                    raise ArithmeticError("Bound disagreement with separately optimized reference")
            rows.append(row)
    return dict(dimension=m,peak_resident_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                graph_startup_s=graph_start,rows=rows)


def run(mode,output):
    import networkx, scipy
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    checked={}
    for name in ("scripts/scaling.py","src/convact/design.py","src/convact/geometry.py","src/convact/references.py"):
        f=Path(__file__).resolve().parents[1]/name
        checked[name]=hashlib.sha256(f.read_bytes()).hexdigest()
    config=PROTOCOL[mode]
    data=dict(mode=mode,config=config,sha256=checked,platform=platform.platform(),
              python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
              networkx=networkx.__version__,workers=[])
    if output.exists():
        prior=json.loads(output.read_text())
        if prior["sha256"]!=checked or prior["config"]!=config or prior["mode"]!=mode:
            raise RuntimeError(f"{output} contains an incompatible checkpoint; choose a fresh output")
        data=prior
    def save():
        temp=output.with_suffix(output.suffix+".tmp")
        temp.write_text(json.dumps(data,indent=1,allow_nan=False)+"\n")
        os.replace(temp,output)
    for m in config["dimensions"]:
        if any(x["dimension"]==m for x in data["workers"]):
            continue
        env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        run=subprocess.run([sys.executable,__file__,mode,"--worker",str(m)],env=env,
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        if run.returncode:
            data.setdefault("failed_attempts",[]).append(dict(dimension=m,error=run.stderr))
            save();raise RuntimeError(f"dimension {m}: {run.stderr}")
        data["workers"].append(json.loads(run.stdout));save()
        row=data["workers"][-1]["rows"][0]
        print(f"{mode} m={m} solver+sampler={row['solve_and_sample_s']:.5f}s FWgap={row['fw_gap']:.5g}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=PROTOCOL)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--worker",type=int,help=argparse.SUPPRESS)
    a=parser.parse_args()
    if a.worker is not None:
        def encode(x):
            if isinstance(x,np.generic): return x.item()
            raise TypeError(type(x).__name__)
        print(json.dumps(worker(a.mode,a.worker),default=encode,allow_nan=False))
    else:
        run(a.mode,a.output or Path("results/raw")/f"scaling-{a.mode}.json")
