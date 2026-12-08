# Single-kernel representation in determinantal sampling at half inclusion

Numerical code and data for the paper by **Bilal Abid Butt**, National Centre for Physics, Islamabad, Pakistan (bilal.abid@ncp.edu.pk).

## Code availability

The [public GitHub repository](https://github.com/geniusontop/balanced-determinantal-sampling) contains the source code and recorded results. Zenodo archives the [versioned releases](https://doi.org/10.5281/zenodo.24755793). The author-created code is available under the [MIT License](LICENSE).

## Reproduce the results

The tested environment is Linux, CPython 3.10.12 and GNU Make. From this folder, run:

```sh
make setup
make test
make reproduce-results
```

Setup creates a virtual environment using the pinned Python dependencies in `requirements.lock`. Installation needs the package index or a populated wheel cache. Subsequent numerical commands run locally. The Makefile limits BLAS to one thread per process. TeX is unnecessary to run these computations.

`make reproduce-results` checks the five raw data files, recorded configuration and four benchmark source files against their SHA-256 digests. It recomputes the three-site survey example and compares the exact sample law to the reference. It then regenerates the figure as vector PDF and EPS, the two editable scaling tables, the complete scaling CSV and the numbers cited in the paper. [Figure 1](outputs/figures/Fig1.pdf) · [Numerical tables](outputs/tables/) · [Input checksums](checksums.sha256)

For a short end-to-end run, use `make smoke`. It verifies the analytical examples and samples two small optimization problems with three and eight sites. The results are written to `build/smoke/`.

For a full numerical replay, use `make reproduce-full`. It reruns the 27 main benchmark instances, including 128 sites, and compares solution histories, objectives, primal sampling laws, draws and mathematical results against the recorded evidence. The report is written to `build/replay/comparison.json`. CPU time and peak memory are machine dependent. Completed dimensions can be resumed in the same folder. To generate a new run, specify a fresh directory, for example `make reproduce-full REPLAY=build/second-run`.

## Data and interpretation

| Inputs | Contents |
|---|---|
| [math.json](results/raw/math.json) | Real and Hermitian three- and four-site designs, the finite graph enumeration, sampling checks and oracle comparisons. |
| [survey.json](results/raw/survey.json) | Unit profiles, complete sampling laws and Horvitz–Thompson variances. The variance sums are 16 for independent inclusion, 10 for the ordinary optimum and 4 for the complemented optimum. |
| [scaling-main.json](results/raw/scaling-main.json) | Per-instance objectives, first-order gaps, mixtures, sampled signs, elapsed times and worker peak memory for the nine reported dimensions. |
| [Pilot](results/raw/scaling-pilot.json) and [smoke](results/raw/scaling-smoke.json) | The original, separately seeded smaller studies. The three configurations are recorded in [scaling.json](configs/scaling.json). |

The main experiment used three seeded instances per size, two sampling stages and a budget of six optimizer updates. It compared matching and unrestricted sign-vector pricing through 16 sites. These methods optimize over different feasible bodies. In the recorded 128-site matching runs, median solve-plus-draw time was 20.06 seconds and median remaining first-order gap was 0.00286. Figure 1 uses these original workstation measurements. A fresh run reports times for the machine performing the computation.

The implementations are in [src/convact](src/convact/); independent checks and output generation are in [scripts](scripts/). The tests cover kernel and correlation geometry, design optimization, sampling probabilities and exact finite-population variance calculations.
