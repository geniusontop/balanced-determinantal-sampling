"""Generate the article figure, tables and numerical values from the recorded experiments."""
import argparse
import csv
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def summaries(study):
    rows = []
    for worker in study["workers"]:
        for family in sorted({run["family"] for run in worker["rows"]}):
            runs = [run for run in worker["rows"] if run["family"] == family]
            def median(field):
                return float(np.median([run[field] for run in runs]))
            rows.append(dict(m=worker["dimension"], family=family, repeats=len(runs),
                             median_seconds=median("solve_and_sample_s"), median_gap=median("fw_gap"),
                             median_oracle=median("oracle_s"),
                             median_support=float(np.median([np.mean(run["support"]) for run in runs])),
                             peak_KiB=worker["peak_resident_kib"]))
    return rows


def scaling_tables(table_dir, rows):
    with (table_dir / "scaling.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for family, filename in (("matching", "scaling.tex"), ("cut", "cut-scaling.tex")):
        with (table_dir / filename).open("w") as out:
            for row in rows:
                if row["family"] != family:
                    continue
                cells = [str(row["m"]), f"{row['median_seconds']:.4f}", f"{row['median_oracle']:.4f}",
                         f"{row['median_gap']:.5f}", f"{row['median_support']:.1f}"]
                if family == "matching":
                    cells.append(f"{row['peak_KiB'] / 1024:.1f}")
                print(" & ".join(cells) + r" \\", file=out)


def figure(directory, rows):
    # Both vector backends embed fonts. A fixed EPS header date allows file comparison.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    style = {"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.right": False,
             "axes.spines.top": False, "pdf.fonttype": 42, "ps.fonttype": 42,
             "axes.linewidth": .6, "hatch.linewidth": .45}
    with plt.rc_context(style):
        fig, (geometry, timing) = plt.subplots(1, 2, figsize=(119 / 25.4, 73 / 25.4))
        fig.subplots_adjust(left=.115, right=.98, bottom=.35, top=.92, wspace=.60)
        w = 1 / 3
        x = np.linspace(0, 1 - w, 400)
        boundary = np.maximum(np.sqrt(w*x + 1 - w - x) - np.sqrt(w*x), 0) ** 2
        geometry.fill_between(x, 0, 1-w-x, facecolor="#e5eeed", edgecolor="#53605f",
                              linewidth=.7, label="Hermitian kernel")
        geometry.fill_between(x, 0, boundary, facecolor="#aacdca", edgecolor="#244e4c",
                              linewidth=.7, hatch="///", label="Real kernel")
        geometry.scatter([w], [w], marker="*", s=57, color="#702407",
                         label="Equal-edge design", zorder=3)
        geometry.set(xlabel=r"$-S_{12}$", ylabel=r"$-S_{23}$",
                     xticks=[0, .2, .4, .6], yticks=[0, .2, .4, .6])
        for family, label, color, marker, line in (
                ("matching", "Matching", "#164e53", "o", "-"),
                ("cut", "Enumeration", "#87391e", "s", "--")):
            selected = [r for r in rows if r["family"] == family]
            timing.loglog([r["m"] for r in selected], [r["median_seconds"] for r in selected],
                          marker=marker, linestyle=line, lw=1.1, ms=3.2, color=color, label=label)
        timing.set(xlabel="Number of sites", ylabel="Solve + draw (s)")
        timing.grid(color="#d4d4d4", linewidth=.45)
        for label, ax in zip("ab", (geometry, timing)):
            ax.text(0, 1.035, label, transform=ax.transAxes, fontweight="bold",
                    va="bottom", ha="left", fontsize=9)
            ax.legend(loc="upper center", bbox_to_anchor=(.53, -.29), frameon=False,
                      fontsize=8, borderaxespad=0, handlelength=1.7, labelspacing=.18)
        fig.savefig(directory / "Fig1.pdf",
                    metadata={"CreationDate": None, "ModDate": None, "Author": "Bilal Abid Butt"})
        fig.savefig(directory / "Fig1.eps", metadata={"Creator": "Matplotlib"})
        plt.close(fig)


def scientific(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def generate(raw, out, mode):
    evidence = json.loads((raw / "math.json").read_text())
    timings = json.loads((raw / f"scaling-{mode}.json").read_text())
    if not evidence["passed"] or timings["mode"] != mode:
        raise ValueError("Expected a passed mathematical audit and the matching scaling split")
    for folder in ("tables", "figures"):
        (out / folder).mkdir(exist_ok=True, parents=True)
    rows = summaries(timings)
    scaling_tables(out / "tables", rows)
    figure(out / "figures", rows)
    tri, path = evidence["triangle"], evidence["path_four"]
    macro = dict(PathMixed=f"{path['mixture_logdet']:.5f}", PathSingle=f"{path['single_logdet']:.5f}",
                 OracleResidual=scientific(max(r["max_oracle_discrepancy"] for r in evidence["polytope"])))
    survey = json.loads((raw / "survey.json").read_text())
    for tag, name in (("Independent", "independent"), ("Ordinary", "ordinary"),
                      ("Complemented", "complemented")):
        design = survey["designs"][name]
        macro["Survey" + tag] = str(design["total_variance"])
        macro["Survey" + tag + "Components"] = ", ".join(map(str, design["variances"]))
    for key, group in (("TwoMixed", "two_step_mixed"), ("TwoSingle", "two_step_best_stationary_real"),
                       ("TwoRotate", "two_step_rotated_edges")):
        value = tri[group]["expected_logdet"]
        macro[key] = f"{value:.3f}"
        macro[key + "Precise"] = f"{value:.6f}"
    for key, field in (("MixedP", "p"), ("MixedV", "v"), ("SingleP", "single_p"), ("SingleV", "single_v"),
                       ("MixedPrecise", "mixture_logdet"), ("SinglePrecise", "single_logdet")):
        macro[key] = f"{path[field]:.6f}"
    # The restricted section has v=0. Maximize its exact quartic over the unit interval.
    variable = np.polynomial.Polynomial([0., 1.])
    b, k, c = 1.1, 1.2, 3.
    det = c**4 - c**2*(2*b**2*variable**2+k**2*(1-variable)**2) + b**4*variable**4
    candidates = [0., 1.] + [root.real for root in det.deriv().roots()
                              if abs(root.imag) < 1e-12 and 0 < root.real < 1]
    best = max(candidates, key=det)
    macro["NegativeP"] = f"{best:.6f}"
    macro["NegativeLog"] = f"{np.log(det(best)):.6f}"
    macro["UnrestrictedLog"] = f"{path['unrestricted_same_tracking']['regularized_logdet']:.6f}"
    macro["SampleError"] = f"{evidence['sampling']['empirical_second_error']:.5f}"
    macro["OneDrawMean"] = f"{tri['one_step_mixed']['surrogate']:.6f}"
    largest = next((r for r in rows if r["m"] == 128 and r["family"] == "matching"), None)
    for key, field, precision in (("BigTime", "median_seconds", 2), ("BigOracle", "median_oracle", 2),
                                  ("BigGap", "median_gap", 5)):
        macro[key] = format(largest[field], f".{precision}f") if largest else "unmeasured in smoke"
    (out/"tables"/"numbers.tex").write_text(
        "".join(rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in macro.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("results/raw"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--mode", choices=("smoke", "main"), default="main")
    args = parser.parse_args()
    generate(args.raw, args.out, args.mode)
