"""Compare the archived article evidence to an independently recomputed study."""
import argparse
import json
import math
from pathlib import Path

PAPER_KEYS = ("triangle", "path_four", "support_graphs", "polytope", "sampling", "passed")
CLOCK_FIELDS = {"peak_resident_kib", "graph_startup_s", "solver_s", "sample_s", "solve_and_sample_s",
                "oracle_s", "reference_s"}


def check(original, actual, path, differences):
    if isinstance(original, dict):
        fields = set(original).difference(CLOCK_FIELDS)
        if fields != set(actual).difference(CLOCK_FIELDS):
            raise ValueError(f"Different fields at {path}")
        for key in sorted(fields):
            check(original[key], actual[key], f"{path}/{key}", differences)
    elif isinstance(original, list):
        for i, (left, right) in enumerate(zip(original, actual, strict=True)):
            check(left, right, f"{path}/{i}", differences)
    elif isinstance(original, float):
        error = abs(original - actual)
        if not math.isclose(original, actual, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError(f"Mismatch at {path}: {original} vs {actual}")
        differences.append(error)
    elif original != actual:
        raise ValueError(f"Mismatch at {path}: {original} vs {actual}")


def compare(replay):
    raw = Path("results/raw")
    def load(folder, file):
        return json.loads((folder/file).read_text())
    baseline = load(raw, "math.json")
    current = load(replay/"raw", "math.json")
    differences = []
    for key in PAPER_KEYS:
        check(baseline[key], current[key], key, differences)
    check(load(raw, "survey.json"), load(replay/"raw", "survey.json"), "survey", differences)
    math_error = max(differences)
    differences.clear()
    initial = load(raw, "scaling-main.json")
    rerun = load(replay/"raw", "scaling-main.json")
    for key in ("config", "sha256", "workers"):
        check(initial[key], rerun[key], key, differences)
    report = dict(passed=True, graph_count=current["support_graphs"]["graph_counts"]["total"],
                  scaling_instances=sum(len({r["replicate"] for r in w["rows"]}) for w in rerun["workers"]),
                  optimizer_runs=sum(len(w["rows"]) for w in rerun["workers"]),
                  mathematical_max_difference=math_error, scaling_max_difference=max(differences))
    (replay/"comparison.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    compare(parser.parse_args().replay)
