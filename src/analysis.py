"""Paired bootstrap analysis and effect-size plot for scored manifests."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from .statistics import paired_subject_bootstrap
except ImportError:
    from statistics import paired_subject_bootstrap


def load_scored_manifest(path):
    data = json.loads(Path(path).read_text())
    rows = data.get("pairs", [])
    if not rows or any("score" not in row for row in rows):
        raise ValueError(f"{path} must be an output of evaluate.py --manifest with saved pair scores.")
    return rows, np.asarray([row["score"] for row in rows], dtype=float)


def save_effect_plot(named_results, output):
    names = list(named_results); estimates = [named_results[name]["estimate"] for name in names]
    intervals = np.asarray([named_results[name]["ci_95"] for name in names])
    lower = np.asarray(estimates) - intervals[:, 0]; upper = intervals[:, 1] - np.asarray(estimates)
    fig, axis = plt.subplots(figsize=(max(6, 1.5 * len(names)), 4))
    axis.errorbar(range(len(names)), estimates, yerr=np.vstack([lower, upper]), fmt="o", capsize=4)
    axis.axhline(0, color="black", linewidth=.8)
    axis.set_xticks(range(len(names)), names, rotation=20, ha="right")
    axis.set_ylabel("ΔEER (comparison − reference)")
    axis.set_title("Subject-cluster bootstrap effect sizes")
    fig.tight_layout(); Path(output).parent.mkdir(parents=True, exist_ok=True); fig.savefig(output, dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare two scored fixed manifests with a shared subject bootstrap.")
    parser.add_argument("--reference", required=True); parser.add_argument("--comparison", required=True)
    parser.add_argument("--name", default="comparison"); parser.add_argument("--output", required=True)
    parser.add_argument("--plot"); parser.add_argument("--repetitions", type=int, default=1000); parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    reference_rows, reference_scores = load_scored_manifest(args.reference)
    comparison_rows, comparison_scores = load_scored_manifest(args.comparison)
    result = paired_subject_bootstrap(reference_rows, reference_scores, comparison_rows, comparison_scores, args.repetitions, args.seed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(result, indent=2))
    if args.plot: save_effect_plot({args.name: result}, args.plot)
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
