"""Score fixed Protocol A/B/D manifests with the dependency-free HOG anchor."""
import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .classical import embed_paths
    from .evaluate import manifest_role_plan, validation_threshold, verification_metrics
except ImportError:
    from classical import embed_paths
    from evaluate import manifest_role_plan, validation_threshold, verification_metrics


def score_hog_manifest(root, manifest, corruption=None, level=None, seed=2026):
    plan = manifest_role_plan(manifest, corruption, level)
    enrolled = embed_paths(root, plan["enrolment_ids"], seed=seed)
    queries = embed_paths(root, plan["query_ids"], corruption, level, seed)
    rows = manifest["pairs"]
    scores = np.asarray([float(np.dot(enrolled[row["left_image_id"]], queries[row["right_image_id"]])) for row in rows])
    labels = np.asarray([row["label"] for row in rows])
    return scores, labels, rows


def main():
    parser = argparse.ArgumentParser(description="Run the HOG cosine-similarity anchor on a fixed protocol manifest.")
    parser.add_argument("--root", required=True); parser.add_argument("--manifest", required=True)
    parser.add_argument("--validation-manifest"); parser.add_argument("--corruption", choices=("brightness", "contrast", "blur", "noise", "jpeg", "rotate", "translate")); parser.add_argument("--level", type=int, choices=(1, 2, 3))
    parser.add_argument("--operating-point", default="fmr_0.01"); parser.add_argument("--seed", type=int, default=2026); parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    scores, labels, rows = score_hog_manifest(args.root, manifest, args.corruption, args.level, args.seed)
    output = {"method": "HOG cosine anchor; no training", "protocol": manifest.get("protocol"), "metrics": verification_metrics(scores, labels), "pairs": [{**row, "score": float(score)} for row, score in zip(rows, scores)]}
    if args.validation_manifest:
        validation = json.loads(Path(args.validation_manifest).read_text())
        validation_scores, validation_labels, _ = score_hog_manifest(args.root, validation, seed=args.seed)
        threshold, report = validation_threshold(validation_scores, validation_labels, args.operating_point)
        output["threshold"] = {"value": threshold, **report}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(output, indent=2))
    print(json.dumps(output["metrics"], indent=2))


if __name__ == "__main__": main()
