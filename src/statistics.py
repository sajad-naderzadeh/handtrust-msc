"""Subject-cluster uncertainty utilities for fixed verification pair manifests."""
from collections import Counter

import numpy as np
from sklearn.metrics import roc_curve


def weighted_eer(scores, labels, weights):
    """EER for pair scores with subject-cluster bootstrap weights."""
    scores, labels, weights = map(np.asarray, (scores, labels, weights))
    fpr, tpr, _ = roc_curve(labels, scores, sample_weight=weights)
    fnr = 1 - tpr
    index = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[index] + fnr[index]) / 2)


def subject_cluster_bootstrap(pair_rows, scores, repetitions=1000, seed=2026):
    """Bootstrap EER by resampling subjects, not pairs.

    Genuine pairs receive their subject multiplicity. Different-subject
    impostors receive the product of both multiplicities, retaining the fixed
    pair manifest while acknowledging dyadic dependence. Repeated enrolments
    remain within a subject cluster rather than becoming new people.
    """
    if len(pair_rows) != len(scores): raise ValueError("pair_rows and scores must have the same length.")
    subjects = sorted({row["left_subject_id"] for row in pair_rows} | {row["right_subject_id"] for row in pair_rows})
    if len(subjects) < 2: raise ValueError("Need at least two subjects for subject-cluster bootstrap.")
    labels = np.asarray([row["label"] for row in pair_rows])
    if len(set(labels)) != 2: raise ValueError("Bootstrap requires genuine and impostor pairs.")
    rng = np.random.default_rng(seed); estimates = []
    for _ in range(repetitions):
        multiplicities = Counter(rng.choice(subjects, size=len(subjects), replace=True))
        weights = np.asarray([
            multiplicities[row["left_subject_id"]] if row["left_subject_id"] == row["right_subject_id"]
            else multiplicities[row["left_subject_id"]] * multiplicities[row["right_subject_id"]]
            for row in pair_rows
        ], dtype=float)
        keep = weights > 0
        if len(set(labels[keep])) == 2:
            estimates.append(weighted_eer(np.asarray(scores)[keep], labels[keep], weights[keep]))
    if not estimates: raise ValueError("No bootstrap replicate retained both pair classes.")
    estimates = np.asarray(estimates)
    return {"metric": "eer", "cluster": "subject", "requested_repetitions": repetitions, "valid_repetitions": int(len(estimates)), "seed": seed, "estimate_samples": estimates.tolist(), "ci_95": [float(np.quantile(estimates, .025)), float(np.quantile(estimates, .975))]}
