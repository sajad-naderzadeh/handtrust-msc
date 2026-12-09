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


def _subject_weights(pair_rows, multiplicities):
    return np.asarray([
        multiplicities[row["left_subject_id"]] if row["left_subject_id"] == row["right_subject_id"]
        else multiplicities[row["left_subject_id"]] * multiplicities[row["right_subject_id"]]
        for row in pair_rows
    ], dtype=float)


def paired_subject_bootstrap(reference_rows, reference_scores, comparison_rows, comparison_scores, repetitions=1000, seed=2026):
    """Bootstrap the EER change between two conditions over shared subjects.

    The pair lists need not be identical (for example Protocol A versus B),
    but the subject universe is resampled jointly. Positive ``difference``
    means the comparison condition has a higher EER than the reference.
    """
    if len(reference_rows) != len(reference_scores) or len(comparison_rows) != len(comparison_scores):
        raise ValueError("Every pair manifest must align with its score vector.")
    all_subjects = sorted({row[key] for rows in (reference_rows, comparison_rows) for row in rows for key in ("left_subject_id", "right_subject_id")})
    if len(all_subjects) < 2: raise ValueError("Need at least two subjects for paired bootstrap.")
    rng = np.random.default_rng(seed); differences = []
    ref_labels = np.asarray([r["label"] for r in reference_rows]); cmp_labels = np.asarray([r["label"] for r in comparison_rows])
    for _ in range(repetitions):
        multiplicities = Counter(rng.choice(all_subjects, size=len(all_subjects), replace=True))
        rw, cw = _subject_weights(reference_rows, multiplicities), _subject_weights(comparison_rows, multiplicities)
        rkeep, ckeep = rw > 0, cw > 0
        if len(set(ref_labels[rkeep])) != 2 or len(set(cmp_labels[ckeep])) != 2:
            continue
        reference_eer = weighted_eer(np.asarray(reference_scores)[rkeep], ref_labels[rkeep], rw[rkeep])
        comparison_eer = weighted_eer(np.asarray(comparison_scores)[ckeep], cmp_labels[ckeep], cw[ckeep])
        differences.append(comparison_eer - reference_eer)
    if not differences: raise ValueError("No paired bootstrap replicate retained both pair classes.")
    differences = np.asarray(differences)
    return {
        "metric": "eer_difference", "definition": "comparison_eer_minus_reference_eer", "cluster": "subject",
        "requested_repetitions": repetitions, "valid_repetitions": int(len(differences)), "seed": seed,
        "estimate_samples": differences.tolist(), "estimate": float(np.mean(differences)),
        "ci_95": [float(np.quantile(differences, .025)), float(np.quantile(differences, .975))],
        "p_one_sided_increase": float((1 + np.count_nonzero(differences <= 0)) / (1 + len(differences))),
    }


def holm_adjust(p_values):
    """Return Holm-adjusted p-values keyed by the supplied hypothesis name."""
    if any(not 0 <= value <= 1 for value in p_values.values()):
        raise ValueError("p-values must be in [0, 1].")
    ordered = sorted(p_values.items(), key=lambda item: item[1]); total = len(ordered)
    adjusted, running = {}, 0.0
    for index, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (total - index) * value))
        adjusted[name] = float(running)
    return adjusted


def confirmatory_decisions(h1_triplet, h1_arcface, h4, *, delta, floor_gate, alpha=.05):
    """Apply the pre-specified gate and Holm correction to H1/H4 only.

    H2/H3 remain deliberately outside this function because they are marked
    exploratory in the protocol. ``h4`` is an effect result whose estimate is
    session-shift minus absolute clean-loss difference.
    """
    if delta < 0 or floor_gate < 0: raise ValueError("delta and floor_gate must be non-negative.")
    h1_floor_ok = h1_triplet["estimate"] >= floor_gate and h1_arcface["estimate"] >= floor_gate
    raw = {"H1_triplet": h1_triplet["p_one_sided_increase"], "H1_arcface": h1_arcface["p_one_sided_increase"], "H4": h4["p_one_sided_increase"]}
    adjusted = holm_adjust(raw)
    return {
        "alpha": alpha, "delta": delta, "floor_gate": floor_gate,
        "holm_adjusted_p": adjusted,
        "H1_triplet": "confirmed" if h1_triplet["estimate"] >= floor_gate and adjusted["H1_triplet"] <= alpha else "not_confirmed",
        "H1_arcface": "confirmed" if h1_arcface["estimate"] >= floor_gate and adjusted["H1_arcface"] <= alpha else "not_confirmed",
        "H4": "confirmed" if h1_floor_ok and h4["estimate"] >= delta and adjusted["H4"] <= alpha else ("uninterpretable_floor_gate" if not h1_floor_ok else "not_confirmed"),
        "note": "H2 and H3 are exploratory and intentionally receive no confirmatory decision here.",
    }
