"""Failure-case grids for fixed verification manifests."""
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


def select_failures(pair_rows, scores, threshold, kind, limit=12):
    """Select the most confident false accepts or false rejects."""
    if kind not in {"false_accept", "false_reject"}:
        raise ValueError("kind must be false_accept or false_reject")
    selected = []
    for row, score in zip(pair_rows, scores):
        wrong = (kind == "false_accept" and row["label"] == 0 and score >= threshold) or (kind == "false_reject" and row["label"] == 1 and score < threshold)
        if wrong:
            selected.append((float(score), row))
    selected.sort(key=lambda item: item[0], reverse=(kind == "false_accept"))
    return selected[:limit]


def save_failure_grid(root, selected, output_path, title, columns=4, query_corruption=None, level=None, seed=2026):
    """Write the actual paired reference/query inputs with IDs and scores."""
    if not selected:
        return False
    root, output_path = Path(root), Path(output_path)
    rows = (len(selected) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, (score, pair) in zip(axes.flat, selected):
        left = Image.open(root / pair["left_image_id"]).convert("RGB")
        right = Image.open(root / pair["right_image_id"]).convert("RGB")
        if query_corruption is not None:
            try:
                from .corruptions import corrupt_for_image
            except ImportError:
                from corruptions import corrupt_for_image
            right = corrupt_for_image(right, pair["right_image_id"], query_corruption, level, seed)
        canvas = Image.new("RGB", (left.width + right.width, max(left.height, right.height)), "white")
        canvas.paste(left, (0, 0)); canvas.paste(right, (left.width, 0))
        axis.imshow(canvas)
        axis.set_title(f"score={score:.3f} | {pair['left_image_id']} → {pair['right_image_id']}", fontsize=7)
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return True
