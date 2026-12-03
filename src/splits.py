"""Create and validate reproducible identity-disjoint data splits."""
import argparse
import json
import random
import csv
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def discover_identities(root: str):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    found = {}
    for identity in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(p for p in identity.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        if images:
            found[identity.name] = [str(p.relative_to(root)) for p in images]
    return found


def make_split(identities, seed=2026, ratios=(0.7, 0.15, 0.15), min_images=2):
    usable = [key for key, files in identities.items() if len(files) >= min_images]
    if len(usable) < 3:
        raise ValueError("Need at least three identities with enough images.")
    rng = random.Random(seed)
    rng.shuffle(usable)
    n = len(usable)
    n_train = max(1, round(n * ratios[0]))
    n_val = max(1, round(n * ratios[1]))
    n_train = min(n_train, n - 2)
    n_val = min(n_val, n - n_train - 1)
    partitions = {"train": usable[:n_train], "val": usable[n_train:n_train+n_val], "test": usable[n_train+n_val:]}
    assert not (set(partitions["train"]) & set(partitions["val"]))
    assert not (set(partitions["train"]) & set(partitions["test"]))
    assert not (set(partitions["val"]) & set(partitions["test"]))
    return {"seed": seed, "ratios": list(ratios), "identities": partitions,
            "files": {key: identities[key] for key in usable}}


def metadata_identities(metadata_path):
    """Build subject-level image lists from an explicit audited metadata CSV."""
    required = {"image_id", "subject_id", "palm_id", "session_id"}
    with Path(metadata_path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Metadata must contain {sorted(required)}.")
    identities = {}
    for row in rows:
        subject, image = row["subject_id"].strip(), row["image_id"].strip()
        if not subject or not image: raise ValueError("metadata subject_id and image_id must be non-empty.")
        identities.setdefault(subject, []).append(image)
    return identities, rows


def split_summary(split):
    """Counts that are safe to report before pair protocol selection."""
    return {name: {"subjects": len(ids), "images": sum(len(split["files"][subject]) for subject in ids)} for name, ids in split["identities"].items()}


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root")
    source.add_argument("--metadata", help="Audited CSV with image_id, subject_id, palm_id, session_id.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-images", type=int, default=2)
    args = parser.parse_args()
    if args.metadata:
        identities, rows = metadata_identities(args.metadata)
    else:
        identities, rows = discover_identities(args.root), None
    split = make_split(identities, args.seed, min_images=args.min_images)
    split["splitting_unit"] = "subject" if args.metadata else "identity_folder"
    if args.metadata:
        split["metadata_file"] = str(Path(args.metadata))
        split["sessions"] = sorted({row["session_id"].strip() for row in rows})
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=2))
    summary = split_summary(split)
    print(f"Wrote {out}: " + ", ".join(f"{name}=subjects:{values['subjects']},images:{values['images']}" for name, values in summary.items()))


if __name__ == "__main__":
    main()
