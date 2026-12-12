"""Preflight an audited palm metadata CSV before creating any split or pairs."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

try:
    from .protocols import read_metadata
except ImportError:
    from protocols import read_metadata


def audit_metadata(root, metadata_path, required_sessions=("1", "2"), verify_images=True):
    """Return aggregate-only preflight results; never infer labels from names."""
    root = Path(root); records = read_metadata(metadata_path)
    identity_units = {row.get("identity_unit", "subject").strip() or "subject" for row in records}
    if len(identity_units) != 1:
        raise ValueError("Metadata must declare at most one non-empty identity_unit.")
    identity_unit = identity_units.pop()
    identity_field = "palm_id" if identity_unit == "palm" else "subject_id"
    missing, unreadable, dimensions = [], [], Counter()
    grouped = defaultdict(list)
    for row in records:
        path = root / row["image_id"]
        if not path.is_file():
            missing.append(row["image_id"]); continue
        if verify_images:
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    dimensions[f"{image.width}x{image.height}"] += 1
            except Exception:
                unreadable.append(row["image_id"])
        grouped[(row["subject_id"], row["palm_id"], row["session_id"])].append(row)
    sessions = Counter(row["session_id"] for row in records)
    identities = {row[identity_field] for row in records}
    palms = {(row["subject_id"], row["palm_id"]) for row in records}
    per_subject_sessions = defaultdict(set)
    for row in records: per_subject_sessions[row[identity_field]].add(row["session_id"])
    absent_sessions = sorted(set(map(str, required_sessions)) - set(sessions))
    report = {
        "metadata_rows": len(records), "identity_unit": identity_unit, "identities": len(identities), "physical_palms": len(palms),
        "images_per_session": dict(sorted(sessions.items())), "images_per_identity_palm_session": {
            "min": min(map(len, grouped.values())), "max": max(map(len, grouped.values())),
        }, "identities_missing_required_session": sum(not set(map(str, required_sessions)).issubset(values) for values in per_subject_sessions.values()),
        "required_sessions_absent": absent_sessions, "missing_file_count": len(missing), "unreadable_file_count": len(unreadable),
        "dimensions": dict(sorted(dimensions.items())),
        "valid_for_split": not (absent_sessions or missing or unreadable),
        "warning": "This validates supplied metadata; it does not prove subject/palm/session semantics. Retain licence and mapping evidence separately.",
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="Audit supplied subject/palm/session metadata before splitting.")
    parser.add_argument("--root", required=True); parser.add_argument("--metadata", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--required-sessions", default="1,2"); parser.add_argument("--skip-image-verification", action="store_true")
    args = parser.parse_args()
    report = audit_metadata(args.root, args.metadata, tuple(value.strip() for value in args.required_sessions.split(",") if value.strip()), not args.skip_image_verification)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["valid_for_split"]: raise SystemExit("Audit failed; do not create a split.")


if __name__ == "__main__": main()
