"""Build explicit palm-disjoint metadata for the documented Tongji layout.

The public release documents palm and session membership, not which two palms
belong to one participant. This creates a palm-level identity proxy for
engineering experiments; it must never be described as subject-disjoint.
"""
import argparse
import csv
from pathlib import Path

try:
    from .prepare_tongji_index import tongue_palm_rows
except ImportError:
    from prepare_tongji_index import tongue_palm_rows


def palm_proxy_metadata(root, per_session=6000, images_per_palm=10):
    rows = tongue_palm_rows(root, per_session, images_per_palm)
    for row in rows:
        # The existing reader expects this legacy column. Its semantic scope is
        # declared below: it identifies a palm, never a participant.
        row["subject_id"] = row["palm_id"]
        row["identity_unit"] = "palm"
        row["subject_mapping_status"] = "not_available_in_public_release"
    return rows


def main():
    parser = argparse.ArgumentParser(description="Create Tongji palm-disjoint metadata; not subject metadata.")
    parser.add_argument("--root", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--per-session", type=int, default=6000); parser.add_argument("--images-per-palm", type=int, default=10)
    args = parser.parse_args()
    rows = palm_proxy_metadata(args.root, args.per_session, args.images_per_palm)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image_id", "subject_id", "palm_id", "session_id", "capture_index_within_palm", "identity_unit", "subject_mapping_status"]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {output}: {len(rows)} rows with 600 palm identities; not subject-disjoint metadata.")


if __name__ == "__main__": main()
