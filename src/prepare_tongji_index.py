"""Create a reviewed palm/session ledger for the documented Tongji file layout.

This is intentionally *not* an audited subject metadata file. The official
Tongji naming convention documents ten consecutive images per physical palm
and matching names across two sessions, but does not publicly document which
two palms belong to the same person. A source-verified subject mapping must be
joined before calling `splits.py` or training this MSc protocol.
"""
import argparse
import csv
from pathlib import Path


def tongue_palm_rows(root, per_session=6000, images_per_palm=10):
    root = Path(root); rows = []
    for session in ("1", "2"):
        for number in range(1, per_session + 1):
            image_id = f"session{session}/{number:05d}.bmp"
            if not (root / image_id).is_file():
                raise FileNotFoundError(f"Expected Tongji ROI missing: {image_id}")
            rows.append({"image_id": image_id, "palm_id": f"palm_{(number - 1) // images_per_palm + 1:03d}", "session_id": session, "capture_index_within_palm": str((number - 1) % images_per_palm + 1)})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Create a Tongji palm/session ledger; it is not subject metadata.")
    parser.add_argument("--root", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--per-session", type=int, default=6000); parser.add_argument("--images-per-palm", type=int, default=10)
    args = parser.parse_args()
    rows = tongue_palm_rows(args.root, args.per_session, args.images_per_palm)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {output}: {len(rows)} rows, {args.per_session // args.images_per_palm} palms/session.")


if __name__ == "__main__": main()
