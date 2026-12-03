"""Leakage-aware, metadata-driven pair manifests for HandTrust-Bench protocols.

This module intentionally requires an audited metadata CSV. It never infers a
subject, palm, or session identifier from a filename because those conventions
must be verified against the licensed dataset release.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

REQUIRED_FIELDS = {"image_id", "subject_id", "palm_id", "session_id"}


def read_metadata(path):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not REQUIRED_FIELDS.issubset(rows[0]):
        raise ValueError(f"Metadata must contain {sorted(REQUIRED_FIELDS)}.")
    cleaned = []
    for row in rows:
        item = {field: row[field].strip() for field in REQUIRED_FIELDS}
        if not all(item.values()):
            raise ValueError(f"Blank required metadata value: {row}")
        image = Path(item["image_id"])
        if image.is_absolute() or ".." in image.parts:
            raise ValueError(f"image_id must be a safe relative path: {item['image_id']}")
        cleaned.append(item)
    if len({row["image_id"] for row in cleaned}) != len(cleaned):
        raise ValueError("image_id must be unique.")
    return cleaned


def records_for_partition(records, split, partition):
    subjects = set(split["identities"][partition])
    selected = [record for record in records if record["subject_id"] in subjects]
    if {record["subject_id"] for record in selected} != subjects:
        raise ValueError("Split references subject IDs absent from metadata.")
    return selected


def _sample(candidates, count, rng):
    candidates = list(candidates)
    rng.shuffle(candidates)
    return candidates[:min(count, len(candidates))]


def build_pair_manifest(records, protocol, seed=2026, genuine_pairs_per_palm=20, impostor_pairs=10000, session_one="1", session_two="2"):
    """Build deterministic protocol-A or B pairs from audited metadata.

    A uses pairs within `session_one`; B uses session-one enrolment against
    session-two query images. All impostors are from different subjects, so
    opposite palms of one subject are excluded by construction.
    """
    protocol = protocol.upper()
    if protocol not in {"A", "B"}: raise ValueError("protocol must be 'A' or 'B'.")
    rng = random.Random(seed)
    if protocol == "A":
        enrolment = [r for r in records if r["session_id"] == session_one]
        groups = defaultdict(list)
        for record in enrolment: groups[(record["subject_id"], record["palm_id"])].append(record)
        genuine_candidates = []
        for group in groups.values():
            genuine_candidates.extend((a, b) for a, b in combinations(sorted(group, key=lambda x: x["image_id"]), 2))
        impostor_left, impostor_right = enrolment, enrolment
    else:
        first = [r for r in records if r["session_id"] == session_one]
        second = [r for r in records if r["session_id"] == session_two]
        first_by_palm, second_by_palm = defaultdict(list), defaultdict(list)
        for record in first: first_by_palm[(record["subject_id"], record["palm_id"])].append(record)
        for record in second: second_by_palm[(record["subject_id"], record["palm_id"])].append(record)
        genuine_candidates = [(a, b) for key in first_by_palm.keys() & second_by_palm.keys() for a in first_by_palm[key] for b in second_by_palm[key]]
        impostor_left, impostor_right = first, second
    if not genuine_candidates: raise ValueError(f"No genuine candidates for protocol {protocol}; check sessions and palm metadata.")
    # Cap within each palm to avoid a palm with many images dominating the protocol.
    by_palm = defaultdict(list)
    for pair in genuine_candidates: by_palm[(pair[0]["subject_id"], pair[0]["palm_id"])].append(pair)
    genuine = [pair for candidates in by_palm.values() for pair in _sample(candidates, genuine_pairs_per_palm, rng)]
    impostor_candidates = [(a, b) for a in impostor_left for b in impostor_right if a["subject_id"] != b["subject_id"]]
    if not impostor_candidates: raise ValueError("No different-subject impostor candidates.")
    impostor = _sample(impostor_candidates, impostor_pairs, rng)
    pairs = []
    for left, right in genuine:
        pairs.append({"left_image_id": left["image_id"], "right_image_id": right["image_id"], "label": 1, "left_subject_id": left["subject_id"], "right_subject_id": right["subject_id"]})
    for left, right in impostor:
        pairs.append({"left_image_id": left["image_id"], "right_image_id": right["image_id"], "label": 0, "left_subject_id": left["subject_id"], "right_subject_id": right["subject_id"]})
    return {"protocol": protocol, "seed": seed, "session_one": session_one, "session_two": session_two, "genuine_pairs": len(genuine), "impostor_pairs": len(impostor), "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description="Create a deterministic Protocol A or B pair manifest.")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--partition", default="test", choices=("train", "val", "test"))
    parser.add_argument("--protocol", required=True, choices=("A", "B", "a", "b"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--session-one", default="1")
    parser.add_argument("--session-two", default="2")
    parser.add_argument("--genuine-pairs-per-palm", type=int, default=20)
    parser.add_argument("--impostor-pairs", type=int, default=10000)
    args = parser.parse_args()
    records = records_for_partition(read_metadata(args.metadata), json.loads(Path(args.split).read_text()), args.partition)
    manifest = build_pair_manifest(records, args.protocol, args.seed, args.genuine_pairs_per_palm, args.impostor_pairs, args.session_one, args.session_two)
    Path(args.output).write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {args.output}: genuine={manifest['genuine_pairs']}, impostor={manifest['impostor_pairs']}")


if __name__ == "__main__": main()
