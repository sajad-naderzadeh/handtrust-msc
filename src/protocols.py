"""Leakage-aware, metadata-driven pair manifests for HandTrust MSc protocols.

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
        if "identity_unit" in row:
            item["identity_unit"] = row["identity_unit"].strip()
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
    identities = set(split["identities"][partition])
    field = "palm_id" if split.get("splitting_unit") == "palm" else "subject_id"
    selected = [record for record in records if record[field] in identities]
    if {record[field] for record in selected} != identities:
        raise ValueError(f"Split references {field} values absent from metadata.")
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


def build_enrolment_query_manifest(records, protocol, seed=2026, reference_choices=5, genuine_queries_per_reference=5, impostor_subjects_per_reference=5, session_one="1", session_two="2"):
    """Create the benchmark's repeated, enrolment/query-based pair manifest.

    Each row has a clean left-side enrolment. In Protocol D consumers corrupt
    only the right-side query denoted by ``corrupt_query_only``. A physical palm
    contributes up to `reference_choices` distinct session-1 references rather
    than treating all within-palm image pairs as interchangeable.
    """
    protocol = protocol.upper()
    if protocol not in {"A", "B", "D"}: raise ValueError("protocol must be 'A', 'B', or 'D'.")
    rng = random.Random(seed)
    session_one_records = [r for r in records if r["session_id"] == session_one]
    query_session = session_two if protocol == "B" else session_one
    query_records = [r for r in records if r["session_id"] == query_session]
    enrolments, queries = defaultdict(list), defaultdict(list)
    for record in session_one_records: enrolments[(record["subject_id"], record["palm_id"])].append(record)
    for record in query_records: queries[(record["subject_id"], record["palm_id"])].append(record)
    pairs, enrolment_rows = [], []
    for palm_key in sorted(enrolments):
        subject_id, palm_id = palm_key
        genuine_pool = queries.get(palm_key, [])
        if protocol in {"A", "D"} and len(enrolments[palm_key]) < 2:
            continue
        if protocol == "B" and not genuine_pool:
            continue
        reference_pool = sorted(enrolments[palm_key], key=lambda r: r["image_id"])
        rng.shuffle(reference_pool)
        for choice, reference in enumerate(reference_pool[:reference_choices]):
            same_palm = [candidate for candidate in genuine_pool if candidate["image_id"] != reference["image_id"]]
            selected_genuine = _sample(same_palm, genuine_queries_per_reference, rng)
            if not selected_genuine:
                continue
            impostor_by_subject = defaultdict(list)
            for candidate in query_records:
                if candidate["subject_id"] != subject_id:
                    impostor_by_subject[candidate["subject_id"]].append(candidate)
            subject_choices = _sample(sorted(impostor_by_subject), impostor_subjects_per_reference, rng)
            selected_impostor = [rng.choice(sorted(impostor_by_subject[other], key=lambda r: r["image_id"])) for other in subject_choices]
            enrolment_id = f"{subject_id}:{palm_id}:{choice}"
            enrolment_rows.append({"enrolment_id": enrolment_id, "image_id": reference["image_id"], "subject_id": subject_id, "palm_id": palm_id, "session_id": session_one})
            for query in selected_genuine:
                pairs.append({"enrolment_id": enrolment_id, "left_image_id": reference["image_id"], "right_image_id": query["image_id"], "label": 1, "left_subject_id": subject_id, "right_subject_id": subject_id, "corrupt_query_only": protocol == "D"})
            for query in selected_impostor:
                pairs.append({"enrolment_id": enrolment_id, "left_image_id": reference["image_id"], "right_image_id": query["image_id"], "label": 0, "left_subject_id": subject_id, "right_subject_id": query["subject_id"], "corrupt_query_only": protocol == "D"})
    if not pairs: raise ValueError("No eligible enrolment/query pairs; audit image counts and session metadata.")
    return {"protocol": protocol, "seed": seed, "session_one": session_one, "query_session": query_session, "reference_choices_max": reference_choices, "genuine_queries_max": genuine_queries_per_reference, "impostor_subjects_max": impostor_subjects_per_reference, "enrolments": enrolment_rows, "pairs": pairs, "genuine_pairs": sum(pair["label"] for pair in pairs), "impostor_pairs": sum(not pair["label"] for pair in pairs)}


def main():
    parser = argparse.ArgumentParser(description="Create a deterministic Protocol A or B pair manifest.")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--partition", default="test", choices=("train", "val", "test"))
    parser.add_argument("--protocol", required=True, choices=("A", "B", "D", "a", "b", "d"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--session-one", default="1")
    parser.add_argument("--session-two", default="2")
    parser.add_argument("--genuine-pairs-per-palm", type=int, default=20)
    parser.add_argument("--impostor-pairs", type=int, default=10000)
    parser.add_argument("--pair-policy", choices=("enrolment", "all_pairs"), default="enrolment")
    parser.add_argument("--reference-choices", type=int, default=5)
    parser.add_argument("--genuine-queries-per-reference", type=int, default=5)
    parser.add_argument("--impostor-subjects-per-reference", type=int, default=5)
    args = parser.parse_args()
    split = json.loads(Path(args.split).read_text())
    records = records_for_partition(read_metadata(args.metadata), split, args.partition)
    if args.pair_policy == "enrolment":
        manifest = build_enrolment_query_manifest(records, args.protocol, args.seed, args.reference_choices, args.genuine_queries_per_reference, args.impostor_subjects_per_reference, args.session_one, args.session_two)
    else:
        manifest = build_pair_manifest(records, args.protocol, args.seed, args.genuine_pairs_per_palm, args.impostor_pairs, args.session_one, args.session_two)
    manifest["splitting_unit"] = split.get("splitting_unit", "unknown")
    if manifest["splitting_unit"] == "palm":
        manifest["scope_note"] = "Palm-disjoint protocol: public Tongji release lacks a subject-to-two-palms mapping."
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {args.output}: genuine={manifest['genuine_pairs']}, impostor={manifest['impostor_pairs']}")


if __name__ == "__main__": main()
