import csv

from src.splits import make_split, metadata_identities


def test_split_is_disjoint_and_deterministic():
    identities = {f"person_{i:02d}": [f"person_{i:02d}/session_1/{j}.png" for j in range(6)] for i in range(12)}
    first = make_split(identities, seed=17)
    second = make_split(identities, seed=17)
    assert first == second
    groups = [set(first["identities"][name]) for name in ("train", "val", "test")]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
    assert set.union(*groups) == set(identities)


def test_metadata_uses_subject_not_palm_as_splitting_unit(tmp_path):
    metadata = tmp_path / "metadata.csv"
    with metadata.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "subject_id", "palm_id", "session_id"])
        writer.writeheader()
        for subject in ("a", "b", "c"):
            for palm in ("L", "R"):
                writer.writerow({"image_id": f"{subject}/{palm}/1/a.png", "subject_id": subject, "palm_id": palm, "session_id": "1"})
                writer.writerow({"image_id": f"{subject}/{palm}/2/a.png", "subject_id": subject, "palm_id": palm, "session_id": "2"})
    identities, _ = metadata_identities(metadata)
    assert set(identities) == {"a", "b", "c"}
    assert all(len(images) == 4 for images in identities.values())
