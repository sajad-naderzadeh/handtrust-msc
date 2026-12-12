import csv
import json

from PIL import Image
from src.datasets import PalmDataset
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


def test_metadata_can_split_by_palm_without_claiming_subject_identity(tmp_path):
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("image_id,subject_id,palm_id,session_id\na.png,proxy_a,palm_a,1\nb.png,proxy_b,palm_b,1\n")
    identities, _ = metadata_identities(metadata, splitting_unit="palm")
    assert identities == {"palm_a": ["a.png"], "palm_b": ["b.png"]}


def test_metadata_dataset_filters_to_development_session_and_palm_labels(tmp_path):
    root = tmp_path / "rois"; metadata = tmp_path / "metadata.csv"; split_file = tmp_path / "split.json"
    records = []
    for subject in ("a", "b"):
        for palm in ("L", "R"):
            for session in ("1", "2"):
                image_id = f"{subject}/{palm}/{session}.png"
                path = root / image_id; path.parent.mkdir(parents=True, exist_ok=True); Image.new("L", (8, 8)).save(path)
                records.append({"image_id": image_id, "subject_id": subject, "palm_id": palm, "session_id": session})
    with metadata.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "subject_id", "palm_id", "session_id"]); writer.writeheader(); writer.writerows(records)
    split_file.write_text(json.dumps({"identities": {"train": ["a", "b"]}, "files": {"a": [], "b": []}}))
    dataset = PalmDataset(root, split_file, "train", metadata_file=metadata, sessions=["1"], label_unit="palm")
    assert len(dataset) == 4
    assert len(dataset.label_map) == 4
    assert {row["session_id"] for row in dataset.sample_metadata} == {"1"}
