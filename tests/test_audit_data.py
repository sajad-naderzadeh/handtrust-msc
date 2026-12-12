from pathlib import Path

from PIL import Image

from src.audit_data import audit_metadata


def test_audit_checks_metadata_paths_and_session_coverage(tmp_path):
    root = tmp_path / "roi"
    for session in ("1", "2"):
        path = root / f"session{session}" / "a.bmp"; path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (12, 10)).save(path)
    metadata = tmp_path / "audit.csv"
    metadata.write_text("image_id,subject_id,palm_id,session_id\nsession1/a.bmp,s1,L,1\nsession2/a.bmp,s1,L,2\n")
    report = audit_metadata(root, metadata)
    assert report["valid_for_split"]
    assert report["identity_unit"] == "subject"
    assert report["identities"] == 1
    assert report["images_per_session"] == {"1": 1, "2": 1}
