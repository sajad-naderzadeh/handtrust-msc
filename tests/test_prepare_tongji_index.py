from pathlib import Path

from src.prepare_tongji_index import tongue_palm_rows


def test_tongji_index_uses_ten_consecutive_images_per_palm_and_matches_sessions(tmp_path):
    for session in ("1", "2"):
        directory = tmp_path / f"session{session}"; directory.mkdir()
        for number in range(1, 21): (directory / f"{number:05d}.bmp").touch()
    rows = tongue_palm_rows(tmp_path, per_session=20, images_per_palm=10)
    assert rows[0] == {"image_id": "session1/00001.bmp", "palm_id": "palm_001", "session_id": "1", "capture_index_within_palm": "1"}
    assert rows[9]["palm_id"] == "palm_001"
    assert rows[10]["palm_id"] == "palm_002"
    assert rows[20]["palm_id"] == "palm_001"
