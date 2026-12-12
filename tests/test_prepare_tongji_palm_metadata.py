from src.prepare_tongji_palm_metadata import palm_proxy_metadata


def test_palm_proxy_metadata_is_explicitly_palm_level(tmp_path):
    for session in ("1", "2"):
        directory = tmp_path / f"session{session}"; directory.mkdir()
        for number in range(1, 21): (directory / f"{number:05d}.bmp").touch()
    rows = palm_proxy_metadata(tmp_path, per_session=20, images_per_palm=10)
    assert rows[0]["subject_id"] == rows[0]["palm_id"] == "palm_001"
    assert rows[0]["identity_unit"] == "palm"
    assert rows[0]["subject_mapping_status"] == "not_available_in_public_release"
