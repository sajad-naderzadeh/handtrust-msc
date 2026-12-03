from src.protocols import build_pair_manifest


def _records():
    return [
        {"image_id": f"s{subject}/p{palm}/session{session}/{image}.png", "subject_id": f"s{subject}", "palm_id": f"p{palm}", "session_id": str(session)}
        for subject in ("1", "2", "3") for palm in ("L", "R") for session in (1, 2) for image in ("a", "b")
    ]


def test_protocol_a_uses_only_session_one_and_different_subject_impostors():
    manifest = build_pair_manifest(_records(), "A", seed=4, genuine_pairs_per_palm=1, impostor_pairs=6)
    assert manifest["genuine_pairs"] == 6
    for pair in manifest["pairs"]:
        assert "/session1/" in pair["left_image_id"] and "/session1/" in pair["right_image_id"]
        if pair["label"] == 0: assert pair["left_subject_id"] != pair["right_subject_id"]


def test_protocol_b_crosses_sessions_and_keeps_same_palm_for_genuine():
    manifest = build_pair_manifest(_records(), "B", seed=4, genuine_pairs_per_palm=1, impostor_pairs=6)
    for pair in manifest["pairs"]:
        assert "/session1/" in pair["left_image_id"] and "/session2/" in pair["right_image_id"]
        if pair["label"] == 1:
            assert pair["left_subject_id"] == pair["right_subject_id"]
            assert pair["left_image_id"].split("/")[1] == pair["right_image_id"].split("/")[1]
        else:
            assert pair["left_subject_id"] != pair["right_subject_id"]


def test_pair_manifests_are_deterministic():
    assert build_pair_manifest(_records(), "B", seed=44, impostor_pairs=5) == build_pair_manifest(_records(), "B", seed=44, impostor_pairs=5)
