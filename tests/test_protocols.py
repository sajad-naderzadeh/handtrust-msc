from src.protocols import build_enrolment_query_manifest, build_pair_manifest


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


def test_enrolment_manifest_excludes_reference_from_session_one_genuine_queries():
    manifest = build_enrolment_query_manifest(_records(), "A", seed=8, reference_choices=2, genuine_queries_per_reference=5, impostor_subjects_per_reference=2)
    assert all(pair["left_image_id"] != pair["right_image_id"] for pair in manifest["pairs"] if pair["label"] == 1)
    assert all(pair["left_subject_id"] != pair["right_subject_id"] for pair in manifest["pairs"] if not pair["label"])
    assert all(not pair["corrupt_query_only"] for pair in manifest["pairs"])


def test_protocol_d_keeps_enrolment_clean_and_marks_only_query_for_corruption():
    manifest = build_enrolment_query_manifest(_records(), "D", seed=8, reference_choices=1, genuine_queries_per_reference=1, impostor_subjects_per_reference=2)
    assert manifest["query_session"] == "1"
    assert all(pair["corrupt_query_only"] for pair in manifest["pairs"])
