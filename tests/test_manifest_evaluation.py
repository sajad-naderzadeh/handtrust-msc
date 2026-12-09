import pytest

from src.evaluate import manifest_role_plan


def _manifest(protocol="A"):
    return {"protocol": protocol, "pairs": [{"left_image_id": "a.png", "right_image_id": "b.png", "label": 1}, {"left_image_id": "a.png", "right_image_id": "c.png", "label": 0}]}


def test_manifest_plan_keeps_reference_and_query_roles_separate():
    plan = manifest_role_plan(_manifest())
    assert plan["enrolment_ids"] == ["a.png"]
    assert plan["query_ids"] == ["b.png", "c.png"]
    assert not plan["corrupt_query_only"]


def test_only_protocol_d_can_apply_query_corruption():
    with pytest.raises(ValueError): manifest_role_plan(_manifest("A"), "blur", 1)
    assert manifest_role_plan(_manifest("D"), "blur", 1)["corrupt_query_only"]
