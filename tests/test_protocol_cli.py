import json
import subprocess
import sys


def test_protocol_cli_creates_a_missing_output_directory(tmp_path):
    metadata = tmp_path / "metadata.csv"
    rows = [
        f"s{subject}/p{palm}/session{session}/{image}.png,s{subject},p{palm},{session}"
        for subject in (1, 2, 3) for palm in ("L", "R") for session in (1, 2) for image in ("a", "b")
    ]
    metadata.write_text("image_id,subject_id,palm_id,session_id\n" + "\n".join(rows) + "\n")
    split = {"splitting_unit": "subject", "identities": {"test": ["s1", "s2", "s3"]}}
    split_path = tmp_path / "split.json"; split_path.write_text(json.dumps(split))
    output = tmp_path / "new" / "pairs.json"
    subprocess.run([sys.executable, "src/protocols.py", "--metadata", str(metadata), "--split", str(split_path), "--protocol", "A", "--output", str(output)], check=True)
    assert json.loads(output.read_text())["protocol"] == "A"
