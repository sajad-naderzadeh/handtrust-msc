"""Create a provenance record once the validation-only protocol is approved.

This tool cannot certify a study by itself: it refuses to run without an
explicit approval identifier and only records the exact inputs supplied.
Tagging is deliberately a separate Git command after this record is reviewed.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def digest(path):
    path = Path(path)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description="Record the approved HandTrust MSc protocol inputs before held-out testing.")
    parser.add_argument("--protocol", default="protocol.md"); parser.add_argument("--audit", required=True)
    parser.add_argument("--split", required=True); parser.add_argument("--validation-manifest", required=True)
    parser.add_argument("--test-manifest", action="append", required=True, help="Repeat for A, B, and D manifests.")
    parser.add_argument("--config", action="append", required=True, help="Repeat for all six loss × arm configs.")
    parser.add_argument("--approval-id", required=True, help="Supervisor/meeting approval reference; not free text.")
    parser.add_argument("--output", required=True); args = parser.parse_args()
    paths = [args.protocol, args.audit, args.split, args.validation_manifest, *args.test_manifest, *args.config]
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing: raise FileNotFoundError("Missing freeze inputs: " + ", ".join(missing))
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    if dirty: raise RuntimeError("Refuse to freeze a dirty working tree; commit or stash intended changes first.")
    record = {
        "project": "HandTrust MSc", "status": "frozen_pending_git_tag", "approval_id": args.approval_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_hash,
        "inputs": {"protocol": digest(args.protocol), "audit": digest(args.audit), "split": digest(args.split),
                   "validation_manifest": digest(args.validation_manifest), "test_manifests": [digest(path) for path in args.test_manifest],
                   "configs": [digest(path) for path in args.config]},
        "next_step": "Review this record, then create an annotated Git tag before running held-out Protocol A/B/D.",
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(record, indent=2))
    print(f"Wrote {output}. Review it, then tag this commit manually.")


if __name__ == "__main__": main()
