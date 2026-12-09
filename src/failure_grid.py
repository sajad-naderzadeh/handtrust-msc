"""CLI for diagnostic false-accept and false-reject grids from scored manifests."""
import argparse
import json
from pathlib import Path

try:
    from .failures import save_failure_grid, select_failures
except ImportError:
    from failures import save_failure_grid, select_failures


def main():
    parser = argparse.ArgumentParser(description="Render selected false accepts/rejects; never use this for model selection.")
    parser.add_argument("--scored-manifest", required=True); parser.add_argument("--root", required=True)
    parser.add_argument("--threshold", required=True, type=float); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--corruption", choices=("brightness", "contrast", "blur", "noise", "jpeg", "rotate", "translate"))
    parser.add_argument("--level", type=int, choices=(1, 2, 3)); parser.add_argument("--seed", type=int, default=2026); args = parser.parse_args()
    if (args.corruption is None) != (args.level is None): raise ValueError("--corruption and --level must be supplied together.")
    data = json.loads(Path(args.scored_manifest).read_text())
    pairs = data.get("pairs", [])
    if not pairs or any("score" not in pair for pair in pairs):
        raise ValueError("scored-manifest must come from evaluate.py --manifest.")
    scores = [pair["score"] for pair in pairs]
    output = Path(args.output_dir)
    for kind in ("false_accept", "false_reject"):
        selected = select_failures(pairs, scores, args.threshold, kind, args.limit)
        made = save_failure_grid(args.root, selected, output / f"{kind}.png", f"{kind.replace('_', ' ').title()} diagnostic grid", query_corruption=args.corruption, level=args.level, seed=args.seed)
        print(f"{kind}: {len(selected)} selected" + ("" if made else " (none)"))


if __name__ == "__main__": main()
