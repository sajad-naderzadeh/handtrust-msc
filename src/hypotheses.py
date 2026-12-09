"""Apply locked H1/H4 decision rules to bootstrap result JSON files."""
import argparse
import json
from pathlib import Path

try:
    from .statistics import confirmatory_decisions
except ImportError:
    from statistics import confirmatory_decisions


def main():
    parser = argparse.ArgumentParser(description="Apply pre-locked H1/H4 gates; H2/H3 remain exploratory.")
    parser.add_argument("--h1-triplet", required=True); parser.add_argument("--h1-arcface", required=True); parser.add_argument("--h4", required=True)
    parser.add_argument("--delta", required=True, type=float); parser.add_argument("--floor-gate", required=True, type=float); parser.add_argument("--output", required=True)
    args = parser.parse_args()
    load = lambda path: json.loads(Path(path).read_text())
    decision = confirmatory_decisions(load(args.h1_triplet), load(args.h1_arcface), load(args.h4), delta=args.delta, floor_gate=args.floor_gate)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True); Path(args.output).write_text(json.dumps(decision, indent=2)); print(json.dumps(decision, indent=2))


if __name__ == "__main__": main()
