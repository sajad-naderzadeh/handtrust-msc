# HandTrust MSc

Reproducible palmprint verification benchmark with robustness and reliability analysis for the HandTrust MSc project.

> This is an evaluation baseline, not a proposed method. It makes no claim of state-of-the-art performance. Populate reported numbers only after running the specified experiments.

## Questions

1. How well does a standard embedding model verify identity on identity-disjoint splits?
2. How much does performance drop under controlled image corruptions and on an unseen dataset?
3. Do model scores predict errors, and does abstention reduce risk?

## Data and scope

The core study uses an audited Tongji/TJU contactless-palmprint release. Dataset B is optional, cross-dataset testing only and never receives fine-tuning. Verify the current licence, consent constraints, and intended-use conditions directly with the data owner before extracting or running a dataset. No raw data, audited metadata, split manifests, or pair manifests are versioned here; see [data/README.md](data/README.md).

The expected input is a pre-cropped palm ROI arranged by identity (optional session subfolders). Split generation creates a seed-pinned JSON manifest with disjoint identities. If session separation is required by the selected dataset, arrange sessions explicitly and extend the split policy before running; do not silently mix them across evaluation roles.

Before any split, use only a dataset-owner-verified mapping—not filename guesses—to create the local metadata CSV and preflight it:

```bash
python src/audit_data.py --root data/ROI --metadata private/tongji_audit.csv \
  --output private/tongji_audit_report.json
```

The report contains aggregate counts and failed checks, but does not establish
the semantics of a supplied mapping; retain its source and licence evidence in
the literature/data audit.

For the documented Tongji release, make a local palm/session ledger first:

```bash
python src/prepare_tongji_index.py --root data/ROI --output private/tongji_palm_index.csv
```

The ledger establishes the documented 10-images-per-palm and matched-session
layout only. It deliberately has no `subject_id`: do not fabricate it by
pairing adjacent palms. Join a dataset-owner-verified subject mapping before
creating the required subject-disjoint split.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/splits.py --root data/dataset_a --output data/splits/dataset_a_seed2026.json --seed 2026
python src/train.py --config configs/triplet.yaml
python src/evaluate.py --config configs/triplet.yaml
```

For the actual MSc matrix use the six independent files in `configs/matrix/` (Triplet/ArcFace × control/photometric/geometric); repeat each with the three locked seeds. Outputs are written to `results/<experiment>/`:

- `metrics.json`: EER, FNMR at FMR 1% and 0.1%, calibration (ECE/Brier), score- and quality-based risk–coverage, corruption rows, and cross-dataset result.
- `corruptions.csv`: EER and ΔEER for each corruption and severity 1–3.
- `det.png` and `scores.png`: DET and genuine/impostor score distributions.

## Protocol

- **Model:** ImageNet-pretrained ResNet-18 with a 128-dimensional L2-normalised embedding and cosine similarity.
- **Loss comparison:** batch-hard Triplet versus ArcFace angular-margin classification.
- **Splits:** identity-disjoint, deterministic seed, stored manifest. Do not tune threshold, calibrator, or model on test pairs.
- **Training selection:** batch-hard Triplet uses deterministic P×K batches (default 8 identities × 4 images). The best checkpoint is selected by validation EER; each run records its resolved config, git hash, device, and training history.
- **Verification:** sampled genuine/impostor pairs, EER, FNMR@FMR=1%, and FNMR@FMR=0.1%.
- **Robustness:** seven controlled synthetic corruptions at three severities. `ΔEER` uses clean test EER as the reference.
- **Reliability:** Platt or isotonic calibration fitted only on validation pairs; ECE and Brier on test. The default calibration set has balanced genuine/impostor pairs and its reported probability is conditional on that sampling prevalence—it is not a deployment probability. Risk–coverage rejects pairs nearest an EER-derived validation threshold.

The default quality proxy is available in `src/reliability.py` (variance of Laplacian) for a separate low-quality-rejection analysis. Any claim that rejection improves performance must report both retained coverage and risk, and should include failure cases.

## Fixed protocol evaluation and analysis

After the data audit, generate fixed subject-disjoint manifests with
`src/protocols.py`; then score only their declared enrolment/query pairs:

```bash
# Clean Protocol A/B model evaluation (the second manifest is validation-only).
python src/evaluate.py --config configs/matrix/triplet_control.yaml \
  --manifest data/pairs/test_a.json --validation-manifest data/pairs/val_a.json

# Primary Protocol D: clean enrolment; only query is corrupted.
python src/evaluate.py --config configs/matrix/triplet_control.yaml \
  --manifest data/pairs/test_d.json --validation-manifest data/pairs/val_a.json \
  --corruption blur --level 2

# Transparent no-training HOG anchor on the same manifest.
python src/classical_evaluate.py --root data/tongji --manifest data/pairs/test_a.json \
  --validation-manifest data/pairs/val_a.json --output results/hog/test_a.json
```

`src/analysis.py` creates a subject-cluster-bootstrap ΔEER and effect plot from
two scored manifest outputs. `src/hypotheses.py` applies the locked H1/H4
floor-gate and Holm correction; H2/H3 remain exploratory. Use
`src/failure_grid.py` only after the threshold is locked to make false-accept
and false-reject diagnostic grids. The protocol-freeze checklist and provenance
command are in [docs/PROTOCOL_FREEZE.md](docs/PROTOCOL_FREEZE.md); it must be
completed before any held-out A/B/D result is inspected.

`results/` is intentionally ignored because it can contain checkpoints and run artifacts. After a real, documented run, copy only selected figures with their result provenance to `docs/figures/` before embedding them in this README.

## Limitations

See [LIMITATIONS.md](LIMITATIONS.md). In particular, simulated corruptions are not real acquisition shifts, metadata-limited datasets do not support subgroup claims, and this project makes no health inference from hand imagery.
