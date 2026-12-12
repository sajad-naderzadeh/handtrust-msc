# HandTrust MSc protocol draft v0.1

**Status:** draft for literature audit, supervisor review, and a validation-only
pilot. This is not a preregistration and must not be described as frozen until
the audit steps below are complete and a dated Git tag has been created.

## Scope and decision rule

The core is a palm-disjoint Tongji/TJU contactless-palmprint benchmark. It
estimates the relative effects of loss choice, capture session, and controlled
query-image corruption. It does not propose a new architecture, make health
inferences, or establish deployment readiness.

The primary core consists of Triplet and ArcFace on the same ResNet-18
backbone, Protocols A/B/D, and three training arms (control, photometric,
geometric). PolyU II is a conditional replication only; other datasets are not
part of the core.

## Required data audit

Before any run, create a local-only metadata CSV with:

```text
image_id,subject_id,palm_id,session_id
```

Confirm in writing from the licensed release that `palm_id` separates physical
palms, session labels are correct, and ROI images and intended research use are
permitted. The public Tongji release does not expose a mapping from each two
palms to a subject; this study therefore does not make a person-level claim.
Raw images, metadata, split
manifests, and pair manifests remain untracked.

## Locked only after the validation-only pilot

The following must be dated and committed before any held-out Protocol A/B/D
evaluation: metadata audit result; subject split; pair manifests; enrolment
seeds; augmentation grid; model-tuning budget; FMR=1% operating point;
bootstrap design; H1-H4 decision criteria; practical margin delta; and floor
gate. Session 2 must not influence these choices.

## Palm split and training

Split by `palm_id`. Training, validation, model selection, calibration, and
the FMR=1% threshold use session 1 only. ResNet-18 produces a 128-dimensional
L2-normalised embedding. Triplet uses P×K sampling; ArcFace trains only on
training identities and discards its classification head at verification.

Every arm uses the same palms, image size, pretraining, tuning budget, seed
set, and session-1 validation data. The minimum planned grid is two losses ×
three arms × three seeds. A validation-only runtime/statistics pilot may reduce
or revise this grid before it is frozen.

## Pair and enrolment policy

For each physical palm, choose one clean session-1 enrolment image at a time.
Repeat evaluation with up to five deterministic, distinct enrolment choices;
use every eligible reference when fewer than five exist. A reference image is
excluded from same-session genuine queries. For each reference, include at
most five genuine queries and one image from at most five different impostor
palms. Pair manifests are identical for losses and arms. Because the public
release does not map two palms to subjects, same-person cross-palm impostors
cannot be identified or excluded.

- **A, within-session:** clean session-1 enrolment versus separate clean
  session-1 queries.
- **B, cross-session:** the same clean session-1 enrolment versus session-2
  queries. The model and threshold remain unchanged.
- **D, corruption:** clean session-1 enrolment versus corrupted copies of the
  same session-1 queries used by A. Only the query is corrupted in the primary
  analysis; corrupting both sides is sensitivity-only.

## Training arms and corruption taxonomy

| Arm | Training-time corruption | Held-out families |
| --- | --- | --- |
| A — Control | none | all seven |
| B — Photometric | brightness, contrast at levels 1–2 | quality, geometric |
| C — Geometric | rotation, translation at levels 1–2 | photometric, quality |

Quality means Gaussian blur, Gaussian noise, and JPEG compression. Severity 3
is not used in augmentation. Exact severity values are in
`configs/protocol_tongji_v1.yaml`. Every random image transformation is seeded
from image ID, family, severity, and run seed.

## Planned analysis

The main reported outcome is EER, with FNMR at the validation-selected
FMR=1% threshold and realised test FMR. FNMR at FMR=0.1% is exploratory.
Paired uncertainty uses a palm-cluster bootstrap; repeated enrolments and
training seeds are not treated as independent people. H1 tests cross-session
change per loss; H2/H3 are exploratory corruption/augmentation comparisons;
H4 compares session shift with the absolute clean loss difference only after a
validation-defined practical margin and floor gate have been frozen.

The implementation weights a genuine pair by its resampled palm multiplicity
and a different-palm impostor pair by the product of both multiplicities. This
is an explicit approximation for dyadic pair dependence and will be retained
in the methods/limitations text.
