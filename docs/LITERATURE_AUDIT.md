# Literature evidence audit — required before protocol freeze

This repository contains no claimed literature result until an entry below has
been checked against the original paper and its dataset documentation.  Record
negative findings and access restrictions as carefully as positive evidence.

1. Search the exact dataset/release name and confirm its licence, consent and
   permitted academic-use scope.
2. Verify whether `subject_id`, `palm_id`, session/capture labels and the ROI
   definition are documented for the exact release obtained.
3. For each close baseline, record the split unit, whether left/right palms
   were treated as separate identities, sessions used for development/testing,
   score threshold provenance, and all tuning on target data.
4. Classify each result as directly comparable, partially comparable, or not
   comparable. Do not transfer headline accuracy across different protocols.
5. Have the supervisor review the completed matrix before changing
   `protocol.md` from draft or running Protocol B/D.

The structured blank matrix is [`literature_evidence_matrix.csv`](literature_evidence_matrix.csv).
