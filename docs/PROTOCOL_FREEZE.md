# Protocol freeze gate

Do **not** create a tag today. Freeze only after the validation-only pilot and
literature/data audit are approved. This prevents Session 2 or held-out test
results from affecting choices.

Required local-only inputs:

- completed and reviewed data audit CSV;
- subject-disjoint split JSON and validation/test A/B/D pair manifests;
- the six final loss × augmentation configs;
- pilot decision for training budget, `delta`, floor gate and bootstrap count;
- supervisor approval reference.

Create a provenance record (paths are examples):

```bash
python src/freeze_protocol.py \
  --audit private/tongji_audit.csv \
  --split data/splits/tongji_subject_seed2026.json \
  --validation-manifest data/pairs/val_a.json \
  --test-manifest data/pairs/test_a.json --test-manifest data/pairs/test_b.json --test-manifest data/pairs/test_d.json \
  --config configs/matrix/triplet_control.yaml --config configs/matrix/triplet_photometric.yaml --config configs/matrix/triplet_geometric.yaml \
  --config configs/matrix/arcface_control.yaml --config configs/matrix/arcface_photometric.yaml --config configs/matrix/arcface_geometric.yaml \
  --approval-id SUPERVISOR-APPROVAL-YYYY-MM-DD \
  --output private/protocol_lock.json
```

Review the generated record, commit it only if it contains no restricted
metadata, then make an annotated tag, for example:

```bash
git tag -a protocol-v1 -m "HandTrust MSc held-out protocol frozen"
git push origin protocol-v1
```

The tag is evidence that the inputs were locked; it does not make the study
valid by itself.
