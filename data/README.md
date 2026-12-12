# Data

No biometric images are committed to this repository. Obtain each dataset directly
from its owner and comply with its current licence, consent, retention, and access
requirements before use. This project does not provide a downloader because the
candidate datasets have different access procedures and terms.

Access check (reviewed 26 November 2026; confirm again at request time):

- [IIT Delhi Touchless Palmprint v1](https://www4.comp.polyu.edu.hk/~csajaykr/IITD/Database_Palm.htm) is provided to researchers after an online application and email confirmation; commercial use and redistribution are prohibited.
- [PolyU-IITD Contactless Palmprint v3](https://www4.comp.polyu.edu.hk/~csajaykr/palmprint3.htm) requires an application and a licence signed by an authorised institutional representative. Approval is not automatic; commercial use, redistribution, and publishing images have restrictions.
- CASIA and Tongji should be treated as registration/request-access datasets unless their current owner supplies written terms that say otherwise. Do not infer a data licence from a GitHub helper repository or a paper.

The baseline is designed to work with either permitted pair (for example IITD v1
as A and PolyU-IITD v3 as B); this is a deployment choice, not an endorsement
that the datasets share consent scope or that they may be redistributed.

## HandTrust MSc Tongji execution: palm-disjoint metadata

The public Tongji release documents 600 palm classes, ten images per palm per
session, and matching filenames across sessions. It does not provide a public
subject-to-two-palms mapping. For the current reproducible benchmark, create a
local, explicit **palm-disjoint** metadata file and never call it a
subject-disjoint protocol:

```bash
python src/prepare_tongji_palm_metadata.py --root data/ROI --output private/tongji_palm_proxy_metadata.csv
python src/splits.py --metadata private/tongji_palm_proxy_metadata.csv --splitting-unit palm --output data/splits/tongji_palm_seed2026.json --seed 2026
```

## Subject-disjoint extension: audited metadata required

The MSc core expects Tongji/TJU with subject, palm, and session metadata. Do
not infer these identifiers from filenames. After confirming the release,
licence, and mapping with the dataset provider, create a local-only CSV:

```csv
image_id,subject_id,palm_id,session_id
relative/path/to/image.png,S001,L,1
relative/path/to/image.png,S001,L,2
```

`subject_id` is the splitting unit: both palms and every session for one
person must remain in exactly one train/val/test partition. `palm_id` is used
to form genuine pairs; it prevents treating a subject's left and right palms
as the same biometric. Generate a subject split and then the core manifests:

```bash
python src/splits.py --metadata data/tongji_metadata.csv --output data/splits/tongji_subject_seed2026.json --seed 2026
python src/protocols.py --metadata data/tongji_metadata.csv --split data/splits/tongji_subject_seed2026.json --protocol A --output data/pairs/tongji_A_test.json
python src/protocols.py --metadata data/tongji_metadata.csv --split data/splits/tongji_subject_seed2026.json --protocol B --output data/pairs/tongji_B_test.json
```

Pair manifests are local artifacts and are ignored by Git along with images.
Protocol A uses session 1 only. Protocol B matches session-1 enrolment to
session-2 query images, and excludes same-subject pairs from impostors.

## Generic fallback layout

Expected layout (sessions are optional):

```
data/dataset_a/<identity>/<image>
data/dataset_a/<identity>/<session>/<image>
data/dataset_b/<identity>/<image>
```

Images should be pre-cropped palm ROIs. Run `python src/splits.py --root
data/dataset_a --output data/splits/dataset_a_seed2026.json --seed 2026` after
checking the dataset licence and image layout.
