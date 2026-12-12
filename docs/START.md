# Start here

## What the researcher must provide

1. Supervisor feedback on the English proposal and the bounded MSc scope.
2. Lawful Tongji/TJU access plus confirmation of permitted research use,
   storage, and publication of derived results.
3. An audit of the licensed release proving the `palm_id` and `session_id`
   mapping. The available Tongji release is palm-disjoint because it does not
   provide a subject-to-two-palms mapping. Do not send images or identifying
   metadata to Git.
4. A literature evidence matrix for closely related Tongji, cross-session,
   metric-learning, and augmentation work.

## What the codebase can do before data arrive

- generate palm- or subject-disjoint splits from audited metadata;
- generate deterministic Protocol A/B pair manifests;
- validate leakage conditions using synthetic tests;
- prepare draft protocol, training-arm configs, and statistical helpers.

## Current engineering status

Palm/session metadata loading, enrolment/query manifest construction,
three-arm training transforms, HOG anchoring, protocol statistics, and a
palm-disjoint Tongji split plus A/B/D manifests are implemented. The next
step is a validation-only training pilot; no test manifest is used for it.

## Stop conditions

Do not train or evaluate on a test split until the audit, validation-only
pilot, protocol freeze, and dated Git tag are complete. Do not use session 2
for tuning, threshold selection, or defining a hypothesis.
