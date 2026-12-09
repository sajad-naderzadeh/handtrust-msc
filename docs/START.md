# Start here

## What the researcher must provide

1. Supervisor feedback on the English proposal and the bounded MSc scope.
2. Lawful Tongji/TJU access plus confirmation of permitted research use,
   storage, and publication of derived results.
3. An audit of the licensed release proving the `subject_id`, `palm_id`, and
   `session_id` mapping. Do not send images or identifying metadata to Git.
4. A literature evidence matrix for closely related Tongji, cross-session,
   metric-learning, and augmentation work.

## What the codebase can do before data arrive

- generate subject-disjoint splits from audited metadata;
- generate deterministic Protocol A/B pair manifests;
- validate leakage conditions using synthetic tests;
- prepare draft protocol, training-arm configs, and statistical helpers.

## Stop conditions

Do not train or evaluate on a test split until the audit, validation-only
pilot, protocol freeze, and dated Git tag are complete. Do not use session 2
for tuning, threshold selection, or defining a hypothesis.
