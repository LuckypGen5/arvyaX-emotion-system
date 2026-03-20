# EDGE_PLAN

## Goal

The assignment asks how this system can run on mobile or on-device and what tradeoffs are involved. citeturn570244view0

## Recommended deployment approach

For an on-device or mobile-first version, I would keep the same overall structure but optimize for simplicity:

1. lightweight text vectorizer
2. compact linear classifiers
3. rules-based decision engine
4. no external network dependency for core inference

## Why this current solution is edge-friendly

- TF-IDF + Logistic Regression is small compared with transformer models.
- Inference is fast on CPU.
- Rules engine is deterministic and tiny.
- No hosted API dependency.

## Practical deployment plan

### Option A: Mobile app with local model bundle
- package vectorizer + classifier weights with the app
- run inference locally after each user reflection
- use the rules engine to produce `what_to_do` and `when_to_do`

### Option B: Thin local service
- run a tiny local Python service on device or desktop
- app calls local endpoint
- easier to update model without changing UI code

## Latency expectations

With a linear text model and small metadata features, single-row inference should usually be very fast on CPU.

Expected behavior:
- text preprocessing: very fast
- vectorization: fast
- state/intensity prediction: fast
- rules engine: negligible

## Tradeoffs

### Pros
- private by default
- low latency
- works offline
- easy to explain and debug

### Cons
- weaker language understanding than a transformer
- TF-IDF cannot understand deep semantics as well
- may struggle with very novel phrasing or slang

## If I had more time

I would test two production variants:

### Variant 1: current linear model
Best for:
- smallest footprint
- fastest latency
- easiest deployment

### Variant 2: tiny local transformer or distilled encoder
Best for:
- better semantics
- better handling of subtle language

Tradeoff:
- larger model size
- more battery and memory use
- slower inference on low-end devices

## Robustness plan for production

- If input is too short -> raise `uncertain_flag`
- If metadata is missing -> impute and reduce confidence
- If text and metadata disagree strongly -> softer recommendation like `pause`, `grounding`, or `light_planning`
- If confidence is too low -> avoid aggressive actions like `deep_work`

## Product recommendation

For a wellness product, I would start with the lightweight local version because it is:
- safer
- cheaper
- private
- easier to monitor

Then I would upgrade the modeling only after collecting real usage feedback.

