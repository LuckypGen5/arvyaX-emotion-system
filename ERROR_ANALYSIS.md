# ERROR_ANALYSIS

This file is written so you can directly discuss failure modes in the interview.

## Why failures happen in this task

The assignment itself says the inputs are noisy, short, vague, sometimes contradictory, and may contain conflicting signals or imperfect labels. citeturn570244view0

Because of that, the hardest mistakes usually come from:

1. ambiguous text
2. conflicting metadata vs text
3. very short reflections
4. weak or noisy face emotion hints
5. reflections where the user improved a little but still carries distress

## How to use this file

After running the pipeline, open:

- `output/failure_cases.csv`

Pick the 10 exported validation failures and discuss them in this format.

---

## Failure case template

### Case 1
- **Input summary:**
- **True emotional_state:**
- **Predicted emotional_state:**
- **True intensity:**
- **Predicted intensity:**
- **Why the model failed:**
- **What signal confused it:**
- **How I would improve it:**

Repeat the same structure for 10 cases.

---

## Strong analysis points you can say

### 1) Ambiguous text
Examples like `ok session`, `still off`, `not much change`, or `kinda calm` are hard because the language is weak and underspecified.

Likely effect:
- lower confidence
- confusion between `neutral`, `calm`, and `mixed`

Improvement:
- collect more examples of short reflections
- add better short-text uncertainty handling
- optionally abstain or route uncertain cases to a softer recommendation

### 2) Contradictory inputs
Some rows say things like:
- calmer on the surface but busy underneath
- better and not better at the same time
- split between calm and tension

Likely effect:
- model confusion between `mixed`, `restless`, and `calm`
- intensity errors because both positive and negative words appear

Improvement:
- explicit contradiction detector
- ordinal model with label smoothing
- sample weighting for conflicted reflections

### 3) Metadata-text mismatch
The text may sound calm but metadata may show high stress or low energy.

Likely effect:
- wrong intensity despite correct state
- wrong recommendation timing

Improvement:
- feature interaction model
- confidence penalty for conflicting modalities
- train a separate disagreement detector between text and metadata

### 4) Very short inputs
Very short inputs contain too little information.

Likely effect:
- unstable state predictions
- overreliance on metadata

Improvement:
- stronger fallback policy
- uncertainty flag more aggressively
- ask for one more sentence in production

### 5) Noisy labels
Some examples may sit between two emotions even for a human annotator.

Likely effect:
- model appears wrong even when prediction is reasonable

Improvement:
- relabel a subset
- allow secondary state distribution
- use soft labels instead of hard labels

## What I would improve next

1. Calibrate probabilities using temperature scaling or isotonic calibration.
2. Try a stronger but still local model such as linear SVM for state + calibrated probabilities.
3. Add a dedicated ordinal model for intensity.
4. Build a text/metadata disagreement score.
5. Add rule overrides for extreme stress + low sleep cases.

