# ArvyaX Emotion Intelligence System

## Overview

This project builds a real-world emotion intelligence system that:

* understands user emotion from messy, real-world text
* predicts emotional intensity
* decides what action the user should take and **when**

The system is designed to be **practical, interpretable, and safe**, not just accurate.

---

## System Pipeline

User Text → Preprocessing → Emotion Model → Intensity Predictor → Decision Engine → Action + Timing

---

## Approach

### 1. Emotion Detection

* TF-IDF vectorization for text representation
* Logistic Regression for classification
* Handles noisy, unstructured input (typos, short text, informal language)

---

### 2. Intensity Prediction (Hybrid Logic)

Instead of a pure ML model, a hybrid scoring approach is used:

* keyword signals → "very", "extremely", "cannot"
* urgency phrases → "overwhelmed", "too much"
* punctuation patterns → "!" indicates intensity
* fallback logic for neutral cases

This improves interpretability and keeps behavior predictable.

---

### 3. Decision Engine (Core Component)

A rule-based system that:

* maps **state + intensity + context (stress, energy, time)** → action
* assigns timing: `now`, `within_15_min`, `later_today`, `tonight`
* prioritizes **low-risk, safe, and simple actions**

Examples:

* overwhelmed + high intensity → immediate breathing
* calm + night → journaling
* restless + high energy → movement

---

## Key Features

* Confidence score for predictions
* Uncertainty flag for unreliable inputs
* Context-aware recommendations (uses metadata)
* Safe fallback actions for edge cases
* Human-readable supportive messages

---

## Example

Input:
"I feel extremely overwhelmed and tired"

Output:

* State: overwhelmed
* Intensity: High
* Action: box_breathing
* Timing: now

---

## Challenges

* Intensity prediction is subjective and harder than classification
* Data is noisy and inconsistent
* Short or conflicting text reduces confidence
* Balancing helpful vs overwhelming suggestions

---

## Error Handling & Safety

* Low confidence → uncertainty flag triggered
* Missing metadata handled gracefully
* Safe fallback actions used for unknown states
* System avoids aggressive or harmful recommendations

---

## Improvements (Future Work)

* Train a dedicated ML model for intensity prediction
* Use contextual embeddings (BERT/transformers)
* Personalize recommendations using user history
* Add feedback loop for continuous learning

---

## How to Run

```bash
pip install -r requirements.txt
python main.py --train data/train.xlsx --test data/test.xlsx
```

---

## Final Note

This system focuses on **decision quality, interpretability, and safety**, rather than only maximizing accuracy — aligning with real-world AI product design.
