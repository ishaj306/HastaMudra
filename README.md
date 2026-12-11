# Hasta

Computer-vision recognition of **Kathak Hasta Mudras** — 52 classes across two
categories — with a learning mode that grades a performed single-hand gesture
against a measurable definition.

```
camera ─▶ hand detection ─▶ landmarks ─▶ features ─▶ classifier ─▶ mudra + Kathak use
                                  │
                    1 hand ───────┴─────── 2 hands
                       │                      │
              Asamyukta model         Samyukta model
              RIGHT / LEFT hand         BOTH HANDS
```

## Vocabulary

| Category | Hands | Count | Model |
|---|---|---|---|
| **Asamyukta Hasta** | single | 28 | `models/hasta_clf.joblib` |
| **Samyukta Hasta** | two | 24 | `models/hasta_samyukta_clf.joblib` |

The full list, with an editable Kathak *viniyoga* (use) for each, lives in
[hasta/hastas.py](hasta/hastas.py). The number of hands routes recognition
automatically: one hand → Asamyukta model, two hands → Samyukta model.

**Two hands are one mudra, not two.** A Samyukta hasta has its own feature
representation (each hand's shape *plus* how the hands are arranged relative to
each other) and its own classifier — it is never two independent single-hand
predictions. This is why it is a separate model and a separate dataset file,
trained separately.

## Status

- Verified end to end on synthetic data: `python -m hasta.selftest` passes all
  six checks (invariance, single-hand train/predict, handedness swap logic,
  two-hand train/predict).
- The original 8-class single-hand model and its CSV still load unchanged —
  the extension is additive.
- **No real Samyukta data yet, and only 8 of 28 Asamyukta classes recorded.**
  Collecting the rest is the work below. Every accuracy figure comes from your
  own recordings.

> **Work in progress.** The trained models and the collected datasets for all 52
> classes will be added here soon — I'm training the models and adding the data
> accordingly. Until then, treat this repo as the pipeline and the currently
> recorded subset only.

---

## Setup

```bash
pip install -r requirements.txt
```

```bash
python setup_model.py
```

Downloads the MediaPipe `hand_landmarker.task` bundle (mediapipe 1.0 removed the
old `mp.solutions.hands` API, so the model loads from disk). Then check the
plumbing without a camera:

```bash
python -m hasta.selftest
```

The same checks, plus tests that the committed single-hand model loads and
predicts, run under pytest (this is what CI runs; no camera and no downloaded
model needed):

```bash
pip install pytest
pytest -q
```

> **Model files are pickles.** `*.joblib` files are loaded with `joblib.load`,
> which can execute code. Only pass `--model` / `--samyukta-model` files that
> you trained yourself or got from a source you trust.

Every command prints a few MediaPipe startup lines to stderr (`oneDNN custom
operations are on`, `Feedback manager requires a model...`). They come from its
C++ layer and cannot be turned off. Ignore them.

---

## Step 0 — Calibrate handedness (once per camera)

```bash
python -m hasta.calibrate_hand
```

Raise your **physical right hand**; the tool measures how MediaPipe labels it on
your camera and writes the correction to `.hasta.json`. After this, your right
hand reads **RIGHT HAND** everywhere.

Why it exists: the preview is selfie-mirrored, and MediaPipe's handedness
convention depends on mirroring and varies by build — on this one it reports the
*opposite* hand, which is why the old data came out almost all "Left". The
correction is applied only to the **reported label**; it never touches the
features, so recognition accuracy is identical either way. (Default is "swap
on", which is already correct for the camera this was built against — calibrate
to be sure.)

---

## Step 1 — Collect

Single-hand, one hand at a time so left and right stay cleanly separated:

```bash
python -m hasta.collect --subject isha --hasta pataka --hand right
python -m hasta.collect --subject isha --hasta pataka --hand left
```

Two-hand:

```bash
python -m hasta.collect --category samyukta --subject isha --hasta anjali
```

`SPACE` records, `[` / `]` move between mudras *in the chosen category*, `q`
saves. The tool warns and refuses to record when the detected hand side does not
match `--hand`, or when both hands are not visible for a Samyukta capture.

**Move while recording** — distance, wrist rotation, position in frame. And
record more than one person: `--subject` is what makes the evaluation in Step 2
honest. Single-hand data lands in `data/landmarks.csv`, two-hand in
`data/landmarks_samyukta.csv`.

## Step 2 — Train (retrain after every collection session)

```bash
python -m hasta.train                       # single-hand (Asamyukta)
python -m hasta.train --category samyukta    # two-hand (Samyukta)
```

A model only knows the classes present when it was trained, so **collecting new
data does not update the model — you must retrain.** Each run compares five
classifiers, picks the best by grouped cross-validation, and reports the number
that matters (see below). Outputs go to `reports/` (`_samyukta` suffix for the
two-hand run).

## Step 3 — Recognise

```bash
python -m hasta.realtime            # live: routes 1-hand vs 2-hand automatically
python -m hasta.realtime --learn    # learning mode (single-hand)
python -m hasta.predict photo.jpg --show
```

The live panel shows **MUDRA · TYPE (Asamyukta/Samyukta) · HAND(S)
(Right/Left/Both) · CONFIDENCE · KATHAK USE**. Learning mode names a single-hand
mudra and ticks off each requirement as you get it right.

---

## Evaluation: the one rule

**Do not report a single accuracy number.** With more than one subject, training
runs **leave-one-subject-out** — train on some people, test on a person the model
has never seen — and that is the headline. A model scoring 0.99 within-subject
and 0.55 across subjects has learned *hands*, not *mudras*. With one subject,
`train.py` prints a warning and labels its own score untrustworthy. Confusion
matrices (text + `reports/confusion_*.png`) show which mudras get mixed up.

## How the features work

Single-hand features remove everything that isn't the pose — position (relative
to wrist), size (÷ palm length), camera angle (rotated into a hand-built frame),
and left/right (mirrored to a common chirality). 119 columns: canonicalised
coordinates plus joint angles, extension ratios, fingertip distances, and splay
angles. Two-hand features are the two single-hand shape vectors (224 columns)
plus a 12-column inter-hand block — separation, relative palm orientation,
closest fingertip approach — measured from image landmarks because MediaPipe's
world landmarks are centred per hand and share no origin.

## Cultural note

The Kathak *use* descriptions in `hastas.py` are editable reference text, marked
`verified=False`. They are context-dependent and vary between gharanas, gurus and
texts — treat them as a starting point to edit against your own syllabus, not
doctrine, and do not let a language model rewrite them. This is a practice aid,
not a substitute for a guru, and one computational classification does not
represent every Kathak tradition.

## Layout

```
hasta/
  config.py        paths, model URLs, handedness setting
  hastas.py        52 classes (28 Asamyukta + 24 Samyukta) + Kathak uses
  landmarks.py     MediaPipe wrapper; physical_side() handedness correction
  features.py      single-hand (119) and two-hand pair (236) features
  dataset.py       single + two-hand CSV IO
  collect.py       webcam collection: --category, --hand
  calibrate_hand.py  one-time handedness calibration -> .hasta.json
  ingest.py        labelled image folder -> single-hand features
  train.py         --category asamyukta|samyukta, LOSO evaluation
  recognizer.py    Recognizer + SamyuktaRecognizer + load_recognizers()
  feedback.py      geometric grading for single-hand learning mode
  predict.py       single-image CLI (routes 1 vs 2 hands)
  realtime.py      live camera + learning mode
  selftest.py      synthetic end-to-end check (six checks)
data/    landmarks.csv, landmarks_samyukta.csv, images/
models/  hand_landmarker.task, hasta_clf.joblib
         (+ hasta_samyukta_clf.joblib once the two-hand model is trained)
tests/   pytest suite (wraps the self-test, model loading)
reports/ metrics*.json, confusion_*.png
```

## Not built yet

Geometric learning-mode requirements exist for the original 10 single-hand
mudras (the other 18, and all Samyukta, still recognise and display — they just
are not graded in learning mode until requirements are added in
[hasta/feedback.py](hasta/feedback.py)). Also deferred: Gemini explanations,
web/mobile UI, temporal sequence models. First make the 52-class classifier work
on people it has never seen.
