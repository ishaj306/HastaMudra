# HastaMudra 🪷

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![MediaPipe Tasks](https://img.shields.io/badge/MediaPipe-Tasks_1.0+-00C0FF.svg)](https://developers.google.com/mediapipe)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Author](https://img.shields.io/badge/Author-ishaj306-purple.svg)](https://github.com/ishaj306)

**HastaMudra** is a computer-vision and machine-learning framework for recognizing classical Kathak hand gestures (*Asamyukta Hastas*), complete with an interactive, real-time learning mode that provides instant geometric feedback and posture grading against formal biomechanical definitions.

---

## 🌟 Key Highlights

- **Invariant Feature Pipeline**: Automatically eliminates variations in camera distance (scale), hand position (translation), wrist angle (3D rotation), and chirality (left vs. right hand mirroring).
- **119-Dimensional Hand Descriptor**: Combines canonicalised 3D landmark coordinates, 15 joint bend angles, finger extension & curl ratios, pairwise fingertip distances, and inter-finger spread angles.
- **Honest Grouped Evaluation**: Implements **Leave-One-Subject-Out (LOSO)** validation and `StratifiedGroupKFold` cross-validation to prevent subject-leakage and measure genuine generalization across unseen hands.
- **Model Comparison**: Benchmarks Random Forest, Calibrated Support Vector Machines (SVM), K-Nearest Neighbors (KNN), Logistic Regression, and Decision Trees.
- **Interactive Learning & Tutoring Mode**: Real-time webcam feedback that individually evaluates each finger's posture (extended, folded, touching, separated) to guide learners toward correct execution.
- **Dataset Collection & Ingestion Tools**: Built-in CLI tools for webcam recording (`hasta.collect`) and batch processing of existing labelled image datasets (`hasta.ingest`).

---

## 🏗️ Architecture & Pipeline

```
┌─────────────────┐     ┌──────────────────────┐     ┌────────────────────────┐
│  Camera Frame / │ ──▶ │ MediaPipe Hand Tasks │ ──▶ │  21 3D World Landmarks │
│   Input Image   │     │  (Landmark Detector) │     │     (Metric Units)     │
└─────────────────┘     └──────────────────────┘     └────────────────────────┘
                                                                  │
                                                                  ▼
┌─────────────────┐     ┌──────────────────────┐     ┌────────────────────────┐
│ Classification  │ ◀── │  ML Classifiers      │ ◀── │ Canonical Invariant    │
│  & Feedback     │     │  (RF / SVM / KNN...) │     │ Feature Vector (119-D) │
└─────────────────┘     └──────────────────────┘     └────────────────────────┘
```

### The Invariant Geometric Pipeline

Raw 2D/3D coordinates from computer-vision detectors vary wildly based on how the performer stands relative to the camera. `hasta/features.py` eliminates these nuisance variables:

| Nuisance Variable | Method of Removal |
|---|---|
| **Translation (Position)** | Expressed relative to the wrist origin $(0, 0, 0)$. |
| **Scale (Distance / Hand Size)** | Normalized by the palm length ($\|\text{wrist} \to \text{middle knuckle}\|$). |
| **3D Rotation (Camera Angle)** | Rotated into an orthonormal coordinate system defined by the hand itself. |
| **Chirality (Handedness)** | Left hands are reflected across the sagittal palm plane onto standard right hands. |

---

## 📜 Supported Hastas (Asamyukta Hastas)

Version 1 includes ten fundamental single-hand gestures (*Asamyukta Hastas*):

| Hasta | Display Name | Physical Configuration | Confusable Pairs |
|---|---|---|---|
| `pataka` | **Pataka** | All 4 fingers extended and joined together; thumb bent touching index base. Palm flat. | Tripataka, Ardhachandra |
| `tripataka` | **Tripataka** | Like Pataka, but ring finger is bent down. Index, middle, and little fingers extended. | Pataka, Ardhapataka |
| `ardhapataka` | **Ardhapataka** | Ring and little fingers bent down; index and middle fingers extended together. | Tripataka, Kartarimukha |
| `kartarimukha` | **Kartarimukha** | Index and middle fingers extended and separated (scissors shape); ring and little folded. | Ardhapataka |
| `mayura` | **Mayura** | Tip of ring finger touches tip of thumb; index, middle, and little fingers extended. | Katakamukha |
| `ardhachandra` | **Ardhachandra** | All 4 fingers extended together; thumb stretched outward forming a crescent. | Pataka |
| `mushti` | **Mushti** | All 4 fingers folded into the palm; thumb pressed across them (closed fist). | Shikhara, Kapittha |
| `shikhara` | **Shikhara** | Like Mushti (fist), but thumb raised vertically upright. | Mushti, Kapittha |
| `kapittha` | **Kapittha** | Like Shikhara, but index finger bent over pressing the tip of the raised thumb. | Shikhara, Katakamukha |
| `katakamukha` | **Katakamukha** | Tips of index and middle fingers meet thumb tip; ring and pinky extended and slightly curved. | Kapittha, Mayura |

---

## 🚀 Getting Started

### 1. Prerequisites & Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/ishaj306/HastaMudra.git
cd HastaMudra
pip install -r requirements.txt
```

### 2. Download the MediaPipe Landmarker Model

MediaPipe 1.0+ requires the official `hand_landmarker.task` file. Download it with the included setup script (~7.5 MB):

```bash
python setup_model.py
```

### 3. Run Self-Tests

Verify the complete math pipeline, CSV serialization, model training, and invariant coordinate transformations using procedural synthetic skeletons (no camera required):

```bash
python -m hasta.selftest
```

---

## 💻 Workflow & CLI Usage

### Step 1: Collect Data

To build an honest dataset, record multiple subjects. The `--subject` argument groups samples to ensure cross-subject evaluation:

```bash
# Capture 150 frames of Pataka for subject 'isha'
python -m hasta.collect --subject isha --hasta pataka --samples 150
```

**Controls**:
- `SPACE` — Start / pause recording
- `[` / `]` — Cycle through Hastas
- `q` — Save and quit

> **Tip**: While recording, vary your distance, rotate your wrist, and move around the frame to capture natural variation.

#### Ingesting Pre-Existing Photos
If you have folders of images arranged as `data/images/<hasta_name>/*.jpg`:

```bash
python -m hasta.ingest --subject dataset_v1
```

---

### Step 2: Train & Evaluate Classifiers

Train models, run group-stratified cross-validation, and perform Leave-One-Subject-Out (LOSO) testing:

```bash
# Benchmark all models (Random Forest, SVM, KNN, Logistic Regression, Decision Tree)
python -m hasta.train

# Force a specific model architecture (e.g. Random Forest)
python -m hasta.train --model rf

# Include camera-relative orientation features
python -m hasta.train --use-orientation
```

Training exports:
- `models/hasta_clf.joblib`: Serialized trained pipeline
- `reports/metrics.json`: Detailed classification report and F1-scores
- `reports/confusion_cv.png` & `reports/confusion_loso.png`: Confusion matrices

---

### Step 3: Real-Time Recognition & Learning Mode

#### Standard Live Classifier
Launch live recognition with your webcam:

```bash
python -m hasta.realtime
```

#### Interactive Tutoring / Learning Mode
In Learning Mode, the application displays target Hastas, inspects each finger geometrically, and shows tick marks or correction hints until the pose is held accurately:

```bash
python -m hasta.realtime --learn
```

```
LEARNING MODE — Target: TRIPATAKA
  [✔] index extended
  [✔] middle extended
  [✘] ring is extended, should be folded
  [✔] pinky extended
  [✔] thumb bent
```

**Live Controls**:
- `l` — Toggle between Normal and Learning modes
- `n` — Skip to next Hasta in learning mode
- `q` — Quit

#### Single Image Prediction
Predict a single image from the command line:

```bash
python -m hasta.predict path/to/photo.jpg --show
```

---

## 📁 Repository Structure

```
HastaMudra/
├── hasta/
│   ├── __init__.py        # Package initialization & versioning
│   ├── config.py          # Paths, model URLs, and constants
│   ├── hastas.py          # Hasta definitions, categories & cultural metadata
│   ├── landmarks.py       # MediaPipe HandLandmarker wrapper
│   ├── features.py        # 119-D invariant feature extraction & canonical framing
│   ├── dataset.py         # Dataset schema and CSV read/write utilities
│   ├── collect.py         # Interactive webcam dataset collector
│   ├── ingest.py          # Bulk image directory feature extractor
│   ├── train.py           # Model training, LOSO evaluation & metrics reporting
│   ├── recognizer.py      # Runtime model loader and probability inference
│   ├── feedback.py        # Geometric posture grading for learning mode
│   ├── predict.py         # Single image prediction CLI
│   ├── realtime.py        # Real-time webcam GUI & learning overlay
│   └── selftest.py        # End-to-end synthetic validation suite
├── data/
│   ├── images/            # Directory for raw training images (<hasta>/*.jpg)
│   └── landmarks.csv      # Extracted 119-D feature dataset with subject labels
├── models/
│   ├── hand_landmarker.task # MediaPipe landmark model (fetched via setup_model.py)
│   └── hasta_clf.joblib   # Trained scikit-learn classifier pipeline
├── reports/               # Evaluation metrics (JSON) & confusion matrix plots
├── requirements.txt       # Python dependencies
├── setup_model.py         # Model download helper script
├── LICENSE                # MIT License
└── README.md              # Project documentation
```

---

## 📊 Evaluation Principles

> **The Golden Rule**: *Never evaluate hand gesture recognition on a single random split.*

Because consecutive frames of the same person are strongly correlated, random train/test splits lead to artificially high accuracy (>99%) while failing completely on new users. 

`HastaMudra` requires subject-aware validation:
1. **`StratifiedGroupKFold`**: Ensures that all samples from any given subject stay entirely within either train or test folds.
2. **Leave-One-Subject-Out (LOSO)**: Trains on $N-1$ subjects and tests on the remaining unseen subject, guaranteeing real-world generalization metrics.

---

## 🏛️ Cultural Context

Hand gestures (*Hastas* or *Mudras*) form the core communicative vocabulary of classical Indian dances such as Kathak and Bharatanatyam, documented in foundational texts like the *Natya Shastra* and *Abhinaya Darpana*. 

In this repository, the mechanical configurations in `hastas.py` describe the physical hand shapes for machine learning classification. Cultural meanings vary across Gharanas (traditions) and lineages. Every entry is open for collaborative refinement with dance gurus and practitioners.

---

## 👤 Author

- **ishaj306** ([GitHub Profile](https://github.com/ishaj306))

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.