"""Train and honestly evaluate the Hasta classifier.

    python -m hasta.train                 # compare models, keep the best
    python -m hasta.train --model rf      # force one model
    python -m hasta.train --use-orientation

Evaluation follows the rule in the project brief: never report a single
accuracy number. When the dataset contains more than one subject, the headline
score is **leave-one-subject-out** -- train on some people, test on a person
the model has never seen. A model that scores 0.99 within-subject and 0.55
across subjects has learned hands, not Hastas.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config, dataset
from .features import FEATURE_COLUMNS, PAIR_COLUMNS, SHAPE_COLUMNS
from .hastas import display

MIN_SAMPLES_PER_CLASS = 15


def build_models(seed: int) -> dict[str, Pipeline]:
    return {
        "rf": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=1, n_jobs=-1,
                class_weight="balanced", random_state=seed)),
        ]),
        # SVC has no calibrated probabilities of its own (and `probability=True`
        # is deprecated), so wrap it -- realtime.py averages probabilities.
        "svm": Pipeline([
            ("scale", StandardScaler()),
            ("clf", CalibratedClassifierCV(
                SVC(C=10.0, gamma="scale", class_weight="balanced", random_state=seed),
                ensemble=False)),
        ]),
        "knn": Pipeline([
            ("scale", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance")),
        ]),
        "logreg": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, C=1.0,
                                       class_weight="balanced", random_state=seed)),
        ]),
        "tree": Pipeline([
            ("clf", DecisionTreeClassifier(min_samples_leaf=3,
                                           class_weight="balanced", random_state=seed)),
        ]),
    }


# --------------------------------------------------------------------------
def check_dataset(df: pd.DataFrame) -> None:
    counts = df["label"].value_counts()
    print("\nSamples per class")
    for label, n in counts.sort_index().items():
        flag = "  <-- thin" if n < MIN_SAMPLES_PER_CLASS else ""
        print(f"  {display(str(label)):<16} {n}{flag}")

    subjects = sorted(df["subject"].astype(str).unique())
    print(f"\nSubjects: {len(subjects)}  ({', '.join(subjects)})")
    if len(subjects) < 2:
        print(
            "\n  WARNING: only one subject in the dataset.\n"
            "  Every score below is within-subject and will overstate real accuracy.\n"
            "  Record at least one more person before believing any number here."
        )
    if len(counts) < 2:
        raise SystemExit("Need at least two classes to train.")


def print_scores(name: str, y_true, y_pred, labels) -> dict:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"\n{name}")
    print(f"  accuracy {acc:.3f}   macro-F1 {macro_f1:.3f}")
    print(classification_report(y_true, y_pred, labels=labels,
                                zero_division=0, digits=3))
    return {"accuracy": float(acc), "macro_f1": float(macro_f1)}


def print_confusion(y_true, y_pred, labels) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    width = max(len(l) for l in labels) + 1
    head = " " * (width + 2) + " ".join(f"{l[:4]:>5}" for l in labels)
    print("Confusion matrix (rows = actual, cols = predicted)")
    print(head)
    for label, row in zip(labels, cm):
        print(f"  {label:<{width}}" + " ".join(f"{v:>5}" for v in row))
    return cm


def save_confusion_plot(cm: np.ndarray, labels, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    normalised = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(labels), 1 + 0.6 * len(labels)))
    ax.imshow(normalised, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), [display(l) for l in labels], rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), [display(l) for l in labels])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if normalised[i, j] < 0.6 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nConfusion matrix image -> {path}")


# --------------------------------------------------------------------------
def leave_one_subject_out(model: Pipeline, X, y, groups, labels, suffix="") -> dict:
    """The number that actually matters. Requires >= 2 subjects."""
    splitter = LeaveOneGroupOut()
    per_subject: dict[str, float] = {}
    all_true, all_pred = [], []

    for train_idx, test_idx in splitter.split(X, y, groups):
        held_out = str(groups[test_idx][0])
        if len(np.unique(y[train_idx])) < 2:
            continue
        fitted = model.fit(X[train_idx], y[train_idx])
        pred = fitted.predict(X[test_idx])
        per_subject[held_out] = float(accuracy_score(y[test_idx], pred))
        all_true.extend(y[test_idx])
        all_pred.extend(pred)

    print("\n--- Leave-one-subject-out (generalisation to an unseen person) ---")
    for subject, acc in sorted(per_subject.items()):
        print(f"  held out {subject:<14} accuracy {acc:.3f}")

    scores = print_scores("Pooled across all held-out subjects", all_true, all_pred, labels)
    cm = print_confusion(all_true, all_pred, labels)
    save_confusion_plot(cm, labels, config.REPORT_DIR / f"confusion_loso{suffix}.png")
    return {"per_subject": per_subject, **scores}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the Hasta classifier.")
    parser.add_argument("--category", default="asamyukta",
                        choices=["asamyukta", "samyukta"],
                        help="single-hand (asamyukta) or two-hand (samyukta) model")
    parser.add_argument("--csv", default=None,
                        help="defaults to the CSV for the chosen category")
    parser.add_argument("--model", default="auto",
                        choices=["auto", "rf", "svm", "knn", "logreg", "tree"])
    parser.add_argument("--use-orientation", action="store_true",
                        help="asamyukta only: add camera-relative palm orientation features")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None,
                        help="defaults to the model path for the chosen category")
    args = parser.parse_args()

    samyukta = args.category == "samyukta"
    csv_path = args.csv or (config.SAMYUKTA_CSV if samyukta else config.LANDMARK_CSV)
    out_path = args.out or (config.SAMYUKTA_CLASSIFIER_PATH if samyukta
                            else config.CLASSIFIER_PATH)

    suffix = "" if args.category == "asamyukta" else "_samyukta"
    print(f"Category: {args.category}")
    df = dataset.load_pair(csv_path) if samyukta else dataset.load(csv_path)
    check_dataset(df)

    if samyukta:
        columns = PAIR_COLUMNS
    else:
        columns = FEATURE_COLUMNS if args.use_orientation else SHAPE_COLUMNS
    X = df[columns].to_numpy(dtype=np.float32)
    y = df["label"].astype(str).to_numpy()
    groups = df["subject"].astype(str).to_numpy()
    labels = sorted(np.unique(y).tolist())
    multi_subject = len(np.unique(groups)) > 1

    print(f"\nFeature block: {len(columns)} columns "
          f"({'shape + orientation' if args.use_orientation else 'shape only'})")

    # ---- model selection ------------------------------------------------
    models = build_models(args.seed)
    candidates = models if args.model == "auto" else {args.model: models[args.model]}

    if multi_subject:
        n_splits = min(5, len(np.unique(groups)))
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
        cv_kwargs = {"groups": groups}
        cv_name = f"grouped {n_splits}-fold (subjects never span a fold)"
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        cv_kwargs = {}
        cv_name = "stratified 5-fold (single subject -- optimistic)"

    print(f"\nCross-validation: {cv_name}")
    cv_scores: dict[str, float] = {}
    for name, model in candidates.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring="f1_macro",
                                 n_jobs=-1, **cv_kwargs)
        cv_scores[name] = float(scores.mean())
        print(f"  {name:<8} macro-F1 {scores.mean():.3f} +/- {scores.std():.3f}")

    best_name = max(cv_scores, key=cv_scores.get)
    best_model = candidates[best_name]
    print(f"\nSelected: {best_name}")

    # ---- held-out test set ----------------------------------------------
    stratify = y if min(np.bincount(np.unique(y, return_inverse=True)[1])) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=stratify)
    fitted = best_model.fit(X_train, y_train)
    holdout = print_scores(
        f"Held-out random split ({len(y_test)} samples)",
        y_test, fitted.predict(X_test), labels)
    cm = print_confusion(y_test, fitted.predict(X_test), labels)
    save_confusion_plot(cm, labels, config.REPORT_DIR / f"confusion_holdout{suffix}.png")

    loso = leave_one_subject_out(best_model, X, y, groups, labels, suffix) if multi_subject else None
    if loso is None:
        print("\n--- Leave-one-subject-out skipped: only one subject in the dataset ---")

    # ---- final fit on everything, then save ------------------------------
    final = build_models(args.seed)[best_name].fit(X, y)
    metadata = {
        "model": best_name,
        "category": args.category,
        "feature_columns": columns,
        "classes": labels,
        "n_samples": int(len(y)),
        "subjects": sorted(set(groups.tolist())),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cv_macro_f1": cv_scores,
        "holdout": holdout,
        "loso": loso,
    }
    joblib.dump({"pipeline": final, "metadata": metadata}, out_path)
    (config.REPORT_DIR / f"metrics{suffix}.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved model -> {out_path}")
    print(f"Saved metrics -> {config.REPORT_DIR / f'metrics{suffix}.json'}")

    headline = loso["macro_f1"] if loso else holdout["macro_f1"]
    kind = "unseen-person macro-F1" if loso else "within-subject macro-F1 (not trustworthy)"
    print(f"\nHeadline: {kind} = {headline:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
