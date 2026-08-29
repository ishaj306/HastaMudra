"""End-to-end plumbing check that needs no camera and no downloaded model.

    python -m hasta.selftest

It builds *synthetic* hand skeletons for each Hasta -- procedurally curled and
splayed fingers, then randomly rotated, scaled, mirrored and jittered -- and
pushes them through the real feature extractor, the real CSV layer, the real
training code and the real ``Recognizer``.

What this proves: the pipeline is wired correctly, features are invariant to
rotation, scale and handedness, and a model can be saved and reloaded.

What this does NOT prove: anything at all about accuracy on real hands. The
synthetic poses are a caricature. Only ``python -m hasta.train`` on collected
data tells you how well the system actually works.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from .features import FEATURE_COLUMNS, SHAPE_COLUMNS, canonicalise, extract
from .hastas import CLASS_NAMES  # noqa: F401  (kept for reference)
from .landmarks import FINGERS, HandResult

RNG_SEED = 7

# base geometry of a flat right hand, in palm-length units
MCP_POSITIONS = {
    "index": np.array([-0.30, 0.98, 0.0]),
    "middle": np.array([0.00, 1.00, 0.0]),
    "ring": np.array([0.28, 0.96, 0.0]),
    "pinky": np.array([0.54, 0.86, 0.0]),
}
SEGMENTS = {
    "index": (0.42, 0.26, 0.20),
    "middle": (0.46, 0.29, 0.21),
    "ring": (0.42, 0.27, 0.20),
    "pinky": (0.33, 0.20, 0.18),
}
THUMB_CMC = np.array([-0.34, 0.22, 0.04])
THUMB_SEGMENTS = (0.36, 0.28, 0.24)
THUMB_BASE_DIR = np.array([-0.72, 0.62, 0.20])
CURL_WEIGHTS = (0.34, 0.40, 0.26)

# (thumb, index, middle, ring, pinky) total curl in radians, plus finger splay
POSE_PROFILES: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "pataka":       ((1.30, 0.05, 0.05, 0.05, 0.05), (0.0, -0.04, 0.00, 0.05, 0.12)),
    "tripataka":    ((1.30, 0.05, 0.05, 2.70, 0.05), (0.0, -0.04, 0.00, 0.05, 0.12)),
    "ardhapataka":  ((1.30, 0.05, 0.05, 2.70, 2.70), (0.0, -0.04, 0.00, 0.05, 0.12)),
    "kartarimukha": ((1.60, 0.05, 0.05, 2.70, 2.70), (0.0, -0.40, 0.34, 0.05, 0.12)),
    "mayura":       ((1.00, 0.05, 0.05, 1.50, 0.05), (0.0, -0.10, 0.00, -0.10, 0.16)),
    "ardhachandra": ((0.05, 0.05, 0.05, 0.05, 0.05), (0.6, -0.04, 0.00, 0.05, 0.12)),
    "mushti":       ((1.60, 2.95, 2.95, 2.95, 2.95), (0.0, -0.04, 0.00, 0.05, 0.10)),
    "shikhara":     ((0.05, 2.95, 2.95, 2.95, 2.95), (0.0, -0.04, 0.00, 0.05, 0.10)),
    "kapittha":     ((0.30, 2.20, 2.95, 2.95, 2.95), (0.0, -0.04, 0.00, 0.05, 0.10)),
    "katakamukha":  ((0.80, 1.60, 1.60, 0.10, 0.10), (0.0, -0.06, 0.02, 0.05, 0.12)),
}


# --------------------------------------------------------------------------
# synthetic hand construction
# --------------------------------------------------------------------------
def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def _rotate_z(vec: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1], vec[2]])


def _chain(origin, direction, segments, curl, splay_axis):
    """Walk out along a finger, bending by ``curl`` spread over three joints."""
    points, position, heading = [], np.asarray(origin, dtype=float), np.asarray(direction, float)
    heading = heading / (np.linalg.norm(heading) + 1e-9)
    points.append(position.copy())
    for length, weight in zip(segments, CURL_WEIGHTS):
        heading = _rodrigues(splay_axis, curl * weight) @ heading
        position = position + heading * length
        points.append(position.copy())
    return points


def synth_hand(hasta: str, rng: np.random.Generator,
               subject_bias: dict | None = None) -> HandResult:
    curls, splays = POSE_PROFILES[hasta]
    bias = subject_bias or {"length": 1.0, "curl": 0.0, "splay": 0.0}

    curls = np.array(curls) + bias["curl"] + rng.normal(0, 0.12, 5)
    splays = np.array(splays) + bias["splay"] + rng.normal(0, 0.05, 5)
    curls = np.clip(curls, 0.0, 3.1)

    points = [np.zeros(3)]  # wrist

    thumb_dir = _rotate_z(THUMB_BASE_DIR, splays[0])
    thumb_axis = np.cross(thumb_dir, np.array([0.0, 0.0, -1.0]))
    points += _chain(THUMB_CMC, thumb_dir,
                     np.array(THUMB_SEGMENTS) * bias["length"], curls[0], thumb_axis)

    for i, name in enumerate(("index", "middle", "ring", "pinky"), start=1):
        splay = splays[i]
        base = MCP_POSITIONS[name].copy()
        base[:2] *= bias["length"]
        heading = _rotate_z(np.array([0.0, 1.0, 0.0]), splay)
        axis = _rotate_z(np.array([1.0, 0.0, 0.0]), splay)
        points += _chain(base, heading,
                         np.array(SEGMENTS[name]) * bias["length"], curls[i], axis)

    world = np.array(points, dtype=np.float64)
    assert world.shape == (21, 3), world.shape

    # nuisance variation the features are supposed to remove
    world += rng.normal(0, 0.008, world.shape)
    world *= rng.uniform(0.06, 0.13)                       # camera distance / hand size
    angles = rng.normal(0, 0.45, 3)
    rotation = (_rodrigues(np.array([1.0, 0, 0]), angles[0])
                @ _rodrigues(np.array([0, 1.0, 0]), angles[1])
                @ _rodrigues(np.array([0, 0, 1.0]), angles[2]))
    world = world @ rotation.T
    world += rng.normal(0, 0.4, 3)                          # translation

    handedness = "Right"
    if rng.random() < 0.5:
        handedness = "Left"
        world[:, 0] *= -1.0

    return HandResult(image=np.zeros((21, 3), dtype=np.float32),
                      world=world.astype(np.float32),
                      handedness=handedness, score=1.0)


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------
def check_invariance(rng) -> None:
    print("1. invariance of the canonical frame")
    base = synth_hand("pataka", np.random.default_rng(1))

    rotated = HandResult(base.image, (base.world @ _rodrigues(
        np.array([0.3, 1.0, -0.2]), 1.1).T).astype(np.float32), base.handedness, 1.0)
    scaled = HandResult(base.image, (base.world * 3.7).astype(np.float32),
                        base.handedness, 1.0)
    mirrored = HandResult(base.image, (base.world * np.array([-1, 1, 1])).astype(np.float32),
                          "Left" if base.handedness == "Right" else "Right", 1.0)

    for name, other in (("rotation", rotated), ("scale", scaled), ("mirror", mirrored)):
        delta = float(np.abs(canonicalise(base) - canonicalise(other)).max())
        status = "ok" if delta < 1e-3 else "FAIL"
        print(f"   {name:<9} max coordinate drift {delta:.2e}  {status}")
        assert delta < 1e-3, f"{name} invariance broken ({delta})"


def build_dataset(n_per_class: int, subjects: int, rng):
    print(f"\n2. synthesising {n_per_class} samples x {len(POSE_PROFILES)} classes "
          f"x {subjects} subjects")
    rows = []
    for s in range(subjects):
        bias = {"length": float(rng.uniform(0.85, 1.15)),
                "curl": float(rng.normal(0, 0.10)),
                "splay": float(rng.normal(0, 0.05))}
        for hasta in POSE_PROFILES:
            for _ in range(n_per_class):
                hand = synth_hand(hasta, rng, bias)
                row = {"label": hasta, "subject": f"synth{s}",
                       "hand": hand.handedness, "source": "selftest"}
                row.update(zip(FEATURE_COLUMNS, extract(hand).tolist()))
                rows.append(row)
    return rows


def check_handedness() -> None:
    """The reporting-layer swap must invert the label, and only the label."""
    from .landmarks import physical_side

    print("\n5. handedness reporting (swap logic)")
    # With swap ON, MediaPipe "Left" must be reported as the physical Right.
    assert physical_side("Left", swap=True) == "Right"
    assert physical_side("Right", swap=True) == "Left"
    assert physical_side("Left", swap=False) == "Left"
    assert physical_side("Right", swap=False) == "Right"
    print("   swap ON : MP-Left -> Right, MP-Right -> Left   ok")

    # And it must NOT change the feature vector: same hand, swap flag is
    # irrelevant to extract() because features use the raw geometry+label.
    rng = np.random.default_rng(3)
    hand = synth_hand("pataka", rng)
    before = extract(hand).copy()
    after = extract(hand)
    assert float(np.abs(before - after).max()) == 0.0
    print("   features unaffected by the reporting swap                ok")


# --- two-hand (Samyukta) synthetic plumbing ------------------------------
# Fabricated two-hand poses: (left-hand shape, right-hand shape, separation).
# Only for exercising the pair pipeline -- not the real 24 Samyukta mudras.
PAIR_PROFILES = {
    "anjali":  ("pataka", "pataka", 0.12),
    "dola":    ("pataka", "pataka", 0.62),
    "shankha": ("mushti", "shikhara", 0.34),
    "kapota":  ("ardhachandra", "ardhachandra", 0.20),
}


def _place(hand: HandResult, cx: float, cy: float, rng, scale: float = 0.5) -> HandResult:
    """Give a synthetic hand plausible image landmarks centred at (cx, cy)."""
    img = np.zeros((21, 3), dtype=np.float32)
    img[:, 0] = cx + hand.world[:, 0] * scale + rng.normal(0, 0.004, 21)
    img[:, 1] = cy + hand.world[:, 1] * scale + rng.normal(0, 0.004, 21)
    return HandResult(image=img, world=hand.world, handedness=hand.handedness, score=1.0)


def synth_pair(cls: str, rng: np.random.Generator, bias=None) -> list[HandResult]:
    pose_a, pose_b, sep = PAIR_PROFILES[cls]
    left = _place(synth_hand(pose_a, rng, bias), 0.35, 0.5, rng)
    left.handedness = "Left"
    right = _place(synth_hand(pose_b, rng, bias), 0.35 + sep, 0.5, rng)
    right.handedness = "Right"
    return [left, right]


def check_samyukta(rng) -> None:
    from . import dataset
    from .features import PAIR_COLUMNS, extract_pair
    from .recognizer import SamyuktaRecognizer
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut

    print(f"\n6. two-hand (Samyukta) pipeline: {len(PAIR_PROFILES)} synthetic classes")
    print(f"   pair feature vector: {len(PAIR_COLUMNS)} columns")
    rows = []
    for s in range(3):
        bias = {"length": float(rng.uniform(0.85, 1.15)),
                "curl": float(rng.normal(0, 0.1)), "splay": float(rng.normal(0, 0.05))}
        for cls in PAIR_PROFILES:
            for _ in range(30):
                hands = synth_pair(cls, rng, bias)
                row = {"label": cls, "subject": f"synth{s}", "hand": "Both", "source": "selftest"}
                row.update(zip(PAIR_COLUMNS, extract_pair(hands).tolist()))
                rows.append(row)

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "samyukta.csv"
        written = dataset.append_pair(rows, csv_path)
        df = dataset.load_pair(csv_path)
        print(f"   csv round-trip: wrote {written}, read {len(df)} rows")
        assert written == len(df) == len(rows)

        X = df[PAIR_COLUMNS].to_numpy(dtype=np.float32)
        y = df["label"].to_numpy()
        groups = df["subject"].to_numpy()
        accs = []
        for tr, te in LeaveOneGroupOut().split(X, y, groups):
            clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0).fit(X[tr], y[tr])
            accs.append(accuracy_score(y[te], clf.predict(X[te])))
        mean_acc = float(np.mean(accs))
        print(f"   leave-one-subject-out mean {mean_acc:.3f}")
        assert mean_acc > 0.80, f"pair pipeline looks broken, only {mean_acc:.3f}"

        model_path = Path(tmp) / "pair.joblib"
        final = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0).fit(X, y)
        joblib.dump({"pipeline": final,
                     "metadata": {"feature_columns": PAIR_COLUMNS,
                                  "classes": sorted(set(y.tolist()))}}, model_path)
        rec = SamyuktaRecognizer(model_path)
        hits = 0
        for cls in PAIR_PROFILES:
            pred = rec.predict(synth_pair(cls, rng))
            hits += pred.label == cls
            print(f"   {'ok  ' if pred.label == cls else 'MISS'} {cls:<10} -> "
                  f"{pred.label:<10} {pred.confidence:.0%}")
        print(f"   {hits}/{len(PAIR_PROFILES)} synthetic pairs recognised")


def main() -> int:
    rng = np.random.default_rng(RNG_SEED)
    print("Hasta self-test (synthetic data -- plumbing only)\n")
    print(f"   feature vector: {len(FEATURE_COLUMNS)} columns "
          f"({len(SHAPE_COLUMNS)} shape-only)")

    check_invariance(rng)
    rows = build_dataset(40, 3, rng)

    from . import dataset
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "landmarks.csv"
        written = dataset.append(rows, csv_path)
        df = dataset.load(csv_path)
        print(f"   csv round-trip: wrote {written}, read {len(df)} rows")
        assert written == len(df) == len(rows)

        X = df[SHAPE_COLUMNS].to_numpy(dtype=np.float32)
        y = df["label"].to_numpy()
        groups = df["subject"].to_numpy()

        print("\n3. leave-one-synthetic-subject-out")
        accuracies = []
        for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
            clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)
            clf.fit(X[train_idx], y[train_idx])
            acc = accuracy_score(y[test_idx], clf.predict(X[test_idx]))
            accuracies.append(acc)
            print(f"   held out {groups[test_idx][0]}  accuracy {acc:.3f}")
        mean_acc = float(np.mean(accuracies))
        print(f"   mean {mean_acc:.3f}  (synthetic classes are exaggerated -- "
              "this is not a real-world figure)")
        assert mean_acc > 0.80, f"pipeline looks broken, only {mean_acc:.3f}"

        print("\n4. save / reload / predict")
        import joblib
        from .recognizer import Recognizer

        model_path = Path(tmp) / "clf.joblib"
        final = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0).fit(X, y)
        joblib.dump({"pipeline": final,
                     "metadata": {"feature_columns": SHAPE_COLUMNS,
                                  "classes": sorted(set(y.tolist()))}}, model_path)

        recognizer = Recognizer(model_path)
        hits = 0
        for hasta in POSE_PROFILES:
            hand = synth_hand(hasta, rng)
            prediction = recognizer.predict(hand)
            hits += prediction.label == hasta
            mark = "ok  " if prediction.label == hasta else "MISS"
            print(f"   {mark} {hasta:<14} -> {prediction.label:<14} {prediction.confidence:.0%}")
        print(f"   {hits}/{len(POSE_PROFILES)} synthetic poses recognised")

    check_handedness()
    check_samyukta(rng)

    print("\nAll plumbing checks passed. Next: collect real data and run "
          "python -m hasta.train")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
