"""Turn 21 raw hand landmarks into a stable numeric description of the pose.

The design goal is that the same Hasta made by a different person, at a
different distance, at a different angle to the camera, lands in the same
region of feature space.

Three things are removed from the raw landmarks:

* **position** -- everything is expressed relative to the wrist;
* **scale**    -- divided by palm length, so hand size drops out;
* **rotation** -- rotated into a frame built from the hand itself, so camera
  angle drops out;
* **chirality** -- left hands are mirrored onto right hands.

Camera-relative orientation is *not* thrown away, it is kept in its own
``orient_*`` block. Shape classification should normally ignore it (a Pataka
is a Pataka whichever way the palm faces); learning-mode feedback uses it.
"""

from __future__ import annotations

import numpy as np

from .landmarks import (
    FINGERS,
    FINGER_NAMES,
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    RING_MCP,
    TIPS,
    WRIST,
    HandResult,
)

PALM_POINTS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
JOINT_LABELS = ("mcp", "pip", "dip")
ADJACENT = (("thumb", "index"), ("index", "middle"), ("middle", "ring"), ("ring", "pinky"))
TIP_PAIRS = tuple(
    (a, b)
    for i, a in enumerate(FINGER_NAMES)
    for b in FINGER_NAMES[i + 1:]
)
EPS = 1e-8


# --------------------------------------------------------------------------
# column names -- order here is the order of the feature vector
# --------------------------------------------------------------------------
def _build_columns() -> tuple[list[str], list[str]]:
    cols: list[str] = []
    cols += [f"c{i}_{ax}" for i in range(21) for ax in "xyz"]
    cols += [f"ang_{f}_{j}" for f in FINGER_NAMES for j in JOINT_LABELS]
    cols += [f"tipwrist_{f}" for f in FINGER_NAMES]
    cols += [f"tippalm_{f}" for f in FINGER_NAMES]
    cols += [f"tipdist_{a}_{b}" for a, b in TIP_PAIRS]
    cols += [f"ext_{f}" for f in FINGER_NAMES]
    cols += [f"curl_{f}" for f in FINGER_NAMES]
    cols += [f"spread_{a}_{b}" for a, b in ADJACENT]
    shape_cols = list(cols)
    cols += [f"orient_normal_{ax}" for ax in "xyz"]
    cols += [f"orient_dir_{ax}" for ax in "xyz"]
    cols += ["is_left"]
    return cols, shape_cols


FEATURE_COLUMNS, SHAPE_COLUMNS = _build_columns()
ORIENTATION_COLUMNS = [c for c in FEATURE_COLUMNS if c.startswith("orient_")] + ["is_left"]


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > EPS else np.zeros_like(v)


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    cu, cv = _unit(u), _unit(v)
    return float(np.arccos(np.clip(np.dot(cu, cv), -1.0, 1.0)))


def hand_frame(world: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Build an orthonormal frame from the hand itself.

    Returns ``(rotation, origin, scale)`` where ``rotation`` has the basis
    vectors as rows: x across the palm (index -> pinky), y along the hand
    (wrist -> middle knuckle), z the palm normal.
    """
    origin = world[WRIST]
    along = world[MIDDLE_MCP] - origin                    # wrist -> middle knuckle
    across = world[PINKY_MCP] - world[INDEX_MCP]          # index -> pinky knuckle

    scale = float(np.linalg.norm(along))
    if scale < EPS:
        scale = 1.0

    e_y = _unit(along)
    e_z = _unit(np.cross(along, across))                  # palm normal
    if np.linalg.norm(e_z) < EPS:                         # degenerate, fall back
        e_z = _unit(np.cross(along, np.array([1.0, 0.0, 0.0], dtype=along.dtype)))
    e_x = _unit(np.cross(e_y, e_z))
    e_z = np.cross(e_x, e_y)                              # re-orthogonalise

    return np.stack([e_x, e_y, e_z]), origin, scale


def canonicalise(hand: HandResult) -> np.ndarray:
    """Wrist-centred, palm-scaled, rotation-aligned, right-handed landmarks."""
    world = hand.world.astype(np.float64).copy()
    if hand.handedness.lower().startswith("l"):
        world[:, 0] *= -1.0                               # mirror onto a right hand
    rotation, origin, scale = hand_frame(world)
    return (world - origin) @ rotation.T / scale


# --------------------------------------------------------------------------
# feature extraction
# --------------------------------------------------------------------------
def extract(hand: HandResult) -> np.ndarray:
    """Feature vector for one hand, ordered as ``FEATURE_COLUMNS``."""
    pts = canonicalise(hand)
    palm_centre = pts[list(PALM_POINTS)].mean(axis=0)

    values: list[float] = list(pts.reshape(-1))

    # joint bend angles: 0 rad = straight, pi = fully folded back
    for name in FINGER_NAMES:
        j0, j1, j2, j3 = FINGERS[name]
        chain = (pts[WRIST], pts[j0], pts[j1], pts[j2], pts[j3])
        for k in range(3):
            incoming = chain[k + 1] - chain[k]
            outgoing = chain[k + 2] - chain[k + 1]
            values.append(_angle_between(incoming, outgoing))

    for name in FINGER_NAMES:
        values.append(float(np.linalg.norm(pts[TIPS[name]] - pts[WRIST])))
    for name in FINGER_NAMES:
        values.append(float(np.linalg.norm(pts[TIPS[name]] - palm_centre)))
    for a, b in TIP_PAIRS:
        values.append(float(np.linalg.norm(pts[TIPS[a]] - pts[TIPS[b]])))

    # extension ratio: straight-line tip distance / summed segment lengths.
    # 1.0 = perfectly straight finger, ~0.3 = fully folded.
    for name in FINGER_NAMES:
        j0, j1, j2, j3 = FINGERS[name]
        segments = sum(
            float(np.linalg.norm(pts[b] - pts[a]))
            for a, b in ((j0, j1), (j1, j2), (j2, j3))
        )
        straight = float(np.linalg.norm(pts[j3] - pts[j0]))
        values.append(straight / segments if segments > EPS else 0.0)

    # total curl of each finger (sum of its three bend angles)
    angle_start = 63
    for i, _name in enumerate(FINGER_NAMES):
        base = angle_start + i * 3
        values.append(float(sum(values[base:base + 3])))

    # splay between neighbouring fingers
    for a, b in ADJACENT:
        va = pts[TIPS[a]] - pts[FINGERS[a][0]]
        vb = pts[TIPS[b]] - pts[FINGERS[b][0]]
        values.append(_angle_between(va, vb))

    # camera-relative orientation (kept out of SHAPE_COLUMNS)
    rotation, _, _ = hand_frame(hand.world.astype(np.float64))
    values += list(rotation[2])                            # palm normal in camera frame
    values += list(rotation[1])                            # finger direction in camera frame
    values.append(1.0 if hand.handedness.lower().startswith("l") else 0.0)

    return np.asarray(values, dtype=np.float32)


def as_dict(hand: HandResult) -> dict[str, float]:
    return dict(zip(FEATURE_COLUMNS, extract(hand).tolist()))


# --------------------------------------------------------------------------
# human-readable descriptors (used by learning-mode feedback)
# --------------------------------------------------------------------------
EXTENDED_THRESHOLD = 0.93
BENT_THRESHOLD = 0.75


def finger_states(hand: HandResult) -> dict[str, str]:
    """Classify each finger as extended / bent / folded."""
    feats = as_dict(hand)
    states = {}
    for name in FINGER_NAMES:
        ratio = feats[f"ext_{name}"]
        if ratio >= EXTENDED_THRESHOLD:
            states[name] = "extended"
        elif ratio >= BENT_THRESHOLD:
            states[name] = "bent"
        else:
            states[name] = "folded"
    return states


def palm_orientation(hand: HandResult) -> str:
    """Rough description of where the palm faces, from the camera's view."""
    rotation, _, _ = hand_frame(hand.world.astype(np.float64))
    nx, ny, nz = rotation[2]
    if hand.handedness.lower().startswith("l"):
        nx = -nx
    axis = int(np.argmax(np.abs([nx, ny, nz])))
    if axis == 2:
        return "towards camera" if nz < 0 else "away from camera"
    if axis == 1:
        return "downwards" if ny > 0 else "upwards"
    return "sideways"


# --------------------------------------------------------------------------
# two-hand (Samyukta) features
# --------------------------------------------------------------------------
# A Samyukta mudra is ONE gesture made from two hands, so its descriptor is the
# two single-hand shape vectors plus how the hands are arranged relative to each
# other. Per-hand shape reuses SHAPE_COLUMNS (already rotation/scale/chirality
# invariant); the inter-hand block is what actually separates, say, Anjali
# (palms together) from Dola (hands apart at the sides).
#
# MediaPipe world landmarks are centred per hand and do NOT share an origin, so
# inter-hand *position* is measured from image landmarks (a shared frame),
# scaled by palm length to stay distance-invariant. Inter-hand *orientation*
# uses each hand's world-derived palm normal, which is comparable across hands.

INTER_COLUMNS = [
    "hands_dist", "hands_dx", "hands_dy",
    "palms_dist", "palms_dx", "palms_dy",
    "tip_min", "tip_mean",
    "normal_dot", "dir_dot",
    "a_is_left", "b_is_left",
]
PAIR_COLUMNS = (
    [f"a_{c}" for c in SHAPE_COLUMNS]
    + [f"b_{c}" for c in SHAPE_COLUMNS]
    + INTER_COLUMNS
)


def order_pair(hands: list[HandResult]) -> tuple[HandResult, HandResult]:
    """Deterministically order two hands: leftmost-in-image first.

    The selfie flip is applied identically to every frame, so this ordering is
    stable across the whole dataset even though it is not tied to physical side.
    """
    if len(hands) != 2:
        raise ValueError(f"need exactly two hands, got {len(hands)}")
    return tuple(sorted(hands, key=lambda h: float(h.image[WRIST, 0])))  # type: ignore[return-value]


def _image_scale(hand: HandResult) -> float:
    span = hand.image[MIDDLE_MCP, :2] - hand.image[WRIST, :2]
    n = float(np.linalg.norm(span))
    return n if n > EPS else 1.0


def extract_pair(hands: list[HandResult]) -> np.ndarray:
    """Feature vector for one two-hand mudra, ordered as ``PAIR_COLUMNS``."""
    a, b = order_pair(hands)

    shape_idx = [FEATURE_COLUMNS.index(c) for c in SHAPE_COLUMNS]
    fa = extract(a)[shape_idx]
    fb = extract(b)[shape_idx]

    scale = 0.5 * (_image_scale(a) + _image_scale(b))
    wa, wb = a.image[WRIST, :2], b.image[WRIST, :2]
    pa = a.image[list(PALM_POINTS), :2].mean(axis=0)
    pb = b.image[list(PALM_POINTS), :2].mean(axis=0)

    dw = (wb - wa) / scale
    dp = (pb - pa) / scale

    tips_a = a.image[[TIPS[n] for n in FINGER_NAMES], :2]
    tips_b = b.image[[TIPS[n] for n in FINGER_NAMES], :2]
    tip_dists = np.linalg.norm(tips_a[:, None, :] - tips_b[None, :, :], axis=2) / scale

    na, _, _ = hand_frame(a.world.astype(np.float64))
    nb, _, _ = hand_frame(b.world.astype(np.float64))
    normal_dot = float(np.dot(na[2], nb[2]))
    dir_dot = float(np.dot(na[1], nb[1]))

    inter = [
        float(np.linalg.norm(dw)), float(dw[0]), float(dw[1]),
        float(np.linalg.norm(dp)), float(dp[0]), float(dp[1]),
        float(tip_dists.min()), float(tip_dists.mean()),
        normal_dot, dir_dot,
        1.0 if a.handedness.lower().startswith("l") else 0.0,
        1.0 if b.handedness.lower().startswith("l") else 0.0,
    ]
    return np.concatenate([fa, fb, np.asarray(inter, dtype=np.float32)]).astype(np.float32)


def pair_as_dict(hands: list[HandResult]) -> dict[str, float]:
    return dict(zip(PAIR_COLUMNS, extract_pair(hands).tolist()))
