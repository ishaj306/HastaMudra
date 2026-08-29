"""Live camera recognition for Kathak Hastas, plus learning mode.

    python -m hasta.realtime            # recognition mode
    python -m hasta.realtime --learn    # learning mode (single-hand)

Recognition routes on how many hands it sees:
  * one hand  -> Asamyukta (single-hand) model  -> RIGHT / LEFT hand
  * two hands -> Samyukta  (two-hand)   model  -> BOTH HANDS
The two-hand model is used only if it has been trained; otherwise two hands are
still read as the most confident single hand.

Controls
    l   toggle recognition / learning mode
    n   next target Hasta (learning mode)
    q   quit

Predictions are averaged over a short window so the label does not flicker.
"""

from __future__ import annotations

import argparse
import random
import time
from collections import deque

import cv2
import numpy as np

from . import config
from .feedback import REQUIREMENTS, evaluate
from .hastas import CLASS_NAMES, display, get
from .landmarks import (
    HandDetector,
    ModelMissingError,
    draw_landmarks,
    physical_side,
)
from .features import order_pair
from .recognizer import load_recognizers

PANEL_WIDTH = 340
GOOD = (120, 230, 120)
BAD = (110, 150, 250)
DIM = (170, 170, 170)
ACCENT = (0, 220, 255)
HOLD_FRAMES = 12


def _put(frame, text, org, scale=0.55, colour=(255, 255, 255), weight=1):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, weight, cv2.LINE_AA)


def _panel(frame):
    h, w = frame.shape[:2]
    canvas = np.zeros((h, w + PANEL_WIDTH, 3), dtype=np.uint8)
    canvas[:, :w] = frame
    canvas[:, w:] = (24, 22, 20)
    return canvas, w


def _wrap(text: str, width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def _field(canvas, x, y, label, value, value_colour=(255, 255, 255), value_scale=0.7):
    _put(canvas, label, (x + 18, y), 0.42, DIM)
    _put(canvas, value, (x + 18, y + 26), value_scale, value_colour, 2)
    return y + 52


def _draw_recognition(canvas, x, prediction, category, hand_label, confident):
    _put(canvas, "KATHAK HASTA RECOGNITION", (x + 18, 32), 0.55, ACCENT, 2)
    if prediction is None:
        _put(canvas, "show one or both hands", (x + 18, 74), 0.5, DIM)
        return

    y = 66
    y = _field(canvas, x, y, "MUDRA",
               prediction.name if confident else "uncertain",
               (255, 255, 255) if confident else BAD, 0.8)
    type_label = "Samyukta Hasta" if category == "samyukta" else "Asamyukta Hasta"
    y = _field(canvas, x, y, "TYPE", type_label, DIM, 0.6)
    y = _field(canvas, x, y, "HANDS" if category == "samyukta" else "HAND",
               hand_label, (235, 235, 235), 0.6)

    _put(canvas, "CONFIDENCE", (x + 18, y), 0.42, DIM)
    bar_w = PANEL_WIDTH - 40
    cv2.rectangle(canvas, (x + 18, y + 10), (x + 18 + bar_w, y + 22), (60, 60, 60), -1)
    cv2.rectangle(canvas, (x + 18, y + 10),
                  (x + 18 + int(bar_w * prediction.confidence), y + 22),
                  ACCENT if confident else BAD, -1)
    _put(canvas, f"{prediction.confidence:.1%}", (x + 18, y + 44), 0.55, (235, 235, 235))
    y += 66

    hasta = prediction.hasta
    if hasta:
        _put(canvas, "KATHAK USE", (x + 18, y), 0.42, DIM)
        y += 22
        for line in _wrap(hasta.meaning, 40):
            _put(canvas, line, (x + 18, y), 0.44, (215, 215, 215))
            y += 19

    y = canvas.shape[0] - 92
    _put(canvas, "top candidates", (x + 18, y), 0.42, DIM)
    y += 20
    for label, prob in prediction.top(3):
        _put(canvas, f"{display(label):<16} {prob:5.1%}", (x + 18, y), 0.46)
        y += 20


def _draw_learning(canvas, x, target, checks, streak, score, attempts):
    _put(canvas, "LEARNING MODE", (x + 18, 32), 0.6, ACCENT, 2)
    _put(canvas, "perform", (x + 18, 64), 0.45, DIM)
    _put(canvas, display(target).upper(), (x + 18, 94), 0.85, (255, 255, 255), 2)

    hasta = get(target)
    y = 122
    if hasta and hasta.configuration:
        for line in _wrap(hasta.configuration, 40):
            _put(canvas, line, (x + 18, y), 0.42, (205, 205, 205))
            y += 19

    y += 14
    if not checks:
        _put(canvas, "no hand detected", (x + 18, y), 0.5, DIM)
    for check in checks:
        colour = GOOD if check.ok else BAD
        mark = "v" if check.ok else "!"
        _put(canvas, f"{mark}  {check.message[:38]}", (x + 18, y), 0.45, colour)
        y += 21

    height = canvas.shape[0]
    if streak > 0:
        pct = min(1.0, streak / HOLD_FRAMES)
        cv2.rectangle(canvas, (x + 18, height - 70),
                      (x + 18 + int((PANEL_WIDTH - 40) * pct), height - 60), GOOD, -1)
        _put(canvas, "hold it...", (x + 18, height - 78), 0.45, GOOD)
    _put(canvas, f"correct {score}/{attempts}", (x + 18, height - 30), 0.5, DIM)
    _put(canvas, "n next   l recognise   q quit", (x + 18, height - 10), 0.4, DIM)


def _smooth(history, recognizer, probs_dict):
    """Average probabilities over the window for a recognizer's class order."""
    history.append([probs_dict[c] for c in recognizer.classes])
    mean = np.mean(history, axis=0)
    best = int(np.argmax(mean))
    return str(recognizer.classes[best]), float(mean[best]), {
        str(c): float(p) for c, p in zip(recognizer.classes, mean)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Kathak Hasta recognition.")
    parser.add_argument("--model", default=None, help="asamyukta model path override")
    parser.add_argument("--samyukta-model", default=None, help="samyukta model path override")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--learn", action="store_true", help="start in learning mode")
    parser.add_argument("--smooth", type=int, default=7, help="frames to average over")
    parser.add_argument("--min-confidence", type=float, default=0.55)
    args = parser.parse_args()

    try:
        detector = HandDetector(video_mode=True, num_hands=2)
    except ModelMissingError as exc:
        print(exc)
        return 1

    single, pair = load_recognizers(args.model, args.samyukta_model)
    if single is None and pair is None:
        print("No trained model found. Train one first:\n"
              "  python -m hasta.train                       (single-hand)\n"
              "  python -m hasta.train --category samyukta    (two-hand)")
        detector.close()
        return 1
    print(f"Asamyukta model: {'loaded' if single else 'not trained'}   "
          f"Samyukta model: {'loaded' if pair else 'not trained'}")

    from .recognizer import Prediction

    trained = [c for c in CLASS_NAMES if single and c in single.classes]
    learnable = [c for c in trained if c in REQUIREMENTS] or trained or list(REQUIREMENTS)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}.")
        return 1

    hist_single: deque = deque(maxlen=max(1, args.smooth))
    hist_pair: deque = deque(maxlen=max(1, args.smooth))
    learning = args.learn
    target = random.choice(learnable)
    streak = score = attempts = 0
    start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands = detector.detect(rgb, int((time.perf_counter() - start) * 1000))
            for hnd in hands:
                draw_landmarks(frame, hnd)

            prediction = None
            category = "asamyukta"
            hand_label = "-"
            checks: list = []

            if learning:
                hist_pair.clear()
                best_hand = max(hands, key=lambda h: h.score) if hands else None
                if best_hand is not None:
                    checks = evaluate(best_hand, target)
            else:
                if len(hands) >= 2 and pair is not None:
                    hist_single.clear()
                    ordered = list(order_pair(hands[:2]))
                    raw = pair.predict(ordered)
                    label, conf, probs = _smooth(hist_pair, pair, raw.probabilities)
                    prediction = Prediction(label, conf, probs)
                    category, hand_label = "samyukta", "Both Hands"
                elif hands and single is not None:
                    hist_pair.clear()
                    best_hand = max(hands, key=lambda h: h.score)
                    raw = single.predict(best_hand)
                    label, conf, probs = _smooth(hist_single, single, raw.probabilities)
                    prediction = Prediction(label, conf, probs)
                    category = "asamyukta"
                    hand_label = f"{physical_side(best_hand.handedness)} Hand"
                else:
                    hist_single.clear()
                    hist_pair.clear()

            if learning:
                correct = bool(checks) and all(c.ok for c in checks)
                streak = streak + 1 if correct else 0
                if streak >= HOLD_FRAMES:
                    score += 1
                    attempts += 1
                    streak = 0
                    remaining = [c for c in learnable if c != target] or learnable
                    target = random.choice(remaining)

            canvas, x = _panel(frame)
            if learning:
                _draw_learning(canvas, x, target, checks, streak, score, attempts)
            else:
                confident = prediction is not None and prediction.confidence >= args.min_confidence
                _draw_recognition(canvas, x, prediction, category, hand_label, confident)
            cv2.imshow("Hasta", canvas)

            pressed = cv2.waitKey(1) & 0xFF
            if pressed == ord("q"):
                break
            if pressed == ord("l"):
                if single is None:
                    print("Learning mode needs the single-hand model.")
                else:
                    learning = not learning
                    streak = 0
            elif pressed == ord("n") and learning:
                attempts += 1
                streak = 0
                remaining = [c for c in learnable if c != target] or learnable
                target = random.choice(remaining)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
