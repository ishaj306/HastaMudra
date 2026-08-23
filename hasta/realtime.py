"""Live camera recognition, plus learning mode.

    python -m hasta.realtime            # recognition mode
    python -m hasta.realtime --learn    # learning mode

Controls
    l   switch between recognition and learning mode
    n   next target Hasta (learning mode)
    q   quit

Predictions are averaged over a short window of frames, so a single bad frame
does not make the label flicker.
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
from .landmarks import HandDetector, ModelMissingError, draw_landmarks
from .recognizer import Recognizer

PANEL_WIDTH = 330
GOOD = (120, 230, 120)
BAD = (110, 150, 250)
DIM = (170, 170, 170)
ACCENT = (0, 220, 255)
HOLD_FRAMES = 12          # frames a correct pose must be held before it counts


def _put(frame, text, org, scale=0.55, colour=(255, 255, 255), weight=1):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, weight, cv2.LINE_AA)


def _panel(frame):
    h, w = frame.shape[:2]
    canvas = np.zeros((h, w + PANEL_WIDTH, 3), dtype=np.uint8)
    canvas[:, :w] = frame
    canvas[:, w:] = (24, 22, 20)
    return canvas, w


def _draw_recognition(canvas, x, prediction, hand, min_confidence=0.0):
    _put(canvas, "RECOGNITION", (x + 18, 34), 0.6, ACCENT, 2)
    if prediction is None:
        _put(canvas, "show one hand to the camera", (x + 18, 74), 0.5, DIM)
        return

    confident = prediction.confidence >= min_confidence
    _put(canvas, prediction.name.upper() if confident else "UNCERTAIN",
         (x + 18, 86), 0.9, (255, 255, 255) if confident else BAD, 2)
    _put(canvas, f"confidence {prediction.confidence:.1%}", (x + 18, 116), 0.55, DIM)

    bar_w = int(PANEL_WIDTH - 40)
    cv2.rectangle(canvas, (x + 18, 128), (x + 18 + bar_w, 138), (60, 60, 60), -1)
    cv2.rectangle(canvas, (x + 18, 128),
                  (x + 18 + int(bar_w * prediction.confidence), 138),
                  ACCENT if confident else BAD, -1)

    y = 176
    _put(canvas, "top candidates", (x + 18, y - 14), 0.45, DIM)
    for label, prob in prediction.top(3):
        _put(canvas, f"{display(label):<14} {prob:5.1%}", (x + 18, y), 0.5)
        y += 24

    hasta = prediction.hasta
    if hasta:
        y += 12
        _put(canvas, hasta.category + " hasta", (x + 18, y), 0.45, DIM)
        y += 26
        for line in _wrap(hasta.configuration, 38):
            _put(canvas, line, (x + 18, y), 0.42, (215, 215, 215))
            y += 19
        y += 8
        for line in _wrap(hasta.meaning, 38):
            _put(canvas, line, (x + 18, y), 0.42, DIM)
            y += 19
    if hand is not None:
        _put(canvas, f"hand: {hand.handedness}", (x + 18, canvas.shape[0] - 22), 0.45, DIM)


def _draw_learning(canvas, x, target, checks, streak, score, attempts):
    _put(canvas, "LEARNING MODE", (x + 18, 34), 0.6, ACCENT, 2)
    _put(canvas, "perform", (x + 18, 66), 0.45, DIM)
    _put(canvas, display(target).upper(), (x + 18, 96), 0.85, (255, 255, 255), 2)

    hasta = get(target)
    y = 124
    if hasta:
        for line in _wrap(hasta.configuration, 38):
            _put(canvas, line, (x + 18, y), 0.42, (205, 205, 205))
            y += 19

    y += 16
    if not checks:
        _put(canvas, "no hand detected", (x + 18, y), 0.5, DIM)
    for check in checks:
        colour = GOOD if check.ok else BAD
        mark = "v" if check.ok else "!"
        _put(canvas, f"{mark}  {check.message[:36]}", (x + 18, y), 0.45, colour)
        y += 21

    height = canvas.shape[0]
    if streak > 0:
        pct = min(1.0, streak / HOLD_FRAMES)
        cv2.rectangle(canvas, (x + 18, height - 70),
                      (x + 18 + int((PANEL_WIDTH - 40) * pct), height - 60), GOOD, -1)
        _put(canvas, "hold it...", (x + 18, height - 78), 0.45, GOOD)
    _put(canvas, f"correct {score}/{attempts}", (x + 18, height - 30), 0.5, DIM)
    _put(canvas, "n next   l recognise   q quit", (x + 18, height - 10), 0.4, DIM)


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Hasta recognition.")
    parser.add_argument("--model", default=str(config.CLASSIFIER_PATH))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--learn", action="store_true", help="start in learning mode")
    parser.add_argument("--smooth", type=int, default=7, help="frames to average over")
    parser.add_argument("--min-confidence", type=float, default=0.55)
    args = parser.parse_args()

    try:
        detector = HandDetector(video_mode=True, num_hands=1)
        recognizer = Recognizer(args.model)
    except (ModelMissingError, FileNotFoundError) as exc:
        print(exc)
        return 1

    trained = [c for c in CLASS_NAMES if c in recognizer.classes]
    learnable = [c for c in trained if c in REQUIREMENTS] or trained

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}.")
        return 1

    history: deque = deque(maxlen=max(1, args.smooth))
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
            hand = detector.detect_one(rgb, int((time.perf_counter() - start) * 1000))

            prediction = None
            checks: list = []
            if hand is not None:
                draw_landmarks(frame, hand)
                raw = recognizer.predict(hand)
                history.append([raw.probabilities[c] for c in recognizer.classes])
                mean = np.mean(history, axis=0)
                best = int(np.argmax(mean))
                raw.label = str(recognizer.classes[best])
                raw.confidence = float(mean[best])
                raw.probabilities = {str(c): float(p)
                                     for c, p in zip(recognizer.classes, mean)}
                prediction = raw
                if learning:
                    checks = evaluate(hand, target)
            else:
                history.clear()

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
                _draw_recognition(canvas, x, prediction, hand, args.min_confidence)
            cv2.imshow("Hasta", canvas)

            pressed = cv2.waitKey(1) & 0xFF
            if pressed == ord("q"):
                break
            if pressed == ord("l"):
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
