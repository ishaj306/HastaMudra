"""Recognise a Kathak Hasta in a still image.

    python -m hasta.predict photo.jpg
    python -m hasta.predict photo.jpg --show --check pataka

One hand in the image -> Asamyukta (single-hand) prediction with hand side.
Two hands -> Samyukta (two-hand) prediction, if that model has been trained.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .feedback import summarise
from .features import finger_states, order_pair, palm_orientation
from .hastas import get
from .landmarks import HandDetector, ModelMissingError, draw_landmarks, physical_side
from .recognizer import load_recognizers


def _describe(prediction, category) -> None:
    hasta = prediction.hasta
    type_label = "Samyukta Hasta (two-hand)" if category == "samyukta" else "Asamyukta Hasta (single-hand)"
    print(f"\n  MUDRA       : {prediction.name}")
    print(f"  TYPE        : {type_label}")
    print(f"  CONFIDENCE  : {prediction.confidence:.1%}")
    if hasta:
        print(f"  KATHAK USE  : {hasta.meaning}")
        if hasta.configuration:
            print(f"  SHAPE       : {hasta.configuration}")
        if not hasta.verified:
            print("                (use description unverified -- confirm with your syllabus)")
    print("\n  alternatives:")
    for label, prob in prediction.top(3):
        name = get(label).name if get(label) else label
        print(f"    {name:<18} {prob:.1%}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Recognise a Kathak Hasta in an image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", default=None)
    parser.add_argument("--samyukta-model", default=None)
    parser.add_argument("--check", help="also grade the image against this single-hand target")
    parser.add_argument("--show", action="store_true", help="display the annotated image")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Could not read {args.image}")
        return 1

    try:
        detector = HandDetector(video_mode=False, num_hands=2)
    except ModelMissingError as exc:
        print(exc)
        return 1
    single, pair = load_recognizers(args.model, args.samyukta_model)
    if single is None and pair is None:
        print("No trained model found. Train one first:  python -m hasta.train")
        detector.close()
        return 1

    try:
        hands = detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    finally:
        detector.close()

    if not hands:
        print("No hand detected in the image.")
        return 2

    if len(hands) >= 2 and pair is not None:
        prediction = pair.predict(list(order_pair(hands[:2])))
        category, hand_label = "samyukta", "Both Hands"
        primary = max(hands, key=lambda h: h.score)
    else:
        primary = max(hands, key=lambda h: h.score)
        if single is None:
            # Reached only with one hand in view and no single-hand model: the
            # two-hand model exists (both missing is handled above) but needs two hands.
            print("One hand found, but only the two-hand (Samyukta) model is trained. "
                  "Train the single-hand model:  python -m hasta.train")
            return 2
        prediction = single.predict(primary)
        category = "asamyukta"
        hand_label = f"{physical_side(primary.handedness)} Hand"

    _describe(prediction, category)
    print(f"  HAND(S)     : {hand_label}")
    if category == "asamyukta":
        print(f"  palm faces  : {palm_orientation(primary)}")
        states = finger_states(primary)
        print("  fingers     : " + ", ".join(f"{k} {v}" for k, v in states.items()))

    if args.check:
        passed, checks, _ = summarise(primary, args.check.lower())
        print(f"\n  grading against {args.check}: {'correct' if passed else 'not yet'}")
        for check in checks:
            print(f"    {check}")

    if args.show:
        for hnd in hands:
            draw_landmarks(image, hnd)
        cv2.putText(image, f"{prediction.name}  {prediction.confidence:.0%}  ({hand_label})",
                    (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.imshow("Hasta - prediction", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
