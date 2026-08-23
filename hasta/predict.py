"""Recognise a Hasta in a still image.

    python -m hasta.predict photo.jpg
    python -m hasta.predict photo.jpg --show --check pataka
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from . import config
from .feedback import summarise
from .features import finger_states, palm_orientation
from .hastas import get
from .landmarks import HandDetector, ModelMissingError, draw_landmarks
from .recognizer import Recognizer


def describe(prediction, hand) -> None:
    hasta = prediction.hasta
    print(f"\n  {prediction.name}    confidence {prediction.confidence:.1%}")
    if hasta:
        print(f"  {hasta.category} (single-hand gesture)")
        print(f"  Configuration : {hasta.configuration}")
        print(f"  Meaning       : {hasta.meaning}")
        if not hasta.verified:
            print("                  (unverified -- confirm with a Kathak reference)")
    print(f"  Hand          : {hand.handedness}")
    print(f"  Palm faces    : {palm_orientation(hand)}")
    states = finger_states(hand)
    print("  Fingers       : " + ", ".join(f"{k} {v}" for k, v in states.items()))
    print("\n  Alternatives:")
    for label, prob in prediction.top(3):
        print(f"    {get(label).name if get(label) else label:<16} {prob:.1%}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Recognise a Hasta in an image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", default=str(config.CLASSIFIER_PATH))
    parser.add_argument("--check", help="also grade the image against this target Hasta")
    parser.add_argument("--show", action="store_true", help="display the annotated image")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Could not read {args.image}")
        return 1

    try:
        detector = HandDetector(video_mode=False, num_hands=1)
        recognizer = Recognizer(args.model)
    except (ModelMissingError, FileNotFoundError) as exc:
        print(exc)
        return 1

    try:
        hand = detector.detect_one(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    finally:
        detector.close()

    if hand is None:
        print("No hand detected in the image.")
        return 2

    prediction = recognizer.predict(hand)
    describe(prediction, hand)

    if args.check:
        passed, checks, orientation = summarise(hand, args.check.lower())
        print(f"\n  Grading against {args.check}: {'correct' if passed else 'not yet'}")
        for check in checks:
            print(f"    {check}")

    if args.show:
        draw_landmarks(image, hand)
        cv2.putText(image, f"{prediction.name}  {prediction.confidence:.0%}",
                    (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.imshow("Hasta - prediction", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
