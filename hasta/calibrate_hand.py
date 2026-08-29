"""One-time handedness calibration for your camera.

    python -m hasta.calibrate_hand

Raise your PHYSICAL RIGHT hand and hold it still. The tool reads MediaPipe's
raw label over a couple of seconds and works out whether it needs swapping so
that "RIGHT HAND" on screen matches the hand you actually raised. It writes the
answer to .hasta.json, and every other command picks it up automatically.

Why this is needed: MediaPipe's handedness convention depends on whether the
image is mirrored, and different builds/cameras differ. Rather than guess, this
measures it on your setup. It changes only the displayed label -- never the
features -- so it cannot affect recognition accuracy.

Controls:  SPACE re-measure    q quit without saving
"""

from __future__ import annotations

import json
import time

import cv2

from . import config
from .landmarks import HandDetector, ModelMissingError, draw_landmarks, physical_side


def _decide(raw_labels: list[str]) -> bool:
    """Given raw labels seen while the RIGHT hand was up, return swap flag.

    If MediaPipe mostly said "Left" for a physical right hand, we must swap.
    """
    lefts = sum(l.lower().startswith("l") for l in raw_labels)
    return lefts > len(raw_labels) / 2


def main() -> int:
    try:
        detector = HandDetector(video_mode=True, num_hands=1)
    except ModelMissingError as exc:
        print(exc)
        return 1

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Could not open camera 0.")
        return 1

    print("Raise your PHYSICAL RIGHT hand and hold it in view...")
    start = time.perf_counter()
    samples: list[str] = []
    swap = config.SWAP_HANDEDNESS
    measuring = True

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand = detector.detect_one(rgb, int((time.perf_counter() - start) * 1000))

            if hand is not None:
                draw_landmarks(frame, hand)
                if measuring:
                    samples.append(hand.handedness)

            if measuring and len(samples) >= 30:
                swap = _decide(samples)
                measuring = False

            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 70), (20, 20, 20), -1)
            if measuring:
                msg = f"hold your RIGHT hand up... ({len(samples)}/30)"
                colour = (0, 165, 255)
            else:
                shown = physical_side(hand.handedness, swap) if hand else "?"
                msg = f"now labeled: {shown} hand   (swap={'ON' if swap else 'OFF'})"
                colour = (120, 230, 120) if shown == "Right" else (0, 0, 235)
            cv2.putText(frame, msg, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
            cv2.putText(frame, "SPACE re-measure    ENTER save    q cancel",
                        (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.imshow("Hasta - calibrate handedness", frame)

            pressed = cv2.waitKey(1) & 0xFF
            if pressed == ord("q"):
                print("Cancelled, nothing saved.")
                return 0
            if pressed in (13, 10):  # Enter
                break
            if pressed == ord(" "):
                samples.clear()
                measuring = True
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()

    config.SETTINGS_PATH.write_text(json.dumps({"swap_handedness": bool(swap)}, indent=2))
    print(f"\nSaved swap_handedness = {swap} to {config.SETTINGS_PATH}")
    print("Your physical right hand will now be labeled RIGHT HAND everywhere.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
