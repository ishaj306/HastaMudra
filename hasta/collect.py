"""Collect training samples from a webcam.

    python -m hasta.collect --subject isha --hasta pataka

Controls
    SPACE   start / pause recording
    [  ]    previous / next Hasta
    r       discard everything recorded this session
    q       save and quit

While recording, move your hand around: change the distance, rotate the wrist,
drift towards the edge of the frame. Samples that all look identical teach the
model nothing.
"""

from __future__ import annotations

import argparse
import time

import cv2

from . import config, dataset
from .features import FEATURE_COLUMNS, extract
from .hastas import CLASS_NAMES, display
from .landmarks import HandDetector, ModelMissingError, draw_landmarks

HINT_COLOUR = (200, 200, 200)


def _overlay(frame, hasta_key, recording, session_count, target, subject, detected):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 78), (20, 20, 20), -1)
    cv2.putText(frame, display(hasta_key).upper(), (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"subject: {subject}    saved: {session_count}/{target}",
                (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, HINT_COLOUR, 1, cv2.LINE_AA)

    if recording:
        cv2.circle(frame, (w - 30, 30), 11, (0, 0, 235), -1, cv2.LINE_AA)
        cv2.putText(frame, "REC", (w - 90, 37), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 235), 2, cv2.LINE_AA)
    elif not detected:
        cv2.putText(frame, "no hand detected", (w - 240, 37),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, "SPACE record   [ ] change hasta   r reset   q save+quit",
                (14, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, HINT_COLOUR, 1, cv2.LINE_AA)
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Hasta samples from a webcam.")
    parser.add_argument("--subject", required=True,
                        help="who is performing (used for leave-one-person-out evaluation)")
    parser.add_argument("--hasta", default=CLASS_NAMES[0], choices=CLASS_NAMES)
    parser.add_argument("--samples", type=int, default=150, help="target samples per class")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--every", type=int, default=2,
                        help="keep 1 frame in N while recording (avoids near-duplicates)")
    parser.add_argument("--out", default=str(config.LANDMARK_CSV))
    args = parser.parse_args()

    try:
        detector = HandDetector(video_mode=True, num_hands=1)
    except ModelMissingError as exc:
        print(exc)
        return 1

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}.")
        return 1

    index = CLASS_NAMES.index(args.hasta)
    pending: list[dict] = []
    counts: dict[str, int] = {}
    recording = False
    frame_no = 0
    start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped delivering frames.")
                break
            frame = cv2.flip(frame, 1)
            frame_no += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp = int((time.perf_counter() - start) * 1000)
            hand = detector.detect_one(rgb, timestamp)

            key = CLASS_NAMES[index]
            if hand is not None:
                draw_landmarks(frame, hand)
                if recording and frame_no % args.every == 0:
                    row = {"label": key, "subject": args.subject,
                           "hand": hand.handedness, "source": "webcam"}
                    row.update(zip(FEATURE_COLUMNS, extract(hand).tolist()))
                    pending.append(row)
                    counts[key] = counts.get(key, 0) + 1
                    if counts[key] >= args.samples:
                        recording = False
                        print(f"Reached {args.samples} samples for {display(key)}.")

            _overlay(frame, key, recording, counts.get(key, 0),
                     args.samples, args.subject, hand is not None)
            cv2.imshow("Hasta - collect", frame)

            pressed = cv2.waitKey(1) & 0xFF
            if pressed == ord("q"):
                break
            if pressed == ord(" "):
                recording = not recording
            elif pressed == ord("]"):
                index, recording = (index + 1) % len(CLASS_NAMES), False
            elif pressed == ord("["):
                index, recording = (index - 1) % len(CLASS_NAMES), False
            elif pressed == ord("r"):
                pending.clear()
                counts.clear()
                recording = False
                print("Session buffer cleared.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()

    written = dataset.append(pending, args.out)
    if written:
        print(f"\nWrote {written} samples to {args.out}")
        for key, n in sorted(counts.items()):
            print(f"  {display(key):<14} {n}")
    else:
        print("\nNothing recorded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
