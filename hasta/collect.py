"""Collect training samples from a webcam.

Single-hand (Asamyukta):
    python -m hasta.collect --subject isha --hasta pataka --hand right
    python -m hasta.collect --subject isha --hasta pataka --hand left

Two-hand (Samyukta):
    python -m hasta.collect --category samyukta --subject isha --hasta anjali

Controls
    SPACE   start / pause recording
    [  ]    previous / next mudra (within the chosen category)
    r       discard everything recorded this session
    q       save and quit

While recording, move your hand(s) around: change the distance, rotate the
wrist, drift towards the edge of the frame. Samples that all look identical
teach the model nothing.

Hand side is reported as your PHYSICAL hand (see hasta.calibrate_hand). For
single-hand collection, pass --hand to say which hand you are recording; the
tool warns if the detected side does not match, so left and right go into
cleanly separated samples.
"""

from __future__ import annotations

import argparse
import time

import cv2

from . import config, dataset
from .features import FEATURE_COLUMNS, extract, extract_pair
from .hastas import display, keys_for
from .landmarks import HandDetector, ModelMissingError, draw_landmarks, physical_side

HINT = (200, 200, 200)
WARN = (0, 165, 255)
GOOD = (120, 230, 120)


def _overlay(frame, *, category, mudra, hand_label, recording, saved, target,
             subject, status, status_colour):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 86), (20, 20, 20), -1)
    cat = "SAMYUKTA (two-hand)" if category == "samyukta" else "ASAMYUKTA (single-hand)"
    cv2.putText(frame, cat, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, HINT, 1, cv2.LINE_AA)
    title = display(mudra).upper()
    if category != "samyukta":
        title += f"   [{hand_label} hand]"
    cv2.putText(frame, title, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"subject: {subject}    saved: {saved}/{target}",
                (14, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, HINT, 1, cv2.LINE_AA)

    if recording:
        cv2.circle(frame, (w - 30, 30), 11, (0, 0, 235), -1, cv2.LINE_AA)
        cv2.putText(frame, "REC", (w - 92, 37), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 235), 2, cv2.LINE_AA)
    if status:
        cv2.putText(frame, status, (w - 320, 62), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, status_colour, 1, cv2.LINE_AA)

    cv2.putText(frame, "SPACE record   [ ] change mudra   r reset   q save+quit",
                (14, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, HINT, 1, cv2.LINE_AA)
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Kathak Hasta samples from a webcam.")
    parser.add_argument("--subject", required=True,
                        help="who is performing (used for leave-one-person-out evaluation)")
    parser.add_argument("--category", default="asamyukta",
                        choices=["asamyukta", "samyukta"])
    parser.add_argument("--hasta", default=None, help="which mudra to start on")
    parser.add_argument("--hand", default="right", choices=["right", "left"],
                        help="asamyukta only: which physical hand you are recording")
    parser.add_argument("--samples", type=int, default=150, help="target samples per class")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--every", type=int, default=2,
                        help="keep 1 frame in N while recording (avoids near-duplicates)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    samyukta = args.category == "samyukta"
    keys = keys_for(args.category)
    start_key = (args.hasta or keys[0]).strip().lower()
    if start_key not in keys:
        print(f"{start_key!r} is not an {args.category} mudra. Choices: {', '.join(keys)}")
        return 1

    out_path = args.out or (config.SAMYUKTA_CSV if samyukta else config.LANDMARK_CSV)
    want_side = args.hand.capitalize()

    try:
        detector = HandDetector(video_mode=True, num_hands=2 if samyukta else 1)
    except ModelMissingError as exc:
        print(exc)
        return 1

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}.")
        return 1

    index = keys.index(start_key)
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
            hands = detector.detect(rgb, timestamp)
            key = keys[index]

            status, status_colour = "", HINT
            capture = recording and frame_no % args.every == 0

            if samyukta:
                for hnd in hands:
                    draw_landmarks(frame, hnd)
                if len(hands) < 2:
                    status, status_colour = "show BOTH hands", WARN
                    capture = False
                elif capture:
                    row = {"label": key, "subject": args.subject,
                           "hand": "Both", "source": "webcam"}
                    row.update(zip(dataset.PAIR_ALL_COLUMNS[4:], extract_pair(hands).tolist()))
                    pending.append(row)
                    counts[key] = counts.get(key, 0) + 1
            else:
                hand = max(hands, key=lambda h: h.score) if hands else None
                if hand is None:
                    status, status_colour = "no hand detected", WARN
                    capture = False
                else:
                    draw_landmarks(frame, hand)
                    side = physical_side(hand.handedness)
                    if side != want_side:
                        status = f"that looks like your {side} hand"
                        status_colour = WARN
                        capture = False
                    elif capture:
                        row = {"label": key, "subject": args.subject,
                               "hand": side, "source": "webcam"}
                        row.update(zip(FEATURE_COLUMNS, extract(hand).tolist()))
                        pending.append(row)
                        counts[key] = counts.get(key, 0) + 1

            if counts.get(key, 0) >= args.samples and recording:
                recording = False
                print(f"Reached {args.samples} samples for {display(key)}.")

            _overlay(frame, category=args.category, mudra=key, hand_label=want_side,
                     recording=recording, saved=counts.get(key, 0), target=args.samples,
                     subject=args.subject, status=status, status_colour=status_colour)
            cv2.imshow("Hasta - collect", frame)

            pressed = cv2.waitKey(1) & 0xFF
            if pressed == ord("q"):
                break
            if pressed == ord(" "):
                recording = not recording
            elif pressed == ord("]"):
                index, recording = (index + 1) % len(keys), False
            elif pressed == ord("["):
                index, recording = (index - 1) % len(keys), False
            elif pressed == ord("r"):
                pending.clear()
                counts.clear()
                recording = False
                print("Session buffer cleared.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()

    written = (dataset.append_pair(pending, out_path) if samyukta
               else dataset.append(pending, out_path))
    if written:
        print(f"\nWrote {written} samples to {out_path}")
        for key, n in sorted(counts.items()):
            print(f"  {display(key):<16} {n}")
    else:
        print("\nNothing recorded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
