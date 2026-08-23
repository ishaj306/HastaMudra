"""Extract features from a folder of labelled images.

Expected layout::

    data/images/
        pataka/img001.jpg
        tripataka/img001.jpg
        ...

Usage::

    python -m hasta.ingest --subject dataset_v1

With ``--subject-from-filename``, a file named ``isha_007.jpg`` is attributed
to subject ``isha`` -- useful when several people contributed to the same
folder and you want an honest per-person evaluation later.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from . import config, dataset
from .features import FEATURE_COLUMNS, extract
from .hastas import CLASS_NAMES, display
from .landmarks import HandDetector, ModelMissingError


def iter_images(root: Path):
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = class_dir.name.strip().lower()
        for path in sorted(class_dir.rglob("*")):
            if path.suffix.lower() in config.IMAGE_EXTENSIONS:
                yield label, path


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract Hasta features from labelled images.")
    parser.add_argument("--images", default=str(config.IMAGE_DIR))
    parser.add_argument("--subject", default="dataset")
    parser.add_argument("--subject-from-filename", action="store_true",
                        help="use the text before the first '_' in the filename as the subject")
    parser.add_argument("--out", default=str(config.LANDMARK_CSV))
    parser.add_argument("--allow-unknown-labels", action="store_true",
                        help="accept folder names that are not in hastas.py")
    args = parser.parse_args()

    root = Path(args.images)
    if not root.is_dir():
        print(f"No image folder at {root}. Create it as data/images/<hasta>/*.jpg")
        return 1

    try:
        detector = HandDetector(video_mode=False, num_hands=1)
    except ModelMissingError as exc:
        print(exc)
        return 1

    rows: list[dict] = []
    skipped_no_hand: list[Path] = []
    skipped_unreadable: list[Path] = []
    unknown_labels: set[str] = set()

    try:
        for label, path in iter_images(root):
            if label not in CLASS_NAMES:
                unknown_labels.add(label)
                if not args.allow_unknown_labels:
                    continue

            image = cv2.imread(str(path))
            if image is None:
                skipped_unreadable.append(path)
                continue

            hand = detector.detect_one(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if hand is None:
                skipped_no_hand.append(path)
                continue

            subject = path.stem.split("_")[0] if args.subject_from_filename else args.subject
            row = {"label": label, "subject": subject,
                   "hand": hand.handedness, "source": str(path.relative_to(root))}
            row.update(zip(FEATURE_COLUMNS, extract(hand).tolist()))
            rows.append(row)
    finally:
        detector.close()

    written = dataset.append(rows, args.out)
    print(f"Extracted {written} samples -> {args.out}")

    per_class: dict[str, int] = {}
    for row in rows:
        per_class[row["label"]] = per_class.get(row["label"], 0) + 1
    for label, n in sorted(per_class.items()):
        print(f"  {display(label):<14} {n}")

    if unknown_labels:
        verb = "included" if args.allow_unknown_labels else "ignored"
        print(f"\n{verb} folders not listed in hastas.py: {sorted(unknown_labels)}")
    if skipped_no_hand:
        print(f"\nNo hand detected in {len(skipped_no_hand)} image(s):")
        for path in skipped_no_hand[:10]:
            print(f"  {path}")
        if len(skipped_no_hand) > 10:
            print(f"  ... and {len(skipped_no_hand) - 10} more")
    if skipped_unreadable:
        print(f"\nUnreadable: {len(skipped_unreadable)} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
