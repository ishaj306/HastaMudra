"""Download the MediaPipe hand-landmark bundle needed by the detector.

    python setup_model.py

mediapipe 1.0 dropped the old ``mp.solutions.hands`` API, which used to ship
its model inside the wheel. The Tasks API loads the model from disk instead,
so it has to be fetched once (~7.5 MB) from Google's official model host.
"""

from __future__ import annotations

import sys
import urllib.request

from hasta import config


def report(count: int, block: int, total: int) -> None:
    if total <= 0:
        return
    done = min(count * block, total)
    bar = int(30 * done / total)
    sys.stdout.write(f"\r  [{'#' * bar}{'.' * (30 - bar)}] {done / 1e6:5.1f} / {total / 1e6:.1f} MB")
    sys.stdout.flush()


def main() -> int:
    target = config.DETECTOR_PATH
    if target.exists():
        print(f"Already present: {target} ({target.stat().st_size / 1e6:.1f} MB)")
        return 0

    print(f"Downloading hand_landmarker.task\n  from {config.DETECTOR_URL}\n  to   {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".part")
    try:
        urllib.request.urlretrieve(config.DETECTOR_URL, temporary, report)
    except Exception as exc:  # network, TLS, proxy...
        temporary.unlink(missing_ok=True)
        print(f"\nDownload failed: {exc}")
        print("Fetch the file manually and place it at the path above.")
        return 1
    temporary.replace(target)
    print(f"\nDone: {target.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
