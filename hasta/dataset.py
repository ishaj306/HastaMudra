"""Reading and writing the landmark feature table.

One CSV row = one hand sample. Metadata columns come first so the file stays
readable, then the feature block from ``features.FEATURE_COLUMNS``.

The ``subject`` column matters more than it looks: it is what makes the
leave-one-person-out evaluation in ``train.py`` possible. Always pass a real
subject id when collecting, otherwise a reported accuracy only proves the
model memorised the hands it was trained on.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config
from .features import FEATURE_COLUMNS, PAIR_COLUMNS

META_COLUMNS = ["label", "subject", "hand", "source"]
ALL_COLUMNS = META_COLUMNS + FEATURE_COLUMNS

# Two-hand (Samyukta) table -- same metadata columns (hand is always "Both"),
# but the two-hand feature block. Kept in its own file, config.SAMYUKTA_CSV.
PAIR_ALL_COLUMNS = META_COLUMNS + PAIR_COLUMNS


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=ALL_COLUMNS)


def load(path: Path | None = None) -> pd.DataFrame:
    path = Path(path or config.LANDMARK_CSV)
    if not path.exists():
        raise FileNotFoundError(
            f"No landmark data at {path}.\n"
            "Collect some first:  python -m hasta.collect --hasta pataka --subject you"
        )
    df = pd.read_csv(path)
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} columns, e.g. {missing[:5]}")
    return df


def append(rows: list[dict], path: Path | None = None) -> int:
    """Append rows, creating the file (with header) if needed."""
    path = Path(path or config.LANDMARK_CSV)
    if not rows:
        return 0
    df = pd.DataFrame(rows).reindex(columns=ALL_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists() or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=header, index=False)
    return len(df)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Samples per class per subject -- check this before you train."""
    return (
        df.pivot_table(index="label", columns="subject", values="source", aggfunc="count")
        .fillna(0)
        .astype(int)
    )


# --------------------------------------------------------------------------
# two-hand (Samyukta) table
# --------------------------------------------------------------------------
def load_pair(path: Path | None = None) -> pd.DataFrame:
    path = Path(path or config.SAMYUKTA_CSV)
    if not path.exists():
        raise FileNotFoundError(
            f"No two-hand landmark data at {path}.\n"
            "Collect some first:  python -m hasta.collect --category samyukta "
            "--hasta anjali --subject you"
        )
    df = pd.read_csv(path)
    missing = [c for c in PAIR_ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} columns, e.g. {missing[:5]}")
    return df


def append_pair(rows: list[dict], path: Path | None = None) -> int:
    path = Path(path or config.SAMYUKTA_CSV)
    if not rows:
        return 0
    df = pd.DataFrame(rows).reindex(columns=PAIR_ALL_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists() or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=header, index=False)
    return len(df)
