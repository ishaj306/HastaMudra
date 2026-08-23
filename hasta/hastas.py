"""The Hasta class list and its accompanying cultural / learning information.

Scope note
----------
Version 1 covers ten *Asamyukta Hastas* (single-hand gestures). The
``configuration`` field describes the mechanical hand shape -- that is what the
classifier is actually trained on, and it is what the learning-mode feedback is
measured against.

The ``meaning`` field is deliberately terse. Hasta meanings are
context-dependent and vary between texts, gharanas, and teachers, so every
entry is marked ``verified=False`` until a practitioner or a cited edition
confirms it. Do not let an LLM fill these in -- see README, "Cultural layer".
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Hasta:
    key: str                 # dataset folder / label name (lowercase ascii)
    name: str                # display name
    category: str            # Asamyukta (single hand) / Samyukta (two hands)
    configuration: str       # objective description of the hand shape
    meaning: str             # traditional uses -- NEEDS VERIFICATION
    source: str = "unverified"
    verified: bool = False
    confusable_with: tuple[str, ...] = field(default_factory=tuple)


HASTAS: tuple[Hasta, ...] = (
    Hasta(
        key="pataka",
        name="Pataka",
        category="Asamyukta",
        configuration=(
            "All four fingers extended and held together; thumb bent in "
            "towards the base of the index finger. Palm flat."
        ),
        meaning="Commonly cited for: flag, blessing, halting, a river or breeze.",
        confusable_with=("tripataka", "ardhachandra"),
    ),
    Hasta(
        key="tripataka",
        name="Tripataka",
        category="Asamyukta",
        configuration=(
            "As Pataka, but the ring finger is bent down. Index, middle and "
            "little finger remain extended and together."
        ),
        meaning="Commonly cited for: crown, tree, lamp, arrow.",
        confusable_with=("pataka", "ardhapataka"),
    ),
    Hasta(
        key="ardhapataka",
        name="Ardhapataka",
        category="Asamyukta",
        configuration=(
            "As Tripataka, but the little finger is also bent down. Only the "
            "index and middle fingers stay extended and together."
        ),
        meaning="Commonly cited for: bank of a river, knife, tower, horn.",
        confusable_with=("tripataka", "kartarimukha"),
    ),
    Hasta(
        key="kartarimukha",
        name="Kartarimukha",
        category="Asamyukta",
        configuration=(
            "Index and middle fingers extended and separated like open "
            "scissors; ring and little fingers folded, thumb resting on them."
        ),
        meaning="Commonly cited for: separation, opposition, lightning, death.",
        confusable_with=("ardhapataka",),
    ),
    Hasta(
        key="mayura",
        name="Mayura",
        category="Asamyukta",
        configuration=(
            "Tip of the ring finger meets the tip of the thumb; index, middle "
            "and little fingers remain extended."
        ),
        meaning="Commonly cited for: peacock, creeper, wiping tears, omen.",
        confusable_with=("katakamukha",),
    ),
    Hasta(
        key="ardhachandra",
        name="Ardhachandra",
        category="Asamyukta",
        configuration=(
            "Four fingers extended and held together, thumb stretched away "
            "from the palm so hand and thumb form a crescent."
        ),
        meaning="Commonly cited for: half moon, a plate, the neck, prayer.",
        confusable_with=("pataka",),
    ),
    Hasta(
        key="mushti",
        name="Mushti",
        category="Asamyukta",
        configuration=(
            "All four fingers folded into the palm; thumb pressed across "
            "them. A closed fist."
        ),
        meaning="Commonly cited for: grasping, strength, holding an object.",
        confusable_with=("shikhara", "kapittha"),
    ),
    Hasta(
        key="shikhara",
        name="Shikhara",
        category="Asamyukta",
        configuration=(
            "As Mushti, but the thumb is raised upright alongside the folded "
            "fingers."
        ),
        meaning="Commonly cited for: bow, pillar, silence, a question.",
        confusable_with=("mushti", "kapittha"),
    ),
    Hasta(
        key="kapittha",
        name="Kapittha",
        category="Asamyukta",
        configuration=(
            "As Shikhara, but the index finger bends over and presses the tip "
            "of the raised thumb."
        ),
        meaning="Commonly cited for: holding cymbals, milking, offering incense.",
        confusable_with=("shikhara", "katakamukha"),
    ),
    Hasta(
        key="katakamukha",
        name="Katakamukha",
        category="Asamyukta",
        configuration=(
            "Tips of the index and middle finger meet the tip of the thumb; "
            "ring and little fingers extended and slightly curved."
        ),
        meaning="Commonly cited for: plucking flowers, holding a garland, speech.",
        confusable_with=("kapittha", "mayura"),
    ),
)

BY_KEY: dict[str, Hasta] = {h.key: h for h in HASTAS}
CLASS_NAMES: tuple[str, ...] = tuple(h.key for h in HASTAS)


def get(key: str) -> Hasta | None:
    return BY_KEY.get(key.strip().lower())


def display(key: str) -> str:
    h = get(key)
    return h.name if h else key
