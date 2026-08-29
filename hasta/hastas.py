"""The Kathak Hasta vocabulary and its accompanying information.

Two categories:

* **Asamyukta Hasta** -- single-hand mudras (``n_hands == 1``). 28 of them.
* **Samyukta Hasta**  -- two-hand mudras (``n_hands == 2``). 24 of them.

Fields
------
``configuration`` describes the mechanical hand shape. Only a subset of the
single-hand mudras have one recorded, and that is fine: the classifier learns
the shape from data, not from this text. Where it is blank, it simply has not
been written and verified yet -- it is never invented here.

``meaning`` holds a short Kathak-oriented *viniyoga* (application) for abhinaya.
These are the descriptions supplied for this syllabus. They are context-
dependent and vary between gharanas, gurus and texts, so every entry is
``verified=False``: treat them as editable reference text, not doctrine. Do not
let a language model rewrite them -- edit against your own syllabus instead.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Hasta:
    key: str                 # dataset/label name (lowercase ascii)
    name: str                # display name
    category: str            # "Asamyukta" | "Samyukta"
    meaning: str             # Kathak use / viniyoga -- editable, unverified
    n_hands: int = 1         # 1 = single-hand, 2 = two-hand
    configuration: str = ""  # mechanical hand shape, where recorded
    source: str = "unverified"
    verified: bool = False
    confusable_with: tuple[str, ...] = field(default_factory=tuple)


# --------------------------------------------------------------------------
# Asamyukta Hasta -- single-hand (28)
# --------------------------------------------------------------------------
ASAMYUKTA: tuple[Hasta, ...] = (
    Hasta(
        key="pataka", name="Pataka", category="Asamyukta",
        meaning="Flag, stopping, blessing, clouds, forest, wind, showing a flat/open surface.",
        configuration=(
            "All four fingers extended and held together; thumb bent in towards "
            "the base of the index finger. Palm flat."),
        confusable_with=("tripataka", "ardhachandra"),
    ),
    Hasta(
        key="tripataka", name="Tripataka", category="Asamyukta",
        meaning="Crown, tree, arrow, flame, royal objects and other contextual representations.",
        configuration=(
            "As Pataka, but the ring finger is bent down. Index, middle and "
            "little finger remain extended and together."),
        confusable_with=("pataka", "ardhapataka"),
    ),
    Hasta(
        key="ardhapataka", name="Ardhapataka", category="Asamyukta",
        meaning="Leaves, riverbank, flag and contextual landscape/object representations.",
        configuration=(
            "As Tripataka, but the little finger is also bent down. Only the "
            "index and middle fingers stay extended and together."),
        confusable_with=("tripataka", "kartarimukha"),
    ),
    Hasta(
        key="kartarimukha", name="Kartarimukha", category="Asamyukta",
        meaning="Separation, opposition, lightning, division or cutting/separating actions.",
        configuration=(
            "Index and middle fingers extended and separated like open scissors; "
            "ring and little fingers folded, thumb resting on them."),
        confusable_with=("ardhapataka",),
    ),
    Hasta(
        key="mayura", name="Mayura", category="Asamyukta",
        meaning="Peacock, applying tilak, arranging hair and delicate actions.",
        configuration=(
            "Tip of the ring finger meets the tip of the thumb; index, middle "
            "and little fingers remain extended."),
        confusable_with=("katakamukha",),
    ),
    Hasta(
        key="ardhachandra", name="Ardhachandra", category="Asamyukta",
        meaning="Moon, greeting, holding or indicating something, curved/open representation.",
        configuration=(
            "Four fingers extended and held together, thumb stretched away from "
            "the palm so hand and thumb form a crescent."),
        confusable_with=("pataka", "chandrakala"),
    ),
    Hasta(
        key="arala", name="Arala", category="Asamyukta",
        meaning="Drinking/consuming, poison or other context-dependent actions.",
    ),
    Hasta(
        key="shukatunda", name="Shukatunda", category="Asamyukta",
        meaning="Arrow, shooting, holding/indicating a pointed object and related actions.",
    ),
    Hasta(
        key="mushti", name="Mushti", category="Asamyukta",
        meaning="Fist, strength, holding, gripping, fighting or firmness.",
        configuration=(
            "All four fingers folded into the palm; thumb pressed across them. "
            "A closed fist."),
        confusable_with=("shikhara", "kapittha"),
    ),
    Hasta(
        key="shikhara", name="Shikhara", category="Asamyukta",
        meaning="Bow, bell, pillar and contextual representations of masculine/heroic objects.",
        configuration="As Mushti, but the thumb is raised upright alongside the folded fingers.",
        confusable_with=("mushti", "kapittha"),
    ),
    Hasta(
        key="kapittha", name="Kapittha", category="Asamyukta",
        meaning="Holding objects, Lakshmi/Saraswati-related representations and devotional actions.",
        configuration=(
            "As Shikhara, but the index finger bends over and presses the tip of "
            "the raised thumb."),
        confusable_with=("shikhara", "katakamukha"),
    ),
    Hasta(
        key="katakamukha", name="Katakamukha", category="Asamyukta",
        meaning="Picking flowers, holding a necklace, opening/holding objects and delicate actions.",
        configuration=(
            "Tips of the index and middle finger meet the tip of the thumb; ring "
            "and little fingers extended and slightly curved."),
        confusable_with=("kapittha", "mayura"),
    ),
    Hasta(
        key="suchi", name="Suchi", category="Asamyukta",
        meaning="One, pointing, indicating something specific, city/world or direction by context.",
        configuration="Index finger extended and pointing; the rest folded, thumb on them.",
    ),
    Hasta(
        key="chandrakala", name="Chandrakala", category="Asamyukta",
        meaning="Moon, crescent moon and related representations.",
        configuration="Index and thumb extended and spread apart; remaining fingers folded.",
        confusable_with=("ardhachandra",),
    ),
    Hasta(
        key="padmakosha", name="Padmakosha", category="Asamyukta",
        meaning="Fruit, flower, bud, rounded objects and holding/containing something.",
        configuration="All fingers spread and curved inward like a cup, not touching.",
    ),
    Hasta(
        key="sarpashirsha", name="Sarpashirsha", category="Asamyukta",
        meaning="Snake, offering water, flowing/serpentine movement and related representations.",
    ),
    Hasta(
        key="mrigashirsha", name="Mrigashirsha", category="Asamyukta",
        meaning="Deer, woman, cheek/face-related actions and delicate holding/looking actions.",
    ),
    Hasta(
        key="simhamukha", name="Simhamukha", category="Asamyukta",
        meaning="Lion, fire, medicinal/herbal or contextual representations.",
    ),
    Hasta(
        key="kangula", name="Kangula", category="Asamyukta",
        meaning="Bell/fruit/flower-related and other context-dependent representations.",
    ),
    Hasta(
        key="alapadma", name="Alapadma", category="Asamyukta",
        meaning="Fully opened lotus, beauty, expansion, flowers and expressive decorative imagery.",
        configuration="All five fingers spread wide and stretched apart, palm open like a bloom.",
        confusable_with=("padmakosha",),
    ),
    Hasta(
        key="chatura", name="Chatura", category="Asamyukta",
        meaning="Small/limited quantities, cleverness, beauty and context-dependent abhinaya.",
    ),
    Hasta(
        key="bhramara", name="Bhramara", category="Asamyukta",
        meaning="Bee, insect, bird-related or delicate movements.",
    ),
    Hasta(
        key="hamsasya", name="Hamsasya", category="Asamyukta",
        meaning="Delicate actions, tying, showing something small, fine/precise movements.",
        configuration="Thumb and index tips touching; middle, ring and little fingers extended.",
        confusable_with=("katakamukha",),
    ),
    Hasta(
        key="hamsapaksha", name="Hamsapaksha", category="Asamyukta",
        meaning="Swan wing, counting/indicating and contextual representations.",
    ),
    Hasta(
        key="samdamsha", name="Samdamsha", category="Asamyukta",
        meaning="Grasping, quantity/collection, holding or contextual actions.",
    ),
    Hasta(
        key="mukula", name="Mukula", category="Asamyukta",
        meaning="Flower bud, eating, holding something small or closed/contained objects.",
        configuration="All five fingertips drawn together to a point, like a closed bud.",
        confusable_with=("padmakosha",),
    ),
    Hasta(
        key="tamrachuda", name="Tamrachuda", category="Asamyukta",
        meaning="Rooster/animal-related and contextual representations.",
    ),
    Hasta(
        key="trishula", name="Trishula", category="Asamyukta",
        meaning="Three, trident and three-part representations.",
        configuration="Index, middle and ring fingers extended and spread; thumb and little folded.",
    ),
)


# --------------------------------------------------------------------------
# Samyukta Hasta -- two-hand (24)
# --------------------------------------------------------------------------
def _two(key: str, name: str, meaning: str) -> Hasta:
    return Hasta(key=key, name=name, category="Samyukta", meaning=meaning, n_hands=2)


SAMYUKTA: tuple[Hasta, ...] = (
    _two("anjali", "Anjali", "Namaskar, salutation, prayer, respect, offering."),
    _two("kapota", "Kapota", "Respectful conversation, humility, polite request/submission."),
    _two("karkata", "Karkata", "Joining/interlocking, gathering, stretching/opening or group representation."),
    _two("swastika", "Swastika", "Crossed arms/hands, obstruction, crossing and contextual representations."),
    _two("dola", "Dola", "Relaxed hands beside the body, standing/resting and contextual movement."),
    _two("pushpaputa", "Pushpaputa", "Offering flowers, receiving/holding offerings, collecting or presenting."),
    _two("utsanga", "Utsanga", "Embrace, affection, holding someone/object close."),
    _two("shivalinga", "Shivalinga", "Representation of Shiva / Shiva-linga and devotional contexts."),
    _two("katakavardhana", "Katakavardhana", "Ceremonial, auspicious or decorative representations."),
    _two("kartariswastika", "Kartariswastika", "Crossed/combined gesture for separation, crossing and context."),
    _two("shakata", "Shakata", "Demon/monster or frightening/large supernatural representation."),
    _two("shankha", "Shankha", "Conch, blowing/holding a conch, Vishnu/devotional context."),
    _two("chakra", "Chakra", "Discus/wheel, Vishnu, circular/wheel-like objects."),
    _two("samputa", "Samputa", "Enclosing, hiding, protecting or holding something within the hands."),
    _two("pasha", "Pasha", "Rope, bond, tying, attachment or captivity."),
    _two("keelaka", "Keelaka", "Affection, friendship, intimacy or connection."),
    _two("matsya", "Matsya", "Fish, water, aquatic imagery."),
    _two("kurma", "Kurma", "Tortoise, Vishnu's Kurma avatar and related representations."),
    _two("varaha", "Varaha", "Boar / Varaha avatar and related mythological storytelling."),
    _two("garuda", "Garuda", "Garuda, bird, flying and mythological representation."),
    _two("nagabandha", "Nagabandha", "Intertwined snakes, serpents and related mythological imagery."),
    _two("khatva", "Khatva", "Bed/cot and related object representations."),
    _two("bherunda", "Bherunda", "Mythical two-headed bird and related mythological representation."),
    _two("avahitta", "Avahitta", "Graceful feminine/ornamental posture and contextual abhinaya."),
)


# --------------------------------------------------------------------------
# lookups
# --------------------------------------------------------------------------
HASTAS: tuple[Hasta, ...] = ASAMYUKTA + SAMYUKTA
BY_KEY: dict[str, Hasta] = {h.key: h for h in HASTAS}

ASAMYUKTA_KEYS: tuple[str, ...] = tuple(h.key for h in ASAMYUKTA)
SAMYUKTA_KEYS: tuple[str, ...] = tuple(h.key for h in SAMYUKTA)

# CLASS_NAMES stays the single-hand list for backward compatibility: the
# original Asamyukta pipeline (collect/train/predict/realtime) reads this.
CLASS_NAMES: tuple[str, ...] = ASAMYUKTA_KEYS


def keys_for(category: str) -> tuple[str, ...]:
    return SAMYUKTA_KEYS if category.lower().startswith("sam") else ASAMYUKTA_KEYS


def get(key: str) -> Hasta | None:
    return BY_KEY.get(key.strip().lower())


def display(key: str) -> str:
    h = get(key)
    return h.name if h else key
