"""Write the ground truth and fact list for fixture video 2 (residential street, 467 s).

The ground truth was written in a Claude Code session from one frame per second at 480 px
width, so it is at segment level: who or what passes through, when, and in which clip. Fine
detail (exact clothing, the small burned-in date) is not recorded.

Usage: uv run python scripts/write_gt2.py
"""

import json
from pathlib import Path

from vi_tracker.models import SecondDescription, SecondRecord

FIXTURES = Path("tests/fixtures")
DURATION = 467
# Clip boundaries in seconds (ffmpeg scene score >= 0.2, confirmed by eye).
CUTS = [
    40.0,
    64.8,
    84.1,
    107.6,
    119.5,
    140.3,
    161.2,
    168.5,
    187.9,
    216.4,
    258.8,
    265.1,
    295.1,
    308.6,
    321.5,
    373.8,
    412.6,
    428.2,
    443.2,
    450.1,
]
STREET = (
    "A quiet residential street seen from a high camera over a front lawn with a mound of "
    "ornamental grass and fallen leaves. Across the street are beige garages with driveways and "
    "lawns, with a dark SUV parked at the far kerb on the right. "
)
ENV = {
    0: STREET + "A dark sedan is parked on a driveway at the left. Overcast daylight, dry road.",
    1: STREET + "The view is zoomed towards the parked SUV. Overcast daylight, dry road.",
    2: STREET + "Bright sun with deep tree shadow across the road.",
    3: STREET
    + "The road is wet after rain and covered in fallen leaves; a brown bin stands at the near kerb and green bins on the far driveway.",
    4: STREET + "Green bins stand on the far driveway. Overcast daylight, dry road.",
    5: STREET + "A dark sedan is parked in the foreground at the left. Overcast daylight.",
    6: STREET + "A dark sedan is parked in the foreground at the left. Bright daylight.",
    7: STREET + "A dark sedan is parked in the foreground at the left. Bright daylight.",
    8: STREET + "Low, bright sun with dappled light on the road.",
    9: STREET
    + "Heavy rain: the road is wet and reflective; a black wheelie bin stands at the near kerb.",
    10: STREET
    + "A green wheelie bin stands at the near kerb and a silver car is parked at the bottom left. Sun and shadow.",
    11: STREET + "A white SUV is parked at the left edge. Low sun.",
    12: STREET + "A dark sedan is parked in the foreground at the left. Low sun with glare.",
    13: STREET + "A green wheelie bin stands at the near kerb. Sun and shadow.",
    14: STREET + "A green wheelie bin stands at the near kerb. Low sun.",
    15: STREET + "A small sign stands on the lawn in the foreground. Bright sun with tree shadow.",
    16: STREET + "A green wheelie bin stands at the near kerb. Bright sun.",
    17: STREET
    + "A dark sedan is parked in the foreground and a white van at the far right. The road is wet.",
    18: STREET + "Two green boxes sit on the lawn in the foreground. Overcast, dry.",
    19: STREET + "A green wheelie bin stands at the near kerb. Sun and shadow.",
    20: STREET + "A blue sedan is parked in the foreground at the left. Bright daylight.",
}
# (first second, last second, caption, actors, actions, objects)
SEGMENTS = [
    (
        1,
        3,
        "A white hatchback drives along the street from left to right.",
        ["white hatchback car"],
        ["driving past"],
        [],
    ),
    (
        12,
        22,
        "A person in a dark hooded jacket, dark trousers and a cap walks from beside the parked SUV across the street towards the camera and leaves at the bottom left.",
        ["person in dark hooded jacket and cap"],
        ["walking across the street"],
        [],
    ),
    (
        27,
        39,
        "A person in a light blue top walks along the far pavement from right to left.",
        ["person in light blue top"],
        ["walking along the far pavement"],
        [],
    ),
    (
        35,
        36,
        "A blue hatchback drives along the street from right to left.",
        ["blue hatchback car"],
        ["driving past"],
        [],
    ),
    (
        40,
        63,
        "Two people walk side by side up the street away from the camera, one in a dark jacket and light cap, the other in a light grey top.",
        ["person in dark jacket and light cap", "person in light grey top"],
        ["walking together away from the camera"],
        [],
    ),
    (
        70,
        79,
        "A person in a white hat, dark red top and dark trousers walks up the street away from the camera, past the parked SUV.",
        ["person in white hat and dark red top"],
        ["walking away from the camera"],
        ["white hat"],
    ),
    (
        88,
        103,
        "Two people walk a light-coloured dog along the far pavement from right to left on the wet street.",
        ["two people", "light-coloured dog"],
        ["walking a dog"],
        ["dog lead"],
    ),
    (
        104,
        106,
        "A white SUV drives along the wet street from left to right.",
        ["white SUV"],
        ["driving past"],
        [],
    ),
    (
        108,
        116,
        "A cyclist in a blue jacket rides up the street from left to right with a light-coloured dog running alongside.",
        ["cyclist in blue jacket", "light-coloured dog"],
        ["cycling", "dog running alongside"],
        ["bicycle"],
    ),
    (
        122,
        133,
        "A person walks a large dark dog along the far pavement from right to left.",
        ["person walking a dog", "large dark dog"],
        ["walking a dog"],
        ["dog lead"],
    ),
    (
        148,
        155,
        "A person in a red top walks a dog along the far pavement.",
        ["person in red top", "dog"],
        ["walking a dog"],
        ["dog lead"],
    ),
    (
        150,
        152,
        "A white SUV drives along the street from right to left.",
        ["white SUV"],
        ["driving past"],
        [],
    ),
    (
        162,
        167,
        "A person in a pink top walks a dog along the far pavement towards the left.",
        ["person in pink top", "dog"],
        ["walking a dog"],
        ["dog lead"],
    ),
    (
        172,
        183,
        "Two joggers, one in an orange shirt and one in a purple top, run down the street towards the camera with a small dog and leave at the bottom left.",
        ["jogger in orange shirt", "jogger in purple top", "small dog"],
        ["running towards the camera"],
        [],
    ),
    (
        180,
        185,
        "A grey pickup truck drives down the street towards the camera and passes to the left.",
        ["grey pickup truck"],
        ["driving past"],
        [],
    ),
    (
        190,
        192,
        "A white sedan drives along the wet street from left to right in the rain.",
        ["white sedan"],
        ["driving past"],
        [],
    ),
    (
        196,
        207,
        "A person in dark rain clothes walks a small dog along the far pavement from right to left in the rain.",
        ["person in dark rain clothes", "small dog"],
        ["walking a dog"],
        ["dog lead"],
    ),
    (
        213,
        214,
        "A silver sedan drives along the wet street from left to right.",
        ["silver sedan"],
        ["driving past"],
        [],
    ),
    (
        226,
        228,
        "A dark hatchback drives along the street from left to right.",
        ["dark hatchback car"],
        ["driving past"],
        [],
    ),
    (
        234,
        237,
        "A cyclist rides along the far side of the street from right to left.",
        ["cyclist"],
        ["cycling"],
        ["bicycle"],
    ),
    (
        261,
        263,
        "A cyclist with a backpack and a basket on the bicycle rides up the street from left to right.",
        ["cyclist with backpack"],
        ["cycling"],
        ["bicycle", "backpack"],
    ),
    (
        268,
        270,
        "A cyclist in a blue top with an orange backpack rides along the street from right to left.",
        ["cyclist in blue top with orange backpack"],
        ["cycling"],
        ["bicycle", "orange backpack"],
    ),
    (
        289,
        292,
        "A white sedan drives along the street from right to left.",
        ["white sedan"],
        ["driving past"],
        [],
    ),
    (
        297,
        302,
        "An adult cyclist in dark clothes and a helmet rides up the street from left to right.",
        ["adult cyclist in dark clothes"],
        ["cycling"],
        ["bicycle"],
    ),
    (
        300,
        304,
        "A small child in a white helmet rides a pink bicycle up the street behind the adult.",
        ["child on a pink bicycle"],
        ["cycling"],
        ["pink bicycle"],
    ),
    (
        310,
        317,
        "A person in dark clothes with a red backpack walks up the street away from the camera.",
        ["person with red backpack"],
        ["walking away from the camera"],
        ["red backpack"],
    ),
    (
        323,
        353,
        "A cyclist with a large backpack and a long rod stands with a bicycle at the kerb in the foreground.",
        ["cyclist with large backpack"],
        ["standing with a bicycle at the kerb"],
        ["bicycle", "large backpack"],
    ),
    (
        325,
        326,
        "A white sedan drives past behind the cyclist.",
        ["white sedan"],
        ["driving past"],
        [],
    ),
    (329, 330, "A green car drives past behind the cyclist.", ["green car"], ["driving past"], []),
    (
        331,
        353,
        "A second, smaller cyclist with a backpack stands beside the first with a bicycle.",
        ["second cyclist with backpack"],
        ["standing with a bicycle beside the first cyclist"],
        ["second bicycle"],
    ),
    (
        354,
        361,
        "The two cyclists ride away up the street to the right.",
        ["two cyclists"],
        ["cycling away"],
        ["bicycles"],
    ),
    (
        375,
        395,
        "A green refuse lorry with a white cab drives up from the left, stops at the kerb, empties the green wheelie bin with its side arm, and drives off to the right.",
        ["green refuse lorry with white cab"],
        ["emptying a wheelie bin", "refuse collection"],
        ["green wheelie bin", "lifting arm"],
    ),
    (
        396,
        398,
        "The refuse lorry drives away at the far right; the emptied green bin stands at the kerb.",
        ["green refuse lorry"],
        ["driving away"],
        ["green wheelie bin"],
    ),
    (
        420,
        427,
        "A white pickup truck with flashing orange lights drives down the wet street towards the camera and passes to the left.",
        ["white pickup truck with orange lights"],
        ["driving past"],
        ["flashing orange lights"],
    ),
    (
        429,
        431,
        "A white pickup truck drives along the street from left to right with a load in its bed.",
        ["white pickup truck"],
        ["driving past"],
        [],
    ),
    (
        445,
        449,
        "A pink-and-white tanker truck drives down the street from the far right and passes to the left.",
        ["pink-and-white tanker truck"],
        ["driving past"],
        [],
    ),
    (
        452,
        453,
        "A dark sedan drives along the street from left to right.",
        ["dark sedan"],
        ["driving past"],
        [],
    ),
    (
        456,
        459,
        "A white box truck with red lettering drives along the street from left to right.",
        ["white box truck with red lettering"],
        ["driving past"],
        ["red lettering"],
    ),
]
PERSON = "person|people|man|men|woman|women|pedestrian|individual|figure|walker|jogger|runner|cyclist|rider|child|adult"
CYCLE = "bicycl|bike|cyclist|cycling|riding"
CAR = "car\\b|hatchback|suv|vehicle|sedan|crossover"
FACTS = [
    ("white car passes", 1, 3, "white", "any"),
    ("person walks towards camera", 14, 21, PERSON, "every"),
    ("that person wears dark hooded clothing", 14, 21, "hood|dark|black|navy", "any"),
    ("person on far pavement", 29, 37, PERSON, "every"),
    ("blue car passes", 35, 36, "blue", "any"),
    (
        "two people walk away",
        41,
        48,
        "two|pair|both|couple|people|pedestrians|men|women|together|side by side|and (the|a) (wo)?man",
        "every",
    ),
    ("person in white hat", 71, 78, PERSON, "every"),
    ("white hat mentioned", 71, 77, "hat|cap", "any"),
    ("dog walkers in the wet", 90, 102, "dog", "every"),
    ("two dog walkers", 90, 102, "two|pair|both|couple|people", "any"),
    ("white SUV on wet street", 104, 105, "white", "any"),
    ("cyclist with dog", 108, 115, CYCLE, "every"),
    ("dog beside cyclist", 108, 113, "dog", "any"),
    ("dog walker, large dog", 123, 132, "dog", "every"),
    ("dog walker in red", 148, 155, "dog", "any"),
    ("white SUV passes dog walker", 150, 152, "white", "any"),
    ("dog walker in pink", 162, 167, "dog", "every"),
    ("joggers", 174, 182, "jog|run", "every"),
    ("orange shirt", 174, 182, "orange", "any"),
    ("pickup truck", 183, 185, "pickup|truck", "any"),
    ("white sedan in rain", 190, 192, "white", "any"),
    ("dog walker in rain", 197, 206, "dog", "every"),
    ("silver sedan in rain", 213, 214, "silver|grey|gray|" + CAR, "any"),
    ("dark car passes", 226, 228, CAR, "any"),
    ("cyclist far side", 234, 237, CYCLE, "any"),
    ("cyclist with basket", 261, 263, CYCLE, "any"),
    ("cyclist with orange backpack", 268, 270, CYCLE, "any"),
    ("white sedan in low sun", 290, 292, "white", "any"),
    ("adult cyclist", 297, 302, CYCLE, "any"),
    ("child on bicycle", 300, 304, "child|kid|small|pink|girl|boy|young|little", "any"),
    ("person with backpack", 310, 316, PERSON, "every"),
    ("red backpack", 310, 316, "backpack|rucksack|bag", "any"),
    ("cyclist waiting at kerb", 324, 352, CYCLE, "every"),
    ("second cyclist joins", 331, 352, "two|second|another|both|pair|cyclists", "any"),
    ("cyclists ride away", 354, 358, "rid|cycl|leav|depart|away", "any"),
    ("refuse lorry present", 376, 393, "truck|lorry", "every"),
    (
        "refuse collection named",
        376,
        393,
        "garbage|refuse|waste|rubbish|collection|recycl|trash|sanitation",
        "any",
    ),
    ("bin emptied", 378, 392, "bin", "any"),
    ("pickup with orange lights", 424, 426, "pickup|truck", "any"),
    ("white pickup", 429, 431, "pickup|truck", "any"),
    ("tanker truck", 447, 449, "truck|tanker|mixer|lorry", "any"),
    ("tanker is pink", 447, 449, "pink", "any"),
    ("dark sedan passes", 452, 453, CAR, "any"),
    ("box truck", 456, 458, "truck|lorry|van", "any"),
]


def clip_of(second: int) -> int:
    return sum(second + 0.5 >= cut for cut in CUTS)


def main() -> None:
    records = []
    for second in range(DURATION):
        active = [s for s in SEGMENTS if s[0] <= second <= s[1]]
        merge = lambda index: sorted({item for s in active for item in s[index]})  # noqa: E731
        description = SecondDescription(
            caption=" ".join(s[2] for s in active) or "No activity.",
            actors=merge(3),
            actions=merge(4),
            objects=merge(5),
            change="",
            environment=ENV[clip_of(second)],
            environment_change="",
            lighting="day",
            overlay_timestamp=None,
            camera_name=None,
        )
        records.append(
            SecondRecord(
                second=second,
                shot=clip_of(second),
                t_start=float(second),
                t_end=second + 1.0,
                frames=[],
                model="claude-fable-5-2 in-session ground truth (segment level)",
                description=description,
            )
        )
    (FIXTURES / "2_ground_truth.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in records)
    )
    facts = [
        {"name": name, "start": start, "end": end, "pattern": pattern, "mode": mode}
        for name, start, end, pattern, mode in FACTS
    ]
    (FIXTURES / "2_facts.json").write_text(
        "[\n" + ",\n".join(" " + json.dumps(f) for f in facts) + "\n]\n"
    )
    active_seconds = sum(
        any(s[0] <= second <= s[1] for s in SEGMENTS) for second in range(DURATION)
    )
    print(f"wrote {len(records)} records ({active_seconds} with activity) and {len(facts)} facts")


if __name__ == "__main__":
    main()
