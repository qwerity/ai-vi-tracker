"""Write the in-session ground truth for fixture video 1 as SecondRecord JSONL."""

import json
import sys
from pathlib import Path

from vi_tracker.models import SecondDescription, SecondRecord

units = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
CAM = "20 Marion place cam"
TRUCK = "white tipper truck with green tarpaulin-covered load"
PILE = "pile of branches, garden waste and rubbish beside the cabinet"
RED = "person in long maroon robe and red headscarf"
TROLLEY = "black-and-white patterned wheeled shopping trolley"
NIGHT = "person in light knee-length coat with hair tied up"
MAT = "person with pale bald or capped head, dark sleeveless top and light grey shorts"
MATTRESS = "white mattress with circular pattern"
CAB = "grey utility cabinet with graffiti"


def ts(prefix, start, second, day):
    return f"{prefix} {start[:6]}{int(start[6:]) + second:02d} {day}"


G = {}

YARD = (
    "A paved corner of a residential estate seen from a high camera that is partly screened by "
    "tree foliage on the left. A grey utility cabinet with graffiti stands under the tree with "
    "short wooden bollards near it, a brown wooden fence runs behind, a brick building is at the "
    "top right and a dark car is parked on the street beyond. A kerb curves across the tarmac "
    "around a small weed patch. Dry daylight."
)
ESTATE = "Residential estate seen from a high camera in bright sunny daylight, dry. "
ENV = [
    (0, YARD),
    (
        5,
        YARD
        + " A pile of branches, garden waste and rubbish lies on the ground beside the cabinet.",
    ),
    (
        10,
        ESTATE + "Two-storey brick houses and back gardens fill the background, a weathered "
        "wooden fence runs along a tarmac path, and a grey rendered garden wall stands on the right "
        "with a pile of dumped rubbish and white bulk bags at its foot. A kerbed tarmac area is in "
        "the foreground.",
    ),
    (
        15,
        ESTATE + "The view has panned left: a brown fence panel joins the weathered wooden "
        "fence, a brick house with a white door stands behind it, a small weed patch grows by the "
        "kerb, and the rubbish pile by the grey wall is at the right edge.",
    ),
    (
        17,
        ESTATE + "The view has panned further left: a grey utility cabinet stands under a tree "
        "at the left, the brown and weathered fences run behind the paved area, brick houses and "
        "parked cars are beyond, and litter and a lamp-post shadow lie on the tarmac in the "
        "foreground.",
    ),
    (
        23,
        ESTATE + "The grey utility cabinet stands at the edge of dense bushes on the left, with "
        "a brown fence and a brick house with a white door behind and parked cars beyond. A kerb "
        "curves around a weed patch, and litter and a lamp-post shadow lie on the tarmac in the "
        "foreground.",
    ),
    (
        26,
        ESTATE + "The grey utility cabinet stands at the edge of dense bushes on the left, with "
        "a brown fence and a brick house with a white door behind and parked cars beyond. A pale "
        "green-and-white bag lies on the ground in front of the cabinet, and litter and a lamp-post "
        "shadow lie on the tarmac in the foreground.",
    ),
    (
        29,
        "The same paved area by the utility cabinet at night, in black-and-white infrared. Tree "
        "foliage glows white across the left, the cabinet stands under the tree, a kerb curves "
        "across the tarmac, a flat board lies on the tarmac at the right and a dark patch of debris "
        "lies in the middle. The background is dark.",
    ),
    (
        38,
        "The same paved area by the utility cabinet at night, in black-and-white infrared. Tree "
        "foliage glows white across the left, the cabinet stands under the tree with a "
        "light-coloured bag on the ground in front of it, a kerb curves across the tarmac and a flat "
        "board lies on the tarmac at the right. The background is dark.",
    ),
    (
        45,
        "The same paved area by the utility cabinet in dim early-morning daylight, with wet "
        "ground. Tree foliage fills the left, the graffitied cabinet with a blue sign stands under "
        "it with a white patterned mattress at its front, a brown fence runs behind, a grey building "
        "is at the top right and cars are parked on the street beyond.",
    ),
]
PAN = "The camera keeps panning left, following the person."
ENV_CHANGE = {
    5: "A pile of branches, garden waste and rubbish is now visible on the ground beside the "
    "cabinet, uncovered as the truck moves off.",
    7: "The truck is no longer in the scene; the pile of waste remains.",
    10: "Cut to a different recording from the same camera (28/05/2026, afternoon): the camera "
    "now points right, toward houses, gardens and a grey garden wall with dumped rubbish.",
    11: "The camera starts panning left, following the person.",
    12: PAN,
    13: PAN,
    14: PAN,
    15: "The pan has reached the brown fence panel; the grey garden wall is leaving the frame.",
    16: "A grey utility cabinet enters the frame at the left and the rubbish pile leaves it at "
    "the right.",
    17: "The rubbish pile and grey wall are out of view; the cabinet and tree are now at the left.",
    18: PAN,
    19: PAN,
    20: PAN,
    21: PAN,
    22: PAN,
    23: "The pan slows and settles on the cabinet and bushes.",
    26: "A pale green-and-white bag now lies on the ground in front of the cabinet.",
    29: "Cut to a different recording from the same camera (26/05/2026, late evening): night "
    "infrared view of the cabinet area, with a flat board and debris on the tarmac.",
    38: "A light-coloured bag is now on the ground in front of the cabinet.",
    45: "Cut to a different recording from the same camera (03/05/2026, early morning): colour "
    "daylight, wet ground, and a mattress at the front of the cabinet.",
    46: "The mattress now leans unattended against the front of the cabinet.",
}


def env_for(i):
    return [text for start, text in ENV if start <= i][-1]


def add(i, caption, actors, actions, objects, change, lighting, stamp):
    G[i] = SecondDescription(
        caption=caption,
        actors=actors,
        actions=actions,
        objects=objects,
        change=change,
        environment=env_for(i),
        environment_change=ENV_CHANGE.get(i, ""),
        lighting=lighting,
        overlay_timestamp=stamp,
        camera_name=CAM if stamp else None,
    )


def fri(i):
    return (
        f"05/06/2026 09:51:{42 + i} FRI"
        if i >= 2
        else ("05/06/2026 09:51:44 FRI" if i == 1 else None)
    )


add(
    0,
    "A white tipper truck with a green tarpaulin over its load is parked beside a grey utility cabinet. A person in a light top climbs into the cab through the open driver's door.",
    ["person in light top with short dark hair", TRUCK],
    ["climbing into the driver's seat"],
    [CAB, "brown fence", "open driver's door"],
    "",
    "day",
    fri(0),
)
add(
    1,
    "The truck's driver's door is now closed and the truck stays parked beside the cabinet. Nobody is visible outside the vehicle.",
    [TRUCK],
    ["parked"],
    [CAB, "brown fence"],
    "Driver's door closed; the person is inside the cab.",
    "day",
    fri(1),
)
add(
    2,
    "The truck remains parked beside the cabinet. Nobody is visible outside.",
    [TRUCK],
    ["parked"],
    [CAB, "brown fence"],
    "",
    "day",
    fri(2),
)
add(
    3,
    "The truck remains parked beside the cabinet. Nobody is visible outside.",
    [TRUCK],
    ["parked"],
    [CAB, "brown fence"],
    "",
    "day",
    fri(3),
)
add(
    4,
    "The truck starts to pull forward away from the cabinet, heading toward the lower right of the frame.",
    [TRUCK],
    ["pulling away"],
    [CAB, "brown fence"],
    "The truck begins to move.",
    "day",
    fri(4),
)
add(
    5,
    "The truck drives forward toward the lower right. Where it stood, a pile of branches, garden waste and rubbish is revealed on the ground beside the cabinet, and the truck's mesh tailgate hangs open.",
    [TRUCK],
    ["driving away"],
    [PILE, "open mesh tailgate", CAB],
    "A dumped pile of waste becomes visible beside the cabinet.",
    "day",
    fri(5),
)
add(
    6,
    "The truck leaves the frame at the lower right with its mesh tailgate hanging open. The pile of waste stays beside the cabinet.",
    [TRUCK],
    ["driving out of frame"],
    [PILE, "open mesh tailgate", CAB],
    "The truck is almost out of view.",
    "day",
    fri(6),
)
add(
    7,
    "The truck has gone; only the edge of its tailgate is briefly visible at the bottom right. The pile of branches and rubbish remains beside the cabinet.",
    [],
    [],
    [PILE, CAB, "brown fence"],
    "The truck has left the frame.",
    "day",
    fri(7),
)
for i in (8, 9):
    add(
        i,
        "The yard is empty. The pile of branches, garden waste and rubbish lies on the ground beside the cabinet.",
        [],
        [],
        [PILE, CAB, "brown fence"],
        "",
        "day",
        fri(i),
    )


def thu(sec):
    return f"28/05/2026 16:03:{sec:02d} THU"


RUB = "pile of dumped rubbish with white bulk bags by a grey garden wall"
WALK = ["walking", "pulling a wheeled trolley", "carrying a white bag"]
add(
    10,
    "A person in a long maroon robe and red headscarf walks out of a path between a wooden fence and a grey wall, carrying a white bag and pulling a patterned shopping trolley. A pile of dumped rubbish lies by the grey wall on the right.",
    [RED],
    WALK,
    [TROLLEY, "white plastic bag", RUB, "wooden fence"],
    "",
    "day",
    thu(14),
)
for i, sec in ((11, 15), (12, 16), (13, 17), (14, 18)):
    add(
        i,
        "The person in the maroon robe walks left along the wooden fence, carrying the white bag and pulling the trolley, while the camera pans to follow. The rubbish pile stays by the grey wall on the right.",
        [RED],
        WALK,
        [TROLLEY, "white plastic bag", RUB, "wooden fence"],
        "",
        "day",
        thu(sec),
    )
add(
    15,
    "The person continues left past a brown fence panel with the white bag and trolley. The rubbish pile is now at the right edge of the frame.",
    [RED],
    WALK,
    [TROLLEY, "white plastic bag", RUB, "brown fence"],
    "",
    "day",
    thu(19),
)
add(
    16,
    "The person keeps walking left along the brown fence with the bag and trolley. A grey utility cabinet comes into view at the left as the camera pans.",
    [RED],
    WALK,
    [TROLLEY, "white plastic bag", "brown fence", "grey utility cabinet"],
    "The cabinet enters the frame; the rubbish pile leaves it.",
    "day",
    thu(20),
)
add(
    17,
    "The person walks left across the paved area toward the grey utility cabinet, carrying the white bag and pulling the trolley.",
    [RED],
    WALK,
    [TROLLEY, "white plastic bag", "grey utility cabinet", "brown fence"],
    "",
    "day",
    thu(21),
)
add(
    18,
    "The person walks on toward the cabinet with the bag and trolley. Pieces of litter lie on the ground in the foreground.",
    [RED],
    WALK,
    [TROLLEY, "white plastic bag", "grey utility cabinet", "litter on the ground"],
    "",
    "day",
    thu(22),
)
add(
    19,
    "The person keeps walking toward the cabinet with the white bag and trolley.",
    [RED],
    WALK,
    [TROLLEY, "white plastic bag", "grey utility cabinet", "litter on the ground"],
    "",
    "day",
    thu(22),
)
add(
    20,
    "The person nears the cabinet, still carrying the white bag, with the trolley now on their left side.",
    [RED],
    WALK,
    [TROLLEY, "white plastic bag", "grey utility cabinet", "litter on the ground"],
    "",
    "day",
    thu(23),
)
add(
    21,
    "The person is a few steps from the cabinet with the trolley and white bag.",
    [RED],
    WALK,
    [TROLLEY, "white plastic bag", "grey utility cabinet"],
    "",
    "day",
    thu(24),
)
add(
    22,
    "The person approaches the front of the cabinet beside the bushes with the trolley and white bag.",
    [RED],
    WALK,
    [TROLLEY, "white plastic bag", "grey utility cabinet", "bushes"],
    "",
    "day",
    thu(24),
)
add(
    23,
    "The person reaches the cabinet at the edge of the bushes, holding the white bag and the trolley.",
    [RED],
    ["arriving at the cabinet", "carrying a white bag"],
    [TROLLEY, "white plastic bag", "grey utility cabinet", "bushes"],
    "",
    "day",
    thu(25),
)
add(
    24,
    "The person stands at the left front corner of the cabinet beside the bushes, bending over the trolley with the white bag in hand.",
    [RED],
    ["standing at the cabinet", "bending over the trolley"],
    [TROLLEY, "white plastic bag", "grey utility cabinet", "bushes"],
    "The person has stopped at the cabinet.",
    "day",
    thu(26),
)
add(
    25,
    "The person bends down at the left side of the cabinet and moves partly into the shadow of the bushes, with the trolley beside the cabinet.",
    [RED],
    ["bending down", "moving into the bushes"],
    [TROLLEY, "grey utility cabinet", "bushes"],
    "The person is partly hidden by foliage.",
    "day",
    thu(27),
)
add(
    26,
    "The person is mostly hidden in shadow under the bushes left of the cabinet. The patterned trolley stands at the cabinet's corner and a pale green-and-white bag now lies on the ground in front of the cabinet.",
    [RED],
    ["crouching in the bushes"],
    [TROLLEY, "pale bag on the ground", "grey utility cabinet", "bushes"],
    "A pale bag has been put down on the ground in front of the cabinet.",
    "day",
    thu(28),
)
add(
    27,
    "The person is barely visible in the shadow behind the foliage left of the cabinet. The trolley and the pale bag on the ground stay where they are.",
    [RED],
    ["staying in the bushes"],
    [TROLLEY, "pale bag on the ground", "grey utility cabinet", "bushes"],
    "",
    "day",
    thu(29),
)
add(
    28,
    "Only a dark shape of the person and the patterned trolley can be made out in the shadow under the tree left of the cabinet. The pale bag is still on the ground in front of the cabinet.",
    [RED],
    ["staying in the bushes"],
    [TROLLEY, "pale bag on the ground", "grey utility cabinet", "bushes"],
    "",
    "day",
    thu(30),
)


def tue(sec):
    return f"26/05/2026 23:06:{sec:02d} TUE"


NOBJ = ["light-coloured bag", "utility cabinet", "flat board lying on the tarmac"]
add(
    29,
    "Night infrared view of the paved area. A person in a light knee-length coat with hair tied up walks away from the camera toward the utility cabinet, carrying a light-coloured bag.",
    [NIGHT],
    ["walking toward the cabinet", "carrying a bag"],
    NOBJ,
    "",
    "night_ir",
    None,
)
add(
    30,
    "The person walks across the tarmac toward the cabinet with the bag in their left hand.",
    [NIGHT],
    ["walking toward the cabinet", "carrying a bag"],
    NOBJ,
    "",
    "night_ir",
    None,
)
for i, sec in ((31, 9), (32, 10)):
    add(
        i,
        "The person keeps walking across the tarmac toward the cabinet, carrying the bag.",
        [NIGHT],
        ["walking toward the cabinet", "carrying a bag"],
        NOBJ,
        "",
        "night_ir",
        tue(sec),
    )
add(
    33,
    "The person steps over the kerb line and continues toward the cabinet with the bag.",
    [NIGHT],
    ["walking toward the cabinet", "carrying a bag"],
    NOBJ,
    "",
    "night_ir",
    tue(11),
)
add(
    34,
    "The person closes in on the cabinet under the overhanging tree, still carrying the bag.",
    [NIGHT],
    ["walking toward the cabinet", "carrying a bag"],
    NOBJ,
    "",
    "night_ir",
    tue(12),
)
add(
    35,
    "The person arrives at the left front of the cabinet with the bag.",
    [NIGHT],
    ["arriving at the cabinet", "carrying a bag"],
    NOBJ,
    "",
    "night_ir",
    tue(13),
)
add(
    36,
    "The person stands facing the front of the cabinet with the bag held low in their left hand.",
    [NIGHT],
    ["standing at the cabinet", "holding a bag"],
    NOBJ,
    "The person has stopped at the cabinet.",
    "night_ir",
    tue(14),
)
add(
    37,
    "The person stays at the cabinet and lowers the bag toward the ground at its base.",
    [NIGHT],
    ["standing at the cabinet", "putting a bag down"],
    NOBJ,
    "",
    "night_ir",
    tue(15),
)
add(
    38,
    "The person steps away to the left under the tree branches. The light-coloured bag is left on the ground in front of the cabinet.",
    [NIGHT],
    ["leaving a bag at the cabinet", "walking away"],
    ["light-coloured bag on the ground", "utility cabinet"],
    "The bag is now on the ground and the person is leaving.",
    "night_ir",
    tue(16),
)
add(
    39,
    "The person walks away to the left under the tree, partly hidden by branches. The bag stays on the ground in front of the cabinet.",
    [NIGHT],
    ["walking away"],
    ["light-coloured bag on the ground", "utility cabinet"],
    "",
    "night_ir",
    tue(17),
)
add(
    40,
    "The person is a faint figure in the dark under the tree left of the cabinet, walking away. The bag remains by the cabinet.",
    [NIGHT],
    ["walking away"],
    ["light-coloured bag on the ground", "utility cabinet"],
    "",
    "night_ir",
    tue(18),
)
add(
    41,
    "The person moves further away under the tree and is only faintly visible. The bag remains by the cabinet.",
    [NIGHT],
    ["walking away"],
    ["light-coloured bag on the ground", "utility cabinet"],
    "",
    "night_ir",
    tue(19),
)
add(
    42,
    "The person is barely visible behind the branches at the left. The bag remains by the cabinet.",
    [NIGHT],
    ["walking away"],
    ["light-coloured bag on the ground", "utility cabinet"],
    "",
    "night_ir",
    tue(20),
)
add(
    43,
    "The person is almost out of sight under the tree. The bag remains on the ground in front of the cabinet.",
    [NIGHT],
    ["walking away"],
    ["light-coloured bag on the ground", "utility cabinet"],
    "",
    "night_ir",
    tue(21),
)
add(
    44,
    "Nobody is clearly visible. The light-coloured bag lies on the ground in front of the cabinet.",
    [],
    [],
    ["light-coloured bag on the ground", "utility cabinet"],
    "The person has gone from view.",
    "night_ir",
    tue(22),
)


def sun(sec):
    return f"03/05/2026 05:21:{sec:02d} SUN"


MOBJ = [MATTRESS, CAB, "brown fence"]
add(
    45,
    "Daylight view of the wet paved area. A person in a dark sleeveless top and light grey shorts stands at the utility cabinet holding a white patterned mattress upright against it.",
    [MAT],
    ["propping a mattress against the cabinet"],
    MOBJ,
    "",
    "day",
    None,
)
add(
    46,
    "The person lets go of the mattress, which now leans against the front of the cabinet, and turns to the left.",
    [MAT],
    ["leaving a mattress against the cabinet", "turning away"],
    MOBJ,
    "The mattress is left leaning on the cabinet.",
    "day",
    None,
)
add(
    47,
    "The person walks away to the left toward the bushes, leaving the mattress leaning against the cabinet.",
    [MAT],
    ["walking away"],
    MOBJ,
    "The person is leaving.",
    "day",
    sun(39),
)
add(
    48,
    "The person walks off to the left and is partly hidden behind the tree foliage. The mattress stays against the cabinet.",
    [MAT],
    ["walking away"],
    MOBJ,
    "",
    "day",
    sun(40),
)
add(
    49,
    "The person is barely visible behind the foliage at the left. The mattress stays against the cabinet.",
    [MAT],
    ["walking away"],
    MOBJ,
    "",
    "day",
    sun(41),
)
add(
    50,
    "Nobody is clearly visible. The mattress leans against the front of the cabinet.",
    [],
    [],
    MOBJ,
    "The person has gone from view.",
    "day",
    sun(42),
)
for i, sec in ((51, 43), (52, 44), (53, 45)):
    add(
        i,
        "The area is empty. The mattress leans against the front of the cabinet.",
        [],
        [],
        MOBJ,
        "",
        "day",
        sun(sec),
    )

assert sorted(G) == list(range(len(units))), "every unit needs a description"
with out.open("w", encoding="utf-8") as handle:
    for unit in units:
        record = SecondRecord(
            second=unit["second"],
            shot=unit["shot"],
            t_start=unit["t_start"],
            t_end=unit["t_end"],
            frames=unit["frames"],
            model="claude-fable-5-2 in-session ground truth",
            description=G[unit["unit"]],
        )
        handle.write(record.model_dump_json() + "\n")
print("wrote", len(units), "records to", out)
