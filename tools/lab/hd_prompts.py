Q = "masterpiece, best quality, score_7, safe, "
HARD = [
    (
        "five_cats",
        "exactly five cats sitting in a row on a wall, the middle cat is black, the other four cats are white",
        ["Are there exactly five cats?", "Is the middle cat black?", "Are all the other cats white?"],
    ),
    (
        "back2back",
        "2girls, standing back to back with their backs touching, facing opposite directions, side view, the girl on the left has red hair, the girl on the right has blue hair",
        ["Are the two people standing back to back, facing opposite directions?", "Does the person on the left have red hair?", "Does the person on the right have blue hair?"],
    ),
    (
        "piggyback",
        "a small girl with green hair carrying a tall man with white hair on her back, piggyback ride, the man wears a black suit",
        ["Is one person carrying another on their back?", "Is the carrier the green-haired girl?", "Is the carried person the white-haired man?"],
    ),
    (
        "four_shirts",
        "4boys standing in a row, from left to right their shirts are red, green, blue and yellow",
        [
            "Are there exactly four people?",
            "Is the first shirt from the left red?",
            "Is the second shirt from the left green?",
            "Is the third shirt from the left blue?",
            "Is the fourth shirt from the left yellow?",
        ],
    ),
    (
        "arrow",
        "an elf with pink hair aiming a bow at an apple placed on top of the head of a boy with blond hair, side view",
        ["Is a pink-haired character aiming a bow?", "Is there an apple on top of the boy's head?", "Is the bow aimed towards the boy?"],
    ),
    (
        "stack",
        "a red cube on top of a blue sphere, the blue sphere is on top of a green pyramid, plain background, no humans",
        ["Is there a red cube at the top?", "Is there a blue sphere directly under the cube?", "Is there a green pyramid at the bottom?"],
    ),
    (
        "handcuff",
        "a policewoman with short black hair handcuffing a thief with long orange hair, the thief wears a striped shirt",
        ["Is the black-haired person dressed as police?", "Does the orange-haired person wear a striped shirt?", "Is the orange-haired person being handcuffed?"],
    ),
    (
        "mirror",
        "a girl in a white dress looking into a mirror, her reflection in the mirror wears a black dress",
        ["Is there a mirror showing a reflection?", "Does the real girl wear a white dress?", "Does the reflection wear a black dress?"],
    ),
    (
        "umbrellas",
        "3girls walking in the rain, only the girl in the middle has an umbrella, the umbrella is yellow, the girls on the left and right are wet",
        ["Are there exactly three people?", "Is there exactly one umbrella?", "Is the umbrella held by the person in the middle?", "Is the umbrella yellow?"],
    ),
    (
        "lefthand",
        "1boy facing the viewer, a flame floating above one palm and a block of ice floating above the other palm, one eye is red and the other eye is blue",
        ["Is there a flame above one hand?", "Is there ice above the other hand?", "Are the two eyes of different colors, one red and one blue?"],
    ),
    (
        "tablecount",
        "a table seen from above with one plate, two forks, three spoons and four cups",
        ["Is there exactly one plate?", "Are there exactly two forks?", "Are there exactly three spoons?", "Are there exactly four cups?"],
    ),
    (
        "cat_dog",
        "a cat wearing a blue hat riding a dog wearing a red scarf, the dog is jumping over a fence",
        ["Is the cat on the dog's back?", "Does the cat wear a blue hat?", "Does the dog wear a red scarf?", "Is the dog jumping over a fence?"],
    ),
]
TEXT = [
    ("open", 'a wooden sign hanging on a cafe door with the text "OPEN"', "OPEN"),
    ("dragons", '1girl holding a sign with the text "BEWARE OF DRAGONS"', "BEWARE OF DRAGONS"),
    ("moon", 'a book cover with the title "The Last Moon Garden"', "The Last Moon Garden"),
    ("neon", 'a neon sign on a brick wall that says "Midnight Ramen 24h"', "Midnight Ramen 24h"),
    ("bubble", 'a boy with a speech bubble that says "I forgot my umbrella again!"', "I forgot my umbrella again!"),
    ("chalk", 'a chalkboard with the handwritten text "Today: soup, bread and coffee"', "Today: soup, bread and coffee"),
]
TEXT2 = [
    ("bakery", 'no humans, a bakery shop sign with the text "Golden Crust Bakery"', "Golden Crust Bakery"),
    ("road", 'no humans, a road sign in the desert with the text "NEXT WATER 90 MILES"', "NEXT WATER 90 MILES"),
    ("mug", 'no humans, a white mug on a desk with the printed text "World\'s Okayest Wizard"', "World's Okayest Wizard"),
    ("cover", 'no humans, a closed fantasy book with the title "Whispers of the Frozen Clock"', "Whispers of the Frozen Clock"),
    ("note", 'no humans, a paper note on a fridge with the handwritten text "Buy milk, eggs and dragon food"', "Buy milk, eggs and dragon food"),
    ("poster", 'no humans, a travel poster of a lighthouse with the text "Visit Harbor Island"', "Visit Harbor Island"),
    ("screen", 'no humans, an old computer screen with the green text "SYSTEM FAILURE: TRY AGAIN"', "SYSTEM FAILURE: TRY AGAIN"),
    ("grave", 'no humans, a stone sign in a forest with the carved text "Turn back, traveler"', "Turn back, traveler"),
]
