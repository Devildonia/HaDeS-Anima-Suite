Q = "masterpiece, best quality, score_7, safe, "
P = [  # name, prompt, yes/no checks (all should be "yes")
    (
        "two_girls_swap",
        Q + "2girls, side by side, the girl on the left has short red hair and a blue dress, the girl on the right has long green hair and a yellow kimono",
        [
            "Are there exactly two people?",
            "Does the person on the left have red hair?",
            "Does the person on the left wear blue?",
            "Does the person on the right have green hair?",
            "Does the person on the right wear yellow?",
        ],
    ),
    (
        "cat_on_head",
        Q + "1boy, black hair, glasses, orange cat sleeping on top of his head, holding a blue umbrella in one hand and a red book in the other hand",
        ["Is a cat on top of the person's head?", "Is the cat orange?", "Is the umbrella blue?", "Is the person holding a red book?", "Does the person wear glasses?"],
    ),
    (
        "feeding",
        Q + "2girls, a girl with white hair and wolf ears is feeding a strawberry to a girl with black hair and a maid outfit, indoors, cafe",
        [
            "Are there exactly two people?",
            "Does the person with white hair have animal ears?",
            "Does the black-haired person wear a maid outfit?",
            "Does the white-haired person hold a strawberry towards the other person's mouth?",
        ],
    ),
    (
        "three_objects",
        Q + "still life, no humans, a wooden table with exactly three green apples on the left, one red teapot in the center and two yellow candles on the right",
        ["Are there exactly three green apples?", "Is there a red teapot?", "Is the teapot between the apples and the candles?", "Are there exactly two yellow candles?"],
    ),
    (
        "knight_dragon",
        Q + "a tiny knight in golden armor riding on the back of a huge blue dragon that is flying above a pink castle, wide shot",
        ["Is the knight riding on the dragon's back?", "Is the armor golden?", "Is the dragon blue?", "Is there a pink castle below the dragon?"],
    ),
    (
        "trio",
        Q
        + "1girl, 2boys, standing in a row, the girl in the middle has pink twintails and a white hoodie, the boy on the left is tall with blond hair and a black suit, the boy on the right has blue hair and a red jacket",
        [
            "Are there exactly three people?",
            "Does the person in the middle have pink twintails?",
            "Does the person on the left wear a black suit?",
            "Does the person on the left have blond hair?",
            "Does the person on the right have blue hair?",
            "Does the person on the right wear a red jacket?",
        ],
    ),
    (
        "back_to_back",
        Q + "1girl, 1boy, standing back to back, the girl with purple hair holds a spear, the boy with silver hair holds a shield, night, full moon, snow",
        [
            "Are two people standing back to back?",
            "Does the purple-haired person hold a spear?",
            "Does the silver-haired person hold a shield?",
            "Is there a full moon?",
            "Is there snow?",
        ],
    ),
    (
        "robot_painter",
        Q + "a small round green robot painting a portrait of a white rabbit on a canvas, while a real white rabbit sits on a red stool in front of it, art studio",
        ["Is there a green robot?", "Is the robot painting on a canvas?", "Is a rabbit painted on the canvas?", "Is a real rabbit sitting on a stool?", "Is the stool red?"],
    ),
]
