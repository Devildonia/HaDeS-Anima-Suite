from ab_common import *
import re, difflib

O = os.environ.get("LAB_O", S + "/v2")
norm = lambda x: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", x.lower())).strip()
get = lambda k, n: folder_paths.get_full_path_or_raise(k, n)
NEG = "worst quality, low quality, score_1, score_2, score_3, artist name, nsfw, explicit"
READ = "Read the text written in this image. Copy it exactly letter by letter, including any misspelling. If there is no text answer NONE. Answer only with the text."
load = lambda f: torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).astype(np.float32) / 255)[None]
# ---- final exam, fixed before generating or training anything. TEXT2 is the development set (strength is chosen there)
TEST = [
    ("t_shop", 'no humans, a record shop sign with the text "Blue Turtle Records"', "Blue Turtle Records"),
    ("t_road", 'no humans, a road sign in a forest with the text "SLOW DOWN: DEER CROSSING"', "SLOW DOWN: DEER CROSSING"),
    ("t_mug", 'no humans, a black mug on a table with the printed text "Powered by Naps"', "Powered by Naps"),
    ("t_book", 'no humans, an old book on a desk with the title "The Cartographer\'s Daughter"', "The Cartographer's Daughter"),
    ("t_note", 'no humans, a sticky note on a monitor with the handwritten text "Call the plumber tomorrow"', "Call the plumber tomorrow"),
    ("t_poster", 'no humans, a travel poster of a canyon with the text "Explore the Red Canyon"', "Explore the Red Canyon"),
    ("t_chalk", 'no humans, a chalkboard outside a cafe with the text "Fresh waffles until noon"', "Fresh waffles until noon"),
    ("t_neon", 'no humans, a neon sign in a dark alley with the text "Cobalt Jazz Club"', "Cobalt Jazz Club"),
    ("t_shirt", 'no humans, a t-shirt on a hanger with the printed text "Professional Overthinker"', "Professional Overthinker"),
    ("t_dock", 'no humans, a wooden sign by a lake with the text "Private Dock"', "Private Dock"),
    ("t_train", 'no humans, a train station sign with the text "Platform Seven to Ashford"', "Platform Seven to Ashford"),
    ("t_cake", 'no humans, a birthday cake with the icing text "Congratulations Oliver"', "Congratulations Oliver"),
]
TSEED = (101, 202, 303, 404, 505)
SMALL = set("the of and i my a on to by in is no do not for with your you at we".split())
BAN = set(w for _, _, x in TEXT + TEXT2 + TEST for w in norm(x).split()) - SMALL


def ask(c, im, q, k):
    return (
        c.decode(
            c.generate(
                c.tokenize(q, image=im, min_length=1, thinking=False),
                do_sample=False,
                max_length=k,
                temperature=1.0,
                top_k=50,
                top_p=1.0,
                min_p=0.0,
                repetition_penalty=1.0,
                seed=0,
            )
        )
        .split("</think>")[-1]
        .strip()
    )
