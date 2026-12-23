from nb_common import *
from hd_prompts import TEXT, TEXT2, Q
import comfy.sample, numpy as np, json
from PIL import Image

D = {n: (p, x) for n, p, x in TEXT + TEXT2}
SEL = [
    ("dragons", 22, "Is there a person holding a sign?"),
    ("mug", 33, "Is there a mug on a desk or table?"),
    ("screen", 33, "Is there an old computer monitor?"),
    ("grave", 11, "Is there a stone in a forest?"),
    ("bakery", 66, "Is there a sign?"),
    ("note", 66, "Is there a paper note?"),
]


def save(vae, z, f):
    im = vae.decode(z)
    im = im.reshape(-1, *im.shape[-3:])[0]
    Image.fromarray((im.float().cpu().nan_to_num().numpy() * 255).clip(0, 255).astype(np.uint8)).save(f)
