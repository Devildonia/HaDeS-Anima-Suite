import os

os.chdir(os.environ["LAB_DIR"])
import json, sys
from PIL import Image, ImageDraw

F = [x for x in json.load(open("v2/fix.json")) if x["why"] == "fix" and x.get("att")][int(sys.argv[1]) : int(sys.argv[1]) + 10]
A = sys.argv[2].split(",")
X = Image.new("RGB", (2300, 250 * (len(A) + 1)), "white")
d = ImageDraw.Draw(X)
for c, x in enumerate(F):
    X.paste(Image.open(f"v2/raw/{x['i']:04d}.png").resize((230, 230)), (c * 230, 0))
    for r, n in enumerate(A):
        y = x["att"].get(n)
        if y:
            X.paste(Image.open(f"v2/fixed/{x['i']:04d}_{n}.png").resize((230, 230)), (c * 230, (r + 1) * 250))
            d.text(
                (c * 230 + 3, (r + 1) * 250 + 231),
                f"{x['i']} s{y['seam']:.2f} e{y['edge']:.0f} {'ok' if y['ok'] else 'NO'} {'cut' if y['cut'] else ''}",
                fill="black",
                font_size=15,
            )
X.save("v2/sheet.png")
