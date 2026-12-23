from v2_common import *
from w_words import *

FR = "{w}|The {w}|My {w}|{w} Club|Old {w}|Red {w} Shop|{w} Street|Free {w}|{w} for sale|Welcome {w}|No {w} here|{w} and Coffee|Big {w}|I love {w}|{w} 24|The Secret {w}|Lucky {w}|{w} Market".split(
    "|"
)
PL = "a wooden sign on a door|a shop sign above a store entrance|a neon sign on a brick wall|a road sign beside a road|a white mug on a desk|a closed book on a table, with the title|a paper note on a corkboard|a travel poster of a city|an old computer screen|a stone sign in a garden|a chalkboard on a wall|a cardboard box on the floor|a t-shirt on a hanger|a banner over a street|a metal plate on a door|a cake with icing letters|a cloth bag|a billboard at sunset|a cafe window with painted letters|a wooden crate in a warehouse".split(
    "|"
)
r = random.Random(5)
it = []
for w in UNK + KNO:
    for f, pl in zip(r.sample(FR, 18), r.sample(PL, 18)):
        t = f.format(w=w)
        k = r.random()
        t = t.upper() if k < 0.3 else (t.lower().capitalize() if k < 0.45 else t)
        it.append(dict(i=len(it), w=w.lower(), text=t, cap=f'no humans, {pl}{" " if pl.endswith("title") else " with the text "}"{t}"'))
json.dump(it, open(O + "/items.json", "w"), indent=0)
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))
    C = [e(Q + x["cap"]) for x in it]
    ng = e(NEG)
    m = comfy.sd.load_diffusion_model(get("diffusion_models", "Anima HaDeS v3.0.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    t0 = time.time()
    for i, cd in enumerate(C):
        f = f"{O}/raw/{i:04d}.png"
        if not os.path.exists(f):
            lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
            save(vae, comfy.sample.sample(m, comfy.sample.prepare_noise(lat, 8000 + i), 18, 4.5, "euler", "normal", cd, ng, lat, seed=8000 + i), f)
print("CHK gen", len(it), round(time.time() - t0), "s")
