from ab_common import *
import re, difflib

O = S + "/mvp"
norm = lambda x: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", x.lower())).strip()
ADJ = "Silver Crimson Quiet Lucky Hidden Broken Gentle Royal Velvet Ancient Brave Electric Lonely Wild Secret Tiny Giant Mystic Sleepy Cosmic Rusty Happy Midday Northern Hollow Bright Sour Fresh Local Final".split()
NOUN = "Lantern Garage Orchard Station Market Library Theater Pharmacy Museum Kitchen Laundry Castle River Mountain Rabbit Falcon Whale Tiger Penguin Engine Mirror Candle Pirate Knight Princess Robot Planet Comet Thunder Rainbow Pepper Butter Noodle Honey Cherry Lemon Pumpkin Cookie Coffee Guitar Piano Compass Anchor Umbrella Ticket Letter Pillow Blanket Hammer Bridge Village Forest Desert Valley Winter Summer Autumn Sunday Friday Morning Evening Journey Promise Danger Victory Freedom Silence Breakfast Dinner Holiday".split()
NOUN = [n for n in NOUN if n != "Umbrella"]
FR = "Please keep the {n} closed|Do not feed the {n}|Beware of the {n}|Welcome to {a} {n}|{a} {n}|{n} and {n2}|The {a} {n}|Return of the {a} {n}|{n} for sale|No {n} allowed|Closed on {n}|{num} {n}s left|Meet me at the {n}|The {n} under the {n2}|{a} {n} Festival|I love my {n}|Where is my {n}?|Free {n} inside|{n} {num}|Lost {n}: call {num}|Keep calm and find the {n}|{n}".split(
    "|"
)
FR = [f for f in FR if not f.startswith("Beware")]
PL = "a wooden sign hanging on a door|a shop sign|a neon sign on a brick wall|a road sign beside a road|a white mug on a desk|a closed book on a table, the title on the cover is|a paper note on a corkboard|a travel poster on a wall|an old computer screen|a stone sign in a garden|a chalkboard on a wall|a cardboard box on the floor|a t-shirt on a hanger|a banner over a street|a train station sign|a glass bottle with a label|a tin can with a label|a metal plate on a door|a flag on a pole|a cake with icing letters|a newspaper headline|a tombstone at night|a movie ticket|a cloth bag".split(
    "|"
)
r = random.Random(7)
BAN = set(w for _, _, x in TEXT + TEXT2 for w in norm(x).split()) - set("the of and i my a on".split())
items = []
seen = set()
while len(items) < 400:
    p = r.choice(FR).format(n=r.choice(NOUN), n2=r.choice(NOUN), a=r.choice(ADJ), num=r.randint(2, 999))
    if r.random() < 0.3:
        p = p.upper()
    if set(norm(p).split()) & BAN or norm(p) in seen:
        continue
    seen.add(norm(p))
    pl = r.choice(PL)
    items.append(dict(i=len(items), text=p, cap=f'{pl} "{p}"' if pl.endswith(" is") else f'{pl} with the text "{p}"'))
print("CHK banned words", len(BAN), "sample", [x["text"] for x in items[:8]], flush=True)
STY = ["anime illustration, soft cel shading", "detailed anime background art", "digital painting, anime style, warm light", "clean anime key visual"]
get = lambda k, n: folder_paths.get_full_path_or_raise(k, n)
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))
    C = [e(f"{STY[x['i'] % 4]} of {x['cap']}. The text is large, centered and clearly readable. No other text.") for x in items]
    ng = e("")
    m = comfy.sd.load_diffusion_model(get("diffusion_models", "HaDeS_MOSS_v1.0_Turbo.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "flux2-vae.safetensors")))
    t0 = time.time()
    for x, cd in zip(items, C):
        f = f"{O}/img/{x['i']:04d}.png"
        if not os.path.exists(f):
            lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 128, 48, 48))
            save(vae, comfy.sample.sample(m, comfy.sample.prepare_noise(lat, 1000 + x["i"]), 8, 1.0, "euler", "simple", cd, ng, lat, seed=1000 + x["i"]), f)
    print("CHK images", round(time.time() - t0), "s", flush=True)
    del m
    mm.unload_all_models()
    t0 = time.time()
    for x in items:
        im = torch.from_numpy(np.asarray(Image.open(f"{O}/img/{x['i']:04d}.png").convert("RGB")).astype(np.float32) / 255)[None]
        x["read"] = (
            c.decode(
                c.generate(
                    c.tokenize(
                        "Read all the text written in this image. Copy it exactly letter by letter, including any misspelling. If there is no text answer NONE. Answer only with the text.",
                        image=im,
                        min_length=1,
                        thinking=False,
                    ),
                    do_sample=False,
                    max_length=40,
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
        x["ok"] = norm(x["read"]) == norm(x["text"])
json.dump(items, open(O + "/items.json", "w"), indent=0)
print("CHK ok", sum(x["ok"] for x in items), "/", len(items), round(time.time() - t0), "s")
