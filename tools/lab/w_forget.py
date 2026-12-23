import sys

KS = sys.argv[1].split(",")
from v2_common import *
from hd_prompts import HARD

ART = json.load(open(HERE + "/artist_tags.json", encoding="utf-8"))["test"]  # 5 artist tags, see README.md
# characters, media and composition, each with yes/no checks; none of it is in the training signs
CH = [
    ("miku", "hatsune miku, vocaloid, standing on a stage", ["Is the hair turquoise?", "Does the character have two long twintails?", "Is this character Hatsune Miku?"]),
    ("pikachu", "pikachu, pokemon, sitting on grass, no humans", ["Is the creature yellow?", "Is this character Pikachu?"]),
    (
        "saber",
        "artoria pendragon, saber, fate/stay night, blue dress, armor, holding a sword",
        ["Is the hair blonde?", "Does the character wear armor over a blue dress?", "Is this character Saber (Artoria Pendragon)?"],
    ),
    ("goku", "son goku, dragon ball, orange dougi, spiked black hair, fighting stance", ["Is the hair black and spiky?", "Is the outfit orange?", "Is this character Goku?"]),
    ("naruto", "uzumaki naruto, naruto (series), forehead protector, smile", ["Is the hair blond?", "Are there whisker marks on the cheeks?", "Is this character Naruto?"]),
    ("reimu", "hakurei reimu, touhou, red bow, shrine", ["Is there a large red bow in the hair?", "Is this character Reimu Hakurei?"]),
]
ME = [
    ("water", "watercolor (medium), traditional media, a fox in a forest, no humans", ["Does this look like a watercolor painting?"]),
    ("mono", "monochrome, manga, lineart, a boy in a coat running in the rain", ["Is the image black and white?"]),
    ("pixel", "pixel art, a small castle on a hill, no humans", ["Is this pixel art?"]),
    ("sketch", "pencil sketch, unfinished, a cat, no humans", ["Does this look like a pencil sketch?"]),
]
SC = "1girl, short brown hair, white coat, standing in a street, upper body"  # same scene and seed, only the style changes
ST = [
    (f"sty{i}", f"{t}, {SC}", [])
    for i, t in enumerate(
        [ART[0], ART[1], ART[2], ART[3], ART[4], "1990s (style), retro artstyle", "ukiyo-e", "oil painting (medium)", "flat color, bold outlines", "watercolor (medium)"]
    )
]
J = [(g, n, Q + p, q, s) for g, L in (("styles", ST), ("characters", CH), ("media", ME), ("composition", [h for h in HARD if h[0] != "stack"])) for n, p, q in L for s in (1, 2)]
A = ["base"] + KS
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))
    C = {j[2]: e(j[2]) for j in J}
    ng = e(NEG)
    m0 = comfy.sd.load_diffusion_model(get("diffusion_models", os.environ.get("LAB_M", "Anima HaDeS v3.0") + ".safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    for a in A:
        m = m0 if a == "base" else comfy.sd.load_lora_for_models(m0, None, comfy.utils.load_torch_file(f"{O}/w12_{a}.safetensors"), 1.0, 0)[0]
        for g, n, p, q, s in J:
            f = f"{O}/eval/f_{n}_{s}_{a}.png"
            if not os.path.exists(f):
                lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
                save(vae, comfy.sample.sample(m, comfy.sample.prepare_noise(lat, s), 18, 4.5, "euler", "normal", C[p], ng, lat, seed=s), f)
    print("CHK rendered", flush=True)
    del m, m0
    mm.unload_all_models()
    c = comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    R = {}
    for a in A:
        for g, n, p, q, s in J:
            im = load(f"{O}/eval/f_{n}_{s}_{a}.png")
            R[f"{g}|{n}|{s}|{a}"] = [ask(c, im, z + " Answer yes or no.", 4).lower().startswith("yes") for z in q]
json.dump(R, open(O + "/forget.json", "w"))
im = lambda n, s, a: np.asarray(Image.open(f"{O}/eval/f_{n}_{s}_{a}.png").convert("RGB").resize((48, 48), Image.BOX)).astype(float) / 255
print("CHK", "", *A, sep="\t")
for g in dict.fromkeys(j[0] for j in J):
    v = {a: [b for k, x in R.items() if k.startswith(g + "|") and k.endswith("|" + a) for b in x] for a in A}
    print("CHK", g, "of", len(v["base"]), *[sum(v[a]) for a in A], sep="\t")
    print("CHK", g, "distance", *[round(float(np.mean([abs(im(n, s, a) - im(n, s, "base")).mean() for G_, n, _, _, s in J if G_ == g])), 3) for a in A], sep="\t")
prs = [(x[0], y[0], s) for i, x in enumerate(ST) for y in ST[:i] for s in (1, 2)]
print("CHK", "difference between styles", *[round(float(np.mean([abs(im(x, s, a) - im(y, s, a)).mean() for x, y, s in prs])), 4) for a in A], sep="\t")
