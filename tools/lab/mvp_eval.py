import sys

LORA = sys.argv[1]
RUN = sys.argv[2]
from ab_common import *
import re, difflib, statistics as stt

O = S + "/mvp"
os.makedirs(O + "/eval", exist_ok=True)
norm = lambda x: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", x.lower())).strip()
get = lambda k, n: folder_paths.get_full_path_or_raise(k, n)
NEG = "worst quality, low quality, score_1, score_2, score_3, artist name, nsfw, explicit"
items = json.load(open(O + "/items.json"))
tr = {norm(x["text"]) for x in items}
SEEN = [
    ("s_sign", 'no humans, a shop sign with the text "Lucky Rabbit Theater"', "Lucky Rabbit Theater"),
    ("s_mug", 'no humans, a white mug on a desk with the text "I love my Penguin"', "I love my Penguin"),
    ("s_stone", 'no humans, a stone sign in a garden with the text "Do not feed the Falcon"', "Do not feed the Falcon"),
    ("s_neon", 'no humans, a neon sign on a brick wall with the text "Velvet Noodle Kitchen"', "Velvet Noodle Kitchen"),
    ("s_book", 'no humans, a closed book on a table, the title on the cover is "Return of the Silver Compass"', "Return of the Silver Compass"),
    ("s_note", 'no humans, a paper note on a corkboard with the text "Meet me at the Bridge"', "Meet me at the Bridge"),
]
SEEN = [x for x in SEEN if norm(x[2]) not in tr]
J = [("unseen", n, p, x, s) for n, p, x in TEXT2 for s in (11, 22, 33, 44, 55, 66)] + [("seen", n, p, x, s) for n, p, x in SEEN for s in (11, 22, 33, 44)]
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))
    C = {n: e(Q + p) for _, n, p, _, _ in J}
    ST = {p[0]: e(p[1]) for p in P}
    ng = e(NEG)
    m0 = comfy.sd.load_diffusion_model(get("diffusion_models", "Anima HaDeS v3.0.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    ml = comfy.sd.load_lora_for_models(m0, None, comfy.utils.load_torch_file(LORA), 1.0, 0)[0]
    print("CHK patches", len(ml.patches), flush=True)

    def go(m, cd, s, f):
        if os.path.exists(f):
            return
        lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
        save(vae, comfy.sample.sample(m, comfy.sample.prepare_noise(lat, s), 18, 4.5, "euler", "normal", cd, ng, lat, seed=s), f)

    for a, m in (("base", m0), (RUN, ml)):
        for _, n, _, _, s in J:
            go(m, C[n], s, f"{O}/eval/{n}_{s}_{a}.png")
        for n in ST:
            go(m, ST[n], 42, f"{O}/eval/style_{n}_{a}.png")
    print("CHK rendered", flush=True)
    del m0, ml
    mm.unload_all_models()
    c = comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    todo = [(j, a) for j in J for a in ("base", RUN)]
    random.Random(2).shuffle(todo)
    R = []
    for (k, n, p, x, s), a in todo:
        im = torch.from_numpy(np.asarray(Image.open(f"{O}/eval/{n}_{s}_{a}.png").convert("RGB")).astype(np.float32) / 255)[None]
        r = (
            c.decode(
                c.generate(
                    c.tokenize(
                        "Read the text written in this image. Copy it exactly letter by letter, including any misspelling. If there is no text answer NONE. Answer only with the text.",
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
        R.append(dict(k=k, n=n, s=s, a=a, read=r, sim=difflib.SequenceMatcher(None, norm(x), norm(r)).ratio(), exact=norm(x) == norm(r)))
json.dump(R, open(f"{O}/eval_{RUN}.json", "w"))
for k in ("unseen", "seen"):
    v = {a: {(r["n"], r["s"]): r for r in R if r["k"] == k and r["a"] == a} for a in ("base", RUN)}
    for a in v:
        print("CHK", k, a, "exact", sum(r["exact"] for r in v[a].values()), "/", len(v[a]), "sim", round(stt.mean(r["sim"] for r in v[a].values()), 3))
    d = [v[RUN][q]["sim"] - v["base"][q]["sim"] for q in v["base"]]
    random.seed(0)
    bs = sorted(stt.mean(random.choices(d, k=len(d))) for _ in range(4000))
    print(
        "CHK",
        k,
        "sim diff",
        round(stt.mean(d), 3),
        "95%",
        round(bs[100], 3),
        round(bs[3900], 3),
        "wins/losses exact",
        sum(v[RUN][q]["exact"] > v["base"][q]["exact"] for q in d and v["base"]),
        sum(v[RUN][q]["exact"] < v["base"][q]["exact"] for q in v["base"]),
    )
for n in [t[0] for t in TEXT2] + [t[0] for t in SEEN]:
    print("CHK", n, {a: (sum(r["exact"] for r in R if r["n"] == n and r["a"] == a), round(stt.mean(r["sim"] for r in R if r["n"] == n and r["a"] == a), 2)) for a in ("base", RUN)})
