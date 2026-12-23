import sys

SET = sys.argv[1]
RUNS = [(a.split("=")[0], a.split("=")[1].split("@")[0], float(a.split("@")[1])) for a in sys.argv[2:]]
from v2_common import *
from hd_prompts import HARD
import statistics as stt

J = [(n, p, x, s) for n, p, x in (TEST if SET == "test" else TEXT2) for s in (TSEED if SET == "test" else (11, 22, 33, 44, 55, 66))]
# no-text scenes: none of them is in the training scenes
STY = [
    Q + x
    for x in [
        "1girl, long silver hair, black dress, standing in a garden, looking at viewer",
        "1boy, short brown hair, red jacket, sitting on a rooftop, city lights, night",
        "an elf archer in green clothes, forest, dramatic lighting",
        "a samurai in blue armor, falling petals, wide shot",
        "2girls, winter coats, walking in snow, smile",
        "an old wizard reading in a tower, candle light",
        "1girl, orange hair, chef uniform, kitchen, holding a frying pan",
        "a robot watering plants, watercolor",
        "no humans, a lighthouse in a storm",
        "no humans, a cup of tea and a croissant on a table, morning light",
        "no humans, a black cat on a windowsill, rain outside",
        "no humans, a city street with shop signs at night",
        "no humans, a steam locomotive in the mountains",
        "no humans, a blue butterfly on a red flower, close-up",
        "no humans, ancient temple ruins in the jungle",
        "no humans, a spaceship over a ringed planet",
    ]
]
CNT = [(n, Q + p, q, s) for n, p, q in HARD if n != "stack" for s in (1, 2, 3)]
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))
    C = {}
    work = [(f"{n}_{s}", Q + p, s) for n, p, _, s in J] + (
        [(f"st{i}_{s}", p, s) for i, p in enumerate(STY) for s in (7, 8)] + [(f"hd_{n}_{s}", p, s) for n, p, _, s in CNT]
        if SET == "test"
        else [(f"st{i}_7", p, 7) for i, p in enumerate(STY)]
    )
    for _, p, _ in work:
        C.setdefault(p, None)
    C = {p: e(p) for p in C}
    ng = e(NEG)
    m0 = comfy.sd.load_diffusion_model(get("diffusion_models", "Anima HaDeS v3.0.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    t0 = time.time()
    for a, f, k in [("base", None, 0)] + RUNS:
        m = m0 if f is None else comfy.sd.load_lora_for_models(m0, None, comfy.utils.load_torch_file(f), k, 0)[0]
        for w, p, s in work:
            o = f"{O}/eval/{w}_{a}.png"
            if os.path.exists(o):
                continue
            lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
            save(vae, comfy.sample.sample(m, comfy.sample.prepare_noise(lat, s), 18, 4.5, "euler", "normal", C[p], ng, lat, seed=s), o)
        print("CHK rendered", a, round(time.time() - t0), "s", flush=True)
    del m, m0
    mm.unload_all_models()
    c = comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    AA = ["base"] + [r[0] for r in RUNS]
    rf = f"{O}/eval_{SET}.json"
    R = json.load(open(rf)) if os.path.exists(rf) else {}
    todo = [(j, a) for j in J for a in AA]
    random.Random(2).shuffle(todo)
    for (n, p, x, s), a in todo:
        k = f"{n}_{s}_{a}"
        if k not in R:
            r = ask(c, load(f"{O}/eval/{k}.png"), READ, 40)
            R[k] = dict(read=r, sim=difflib.SequenceMatcher(None, norm(x), norm(r)).ratio(), exact=norm(x) == norm(r))
    if SET == "test":
        for n, p, q, s in CNT:
            for a in AA:
                k = f"hd_{n}_{s}_{a}"
                if k not in R:
                    im = load(f"{O}/eval/{k}.png")
                    R[k] = dict(yes=sum(ask(c, im, z + " Answer yes or no.", 4).lower().startswith("yes") for z in q), n=len(q))
json.dump(R, open(rf, "w"))


def feat(k):
    x = np.asarray(Image.open(f"{O}/eval/{k}.png").convert("RGB")).astype(float) / 255
    l = x.mean(2)
    return np.array([l.mean(), l.std(), (x.max(2) - x.min(2)).mean(), abs(np.diff(l, axis=0)).mean() + abs(np.diff(l, axis=1)).mean()]), np.asarray(
        Image.open(f"{O}/eval/{k}.png").convert("RGB").resize((48, 48), Image.BOX)
    ).astype(float) / 255


sk = [w for w, _, _ in work if w.startswith("st") and w[2].isdigit()]
FB = {k: feat(k + "_base") for k in sk}
for a in AA:
    v = [R[f"{n}_{s}_{a}"] for n, _, _, s in J]
    b = [R[f"{n}_{s}_base"] for n, _, _, s in J]
    d = [x["sim"] - y["sim"] for x, y in zip(v, b)]
    random.seed(0)
    bs = sorted(stt.mean(random.choices(d, k=len(d))) for _ in range(4000))
    print(
        "CHK",
        SET,
        a,
        "exact",
        sum(x["exact"] for x in v),
        "/",
        len(v),
        "sim",
        round(stt.mean(x["sim"] for x in v), 3),
        "diff",
        round(stt.mean(d), 3),
        "95%",
        round(bs[100], 3),
        round(bs[3899], 3),
        "wins/losses",
        sum(x["exact"] > y["exact"] for x, y in zip(v, b)),
        sum(x["exact"] < y["exact"] for x, y in zip(v, b)),
        "signs better/worse",
        [
            sum(
                (lambda q: q > 0 if g else q < 0)(sum(R[f"{n}_{s}_{a}"]["exact"] - R[f"{n}_{s}_base"]["exact"] for _, _, _, s in [j for j in J if j[0] == n]))
                for n in {j[0] for j in J}
            )
            for g in (1, 0)
        ],
    )
    F_ = [feat(k + "_" + a) for k in sk]
    dd = np.mean([f[0] - FB[k][0] for f, k in zip(F_, sk)], 0)
    print(
        "CHK    style shift light/contrast/saturation/detail",
        [round(float(q), 4) for q in dd],
        "image distance",
        round(float(np.mean([abs(f[1] - FB[k][1]).mean() for f, k in zip(F_, sk)])), 4),
    )
    if SET == "test":
        print("CHK    hard prompts", sum(R[f"hd_{n}_{s}_{a}"]["yes"] for n, _, _, s in CNT), "/", sum(R[f"hd_{n}_{s}_{a}"]["n"] for n, _, _, s in CNT))
print("CHK base values", [round(float(q), 4) for q in np.mean([f[0] for f in FB.values()], 0)])
for n in dict.fromkeys(j[0] for j in J):
    print("CHK", n, {a: sum(R[f"{n}_{s}_{a}"]["exact"] for m_, _, _, s in J if m_ == n) for a in AA})
