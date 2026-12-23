from v2_common import *
from v2_vocab_texts import T  # same 12 texts made of training words

SETS = [(n, p, x) for n, p, x in TEST] + [(f"k_{n[2:]}", p.replace(x, t), t) for (n, p, x), t in zip(TEST, T)]
CLS, MEAS = (404, 505), (101, 202, 303)
RUNS = (
    [("base", None)]
    + [(f"a{k}", f"{O}/texto_v2_{k}.safetensors") for k in (400, 800, 1200, 1600, 2000)]
    + [(f"b{k}", f"{O}/texto_v2b_{k}.safetensors") for k in (500, 1000)]
    + [("v2b", f"{O}/texto_v2b_1500.safetensors")]
)
fn = lambda n, s, a: f"{O}/eval/{n}_{s}_{a}.png"
rf = O + "/curve.json"
R = json.load(open(rf)) if os.path.exists(rf) else {}
W = [(n, s, a) for a, _ in RUNS for n, _, _ in SETS for s in (CLS + MEAS if a == "base" else MEAS)]
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))
    C = {n: e(Q + p) for n, p, _ in SETS}
    ng = e(NEG)
    m0 = comfy.sd.load_diffusion_model(get("diffusion_models", "Anima HaDeS v3.0.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    t0 = time.time()
    for a, f in RUNS:
        m = m0 if f is None else comfy.sd.load_lora_for_models(m0, None, comfy.utils.load_torch_file(f), 1.0, 0)[0]
        for n, s, b in W:
            if b == a and not os.path.exists(fn(n, s, a)):
                lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
                save(vae, comfy.sample.sample(m, comfy.sample.prepare_noise(lat, s), 18, 4.5, "euler", "normal", C[n], ng, lat, seed=s), fn(n, s, a))
        print("CHK rendered", a, round(time.time() - t0), "s", flush=True)
    del m, m0
    mm.unload_all_models()
    c = comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    todo = W[:]
    random.Random(3).shuffle(todo)
    for i, (n, s, a) in enumerate(todo):
        k = f"{n}_{s}_{a}"
        if k not in R:
            R[k] = ask(c, load(fn(n, s, a)), READ, 40)
        if i % 100 == 0:
            json.dump(R, open(rf, "w"))
json.dump(R, open(rf, "w"))
ws = lambda x: [w for w in norm(x).split() if w not in SMALL]
hit = lambda n, s, a, w: w in norm(R[f"{n}_{s}_{a}"]).split()
G = {}
for n, _, x in SETS:
    for w in dict.fromkeys(ws(x)):
        h = sum(hit(n, s, "base", w) for s in CLS)
        G.setdefault(({2: "known", 1: "mid", 0: "unknown"}[h], "trained" if n[0] == "k" else "unseen"), []).append((n, w))
for g, v in sorted(G.items()):
    print("CHK group", g, len(v), [w for _, w in v])
print("CHK % words right on other seeds;", *[a for a, _ in RUNS], sep="\t")
for g, v in sorted(G.items()):
    print("CHK", g[0], g[1], *[round(100 * sum(hit(n, s, a, w) for n, w in v for s in MEAS) / len(v) / 3) for a, _ in RUNS], sep="\t")
for k in ("known", "mid", "unknown"):
    v = G.get((k, "trained"), []) + G.get((k, "unseen"), [])
    print("CHK", k, "all", *[round(100 * sum(hit(n, s, a, w) for n, w in v for s in MEAS) / len(v) / 3) for a, _ in RUNS], sep="\t")
print("CHK", "exact", "of 72", *[sum(norm(R[f"{n}_{s}_{a}"]) == norm(x) for n, _, x in SETS for s in MEAS) for a, _ in RUNS], sep="\t")
print(
    "CHK",
    "extra",
    "words/img",
    *[round(sum(max(0, len(norm(R[f"{n}_{s}_{a}"]).split()) - len(norm(x).split())) for n, _, x in SETS for s in MEAS) / 72, 2) for a, _ in RUNS],
    sep="\t",
)
