import sys

KS = [int(k) for k in sys.argv[1].split(",")]
from v2_common import *
from w_words import *

G = {"unknown, trained": UNK, "known, trained": KNO, "unknown, not trained": CTL, "known, not trained": OLD}
J = [(f"{w}_{i}_{s}", p.format(t=f.format(w=w)), f.format(w=w), w.lower(), s) for v in G.values() for w in v for i, (p, f) in enumerate(EX) for s in (31, 32)]
SP = {
    "st0": "1girl, long silver hair, black dress, standing in a garden, looking at viewer",
    "st1": "no humans, a steam locomotive in the mountains",
    "st2": "no humans, a cup of tea and a croissant on a table, morning light",
    "st3": "a samurai in blue armor, falling petals, wide shot",
}
rf = O + "/eval.json"
R = json.load(open(rf)) if os.path.exists(rf) else {}
A = ["base"] + [str(k) for k in KS]
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))
    C = {j[0]: (e(Q + j[1]), j[4]) for j in J}
    C.update({k: (e(Q + p), 7) for k, p in SP.items()})
    ng = e(NEG)
    m0 = comfy.sd.load_diffusion_model(get("diffusion_models", os.environ.get("LAB_M", "Anima HaDeS v3.0") + ".safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    t0 = time.time()
    for a in A:
        m = m0 if a == "base" else comfy.sd.load_lora_for_models(m0, None, comfy.utils.load_torch_file(f"{O}/w12_{a}.safetensors"), 1.0, 0)[0]
        for k, (cd, s) in C.items():
            f = f"{O}/eval/{k}_{a}.png"
            if not os.path.exists(f):
                lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
                save(vae, comfy.sample.sample(m, comfy.sample.prepare_noise(lat, s), 18, 4.5, "euler", "normal", cd, ng, lat, seed=s), f)
        print("CHK rendered", a, round(time.time() - t0), "s", flush=True)
    del m, m0
    mm.unload_all_models()
    c = comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    todo = [(j[0], a) for j in J for a in A]
    random.Random(1).shuffle(todo)
    for k, a in todo:
        if f"{k}_{a}" not in R:
            R[f"{k}_{a}"] = ask(c, load(f"{O}/eval/{k}_{a}.png"), READ, 40)
json.dump(R, open(rf, "w"))
nr = lambda k, a: norm(R[f"{k}_{a}"])
A = ["base"] + sorted({k.rsplit("_", 1)[1] for k in R} - {"base"}, key=int)
out = {}
print("CHK", "step", *A, sep="\t")
for g, v in G.items():
    q = [j for j in J if j[0].split("_")[0] in v]
    out[g] = [sum(j[3] in nr(j[0], a).split() for j in q) for a in A]
    print("CHK", g, "word right of", len(q), *out[g], sep="\t")
    print("CHK", g, "exact", *[sum(nr(j[0], a) == norm(j[2]) for j in q) for a in A], sep="\t")
print("CHK", "extra words/img", *[round(sum(max(0, len(nr(j[0], a).split()) - 2) for j in J) / len(J), 2) for a in A], sep="\t")
im = lambda k, a: np.asarray(Image.open(f"{O}/eval/{k}_{a}.png").convert("RGB").resize((48, 48), Image.BOX)).astype(float) / 255
print("CHK", "style distance", *[round(float(np.mean([abs(im(k, a) - im(k, "base")).mean() for k in SP])), 3) for a in A], sep="\t")
for v in G.values():
    for w in v:
        print(
            "CHK",
            w,
            *[sum(w.lower() in nr(j[0], a).split() for j in J if j[0].split("_")[0] == w) for a in A],
            "|",
            [R[f"{w}_0_31_{a}"].replace("\n", " ")[:22] for a in A],
            sep="\t",
        )
json.dump(dict(A=A, out=out), open(O + "/summary.json", "w"))
