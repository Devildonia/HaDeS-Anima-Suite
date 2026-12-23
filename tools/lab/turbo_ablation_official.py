from v2_common import *
import torch.nn.functional as F

OUT = S + "/turbos"
T = {"official": (8, "euler", "simple")}
PR = [
    "1girl, short brown hair, white coat, standing in a street, upper body",
    "no humans, a small house by a river, mountains, tree",
    "1boy, red jacket, sitting on a rooftop, city lights, night",
    "ukiyo-e, no humans, a boat near a coast",
    "1990s (style), retro artstyle, 1girl, denim jacket, in a cafe",
    'no humans, a wooden sign on a door with the text "Hidden Lagoon"',
]
blk = lambda k: (lambda m: int(m[1]) if m else -1)(None if "llm_adapter" in k else re.search(r"blocks[._](\d+)[._]", k))
part = lambda k: (
    "cross"
    if re.search(r"[._]cross_attn[._]", k) and "adaln" not in k
    else ("self" if re.search(r"[._]self_attn[._]", k) and "adaln" not in k else ("mlp" if "mlp" in k and "adaln" not in k else "other"))
)
CF = {"full": lambda k: True, "none": lambda k: False}
for a in (0, 8, 12, 16, 18, 20):
    b = 15 if a == 0 else 27
    CF[f"only {a}-{b}"] = lambda k, a=a, b=b: a <= blk(k) <= b
for a in (12, 16, 18):
    CF[f"only {a}-27 no cross"] = lambda k, a=a: blk(k) >= a and part(k) in ("self", "mlp")
CF["only blocks"] = lambda k: blk(k) >= 0
CF["only 24-27"] = lambda k: blk(k) >= 24
CF["no 27"] = lambda k: blk(k) != 27
CF["no cross"] = lambda k: part(k) != "cross"
CUT = {"16-27 no cross rank 64": 64, "16-27 no cross rank 16": 16, "16-27 no cross rank 4": 4}
for c in CUT:
    CF[c] = CF["only 16-27 no cross"]


def cut(sd, r):
    o = {}
    for k, d in sd.items():
        U, S_, V = torch.linalg.svd(d.cuda().float(), full_matrices=False)
        o[k] = ((U[:, :r] * S_[:r]) @ V[:r]).cpu()
    return o


def ft(f):
    x = np.asarray(Image.open(f).convert("RGB")).astype(float) / 255
    l = x.mean(2)
    return x[::8, ::8], abs(np.diff(l, axis=0)).mean() + abs(np.diff(l, axis=1)).mean()


R = {}
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))
    C = [e(Q + p) for p in PR]
    ng = e(NEG)
    m0 = comfy.sd.load_diffusion_model(get("diffusion_models", "anima-base-v1.0.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    lat = comfy.sample.fix_empty_latent_channels(m0, torch.zeros(1, 16, 1, 96, 96))
    t0 = time.time()

    def go(m, i, st, cfg, sa, sc, f):
        if not os.path.exists(f):
            save(vae, comfy.sample.sample(m, comfy.sample.prepare_noise(lat, 3), st, cfg, sa, sc, C[i], ng, lat, seed=3), f)

    for i in range(len(PR)):
        go(m0, i, 18, 4.5, "euler", "normal", f"{OUT}/img/ref_{i}.png")
    for n, (st, sa, sc) in T.items():
        nk = lambda k: re.sub(r"^(model\.diffusion_model\.|diffusion_model\.|net\.)+", "", k)
        x = {nk(k): v for k, v in comfy.utils.load_torch_file(get("diffusion_models", "anima-base-v1.0.safetensors")).items()}
        y = {nk(k): v for k, v in comfy.utils.load_torch_file(OUT + "/official/anima-turbo-v1.2.safetensors").items()}
        sd = {"diffusion_model." + k: (y[k].float() - x[k].float()) for k in x if not torch.equal(x[k], y[k])}
        print("CHK rest outside blocks", [k for k in sd if blk(k) < 0], flush=True)
        for cn, f in CF.items():
            q = {k: v for k, v in sd.items() if f(k)}
            q = cut(q, CUT[cn]) if cn in CUT else q
            m = m0.clone()
            got = m.add_patches({k: ("diff", (v,)) for k, v in q.items()}, 1.0) if q else []
            assert len(got) == len(q), (len(got), len(q))
            if cn == "full":
                print("CHK", n, "patched weights", len(m.patches), flush=True)
            for i in range(len(PR)):
                go(m, i, st, 1.0, sa, sc, f"{OUT}/img/{n}_{cn.replace(' ', '')}_{i}.png")
        A = {cn: [ft(f"{OUT}/img/{n}_{cn.replace(' ', '')}_{i}.png") for i in range(len(PR))] for cn in CF}
        r = [ft(f"{OUT}/img/ref_{i}.png")[1] for i in range(len(PR))]
        D0 = np.mean([abs(x[0] - y[0]).mean() for x, y in zip(A["none"], A["full"])])
        print("CHK", n, "detail of 18-step reference", round(float(np.mean(r)), 4), round(time.time() - t0), "s", flush=True)
        for cn in CF:
            R[n + "|" + cn] = (float(np.mean([abs(x[0] - y[0]).mean() for x, y in zip(A[cn], A["full"])]) / D0), float(np.mean([x[1] for x in A[cn]])))
            print("CHK", n, cn, "distance to full turbo (0 full, 1 none)", round(R[n + "|" + cn][0], 2), "detail", round(R[n + "|" + cn][1], 4), flush=True)
json.dump(R, open(OUT + "/ablation_official.json", "w"))
for n in T:
    X = Image.new("RGB", (6 * 150, (len(CF) + 1) * 150))
    for r, cn in enumerate(["ref"] + list(CF)):
        for i in range(6):
            X.paste(Image.open(f"{OUT}/img/ref_{i}.png" if cn == "ref" else f"{OUT}/img/{n}_{cn.replace(' ', '')}_{i}.png").resize((149, 149)), (i * 150, r * 150))
    X.save(f"{OUT}/sheet_{n}.png")
