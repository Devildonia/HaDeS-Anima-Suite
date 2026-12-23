import sys

LIM = int(sys.argv[1])
TRIAL = sys.argv[2] == "trial"
ATT = [tuple(float(v) for v in a.split(",")) for a in sys.argv[3:]]  # each attempt: denoise, extra margin (share), extra margin (px)
from v2_common import *
import torch.nn.functional as F
from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow

FIND = "Find the written text in this image. Answer only with a JSON list with one box around the whole main text, as [x_min, y_min, x_max, y_max] with coordinates normalised to 0-1000 (0,0 top-left, 1000,1000 bottom-right)."


def rs(x, w, h):
    return F.interpolate(x.movedim(-1, 1), size=(h, w), mode="bicubic", antialias=True).movedim(1, -1).clamp(0, 1)


def box(c, im):
    b = [[float(v) for v in m] for m in re.findall(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", ask(c, im, FIND, 200))]
    if not b:
        return None
    q = [f(z[j] for z in b) * 0.768 for j, f in enumerate((min, min, max, max))]
    return q if q[2] - q[0] > 8 and q[3] - q[1] > 8 else None


W_ = H = 768
it = json.load(open(O + "/items.json"))[:LIM]
st = {}
if os.path.exists(O + "/fix.json"):
    st = {x["i"]: x for x in json.load(open(O + "/fix.json"))}


def dump():
    json.dump(list(st.values()), open(O + "/fix.json", "w"), indent=0)


with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    t0 = time.time()
    caps = {}
    neg = c.encode_from_tokens_scheduled(c.tokenize("worst quality, blurry, misspelled text, cropped text, text out of frame"))
    for x in it:
        if x["i"] not in st:
            im = load(f"{O}/raw/{x['i']:04d}.png")
            st[x["i"]] = dict(x, read0=ask(c, im, READ, 40), box=box(c, im))
            st[x["i"]]["ok0"] = norm(st[x["i"]]["read0"]) == norm(x["text"])
        x = st[x["i"]]
        if x["box"] is None:
            x["why"] = "no box"
            continue
        x1, y1, x2, y2 = x["box"]
        gx, gy = (x2 - x1) * 0.15 + 14, (y2 - y1) * 0.15 + 14
        mb = [max(0, x1 - gx), max(0, y1 - gy), min(W_, x2 + gx), min(H, y2 + gy)]
        x["mb"] = [int(v) for v in mb]
        x["area"] = (mb[2] - mb[0]) * (mb[3] - mb[1]) / W_ / H
        if x["area"] > 0.5:
            x["why"] = "box too big"
            continue
        x["why"] = "native" if x["ok0"] else "fix"
        if not x["ok0"]:
            caps[x["i"]] = c.encode_from_tokens_scheduled(
                c.tokenize(
                    f"Anime style digital painting, close-up of {x['cap'].replace('no humans, ', '')}. The text is correctly spelled, clearly readable, painted on the surface, small enough to fit completely with empty margins on every side."
                )
            )
    dump()
    print(
        "CHK read",
        len(st),
        round(time.time() - t0),
        "s native ok",
        sum(x["ok0"] for x in st.values()),
        {w: sum(x["why"] == w for x in st.values()) for w in ("native", "fix", "no box", "box too big")},
        flush=True,
    )
    mm.unload_all_models()
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "flux2-vae.safetensors")))
    m = ModelSamplingAuraFlow().patch_aura(comfy.sd.load_diffusion_model(get("diffusion_models", "HaDeS_MOSS_Sakuga8_v1.0.safetensors")), 9.0)[0]
    good = lambda y: y["ok"] and y["edge"] >= 6 and not y["cut"] and y["seam"] < 0.5
    for n, (den, gs, gp) in enumerate(ATT):
        t0 = time.time()
        do = [i for i in caps if TRIAL or not any(good(y) for y in st[i].get("att", {}).values())]
        do = [i for i in do if str(n) not in st[i].get("att", {})]
        for i in do:
            x = st[i]
            f = f"{O}/fixed/{i:04d}_{n}.png"
            x1, y1, x2, y2 = x["box"]
            gx, gy = (x2 - x1) * gs + gp, (y2 - y1) * gs + gp
            gy = max(gy, (x2 - x1) * gs * 0.5)
            mb = [int(max(0, x1 - gx)), int(max(0, y1 - gy)), int(min(W_, x2 + gx)), int(min(H, y2 + gy))]
            im = load(f"{O}/raw/{i:04d}.png")
            cx, cy = (mb[0] + mb[2]) / 2, (mb[1] + mb[3]) / 2
            r = max(mb[2] - mb[0], mb[3] - mb[1]) * 0.75
            R = [int(max(0, cx - r)), int(max(0, cy - r)), int(min(W_, cx + r)), int(min(H, cy + r))]
            w, h = R[2] - R[0], R[3] - R[1]
            q = 896 / max(w, h)
            sw, sh = round(w * q / 16) * 16, round(h * q / 16) * 16
            crop = im[:, R[1] : R[3], R[0] : R[2]]
            z = vae.encode(rs(crop, sw, sh))
            M = torch.zeros(1, 1, h, w)
            a, b, cc, d = mb[0] - R[0], mb[1] - R[1], mb[2] - R[0], mb[3] - R[1]
            M[:, :, b:d, a:cc] = 1
            lm = (F.interpolate(M, size=z.shape[-2:], mode="area") > 0.3).float()
            soft = F.avg_pool2d(F.pad(M, (8, 8, 8, 8), mode="replicate"), 17, 1)[0, 0][None, :, :, None]
            o = vae.decode(
                comfy.sample.sample(m, comfy.sample.prepare_noise(z, i + 7777 * n), 8, 3.5, "euler", "simple", caps[i], neg, z, denoise=den, noise_mask=lm, seed=i + 7777 * n)
            )
            o = rs(o.reshape(-1, *o.shape[-3:])[:1].float().cpu(), w, h)
            df = (o - crop).abs().mean(-1)[0]
            e_ = [df[b + 3, a:cc] if mb[1] > 0 else None, df[d - 4, a:cc] if mb[3] < H else None, df[b:d, a + 3] if mb[0] > 0 else None, df[b:d, cc - 4] if mb[2] < W_ else None]
            x.setdefault("att", {})[str(n)] = dict(mb=mb, seam=max([float(v.mean()) for v in e_ if v is not None] + [0.0]))
            full = im.clone()
            full[:, R[1] : R[3], R[0] : R[2]] = o * soft + crop * (1 - soft)
            Image.fromarray((full[0].numpy() * 255).round().clip(0, 255).astype(np.uint8)).save(f)
        t1 = time.time()
        for i in do:
            x = st[i]
            y = x["att"][str(n)]
            im = load(f"{O}/fixed/{i:04d}_{n}.png")
            y["read"] = ask(c, im, READ, 40)
            y["ok"] = norm(y["read"]) == norm(x["text"])
            y["edge"] = -99
            y["cut"] = False
            if y["ok"]:
                q = box(c, im)
                mb = y["mb"]
                if q:
                    y["edge"] = min(q[0] - mb[0] if mb[0] else 99, q[1] - mb[1] if mb[1] else 99, mb[2] - q[2] if mb[2] < W_ else 99, mb[3] - q[3] if mb[3] < H else 99)
                y["cut"] = ask(c, im, f'The sign should say "{x["text"]}". Is any letter of the text cut off, hidden or missing? Answer yes or no.', 4).lower().startswith("yes")
        dump()
        print(
            "CHK attempt",
            n,
            (den, gs, gp),
            "done",
            len(do),
            "exact",
            sum(st[i]["att"][str(n)]["ok"] for i in do),
            "accepted",
            sum(good(st[i]["att"][str(n)]) for i in do),
            "paint",
            round(t1 - t0),
            "s read",
            round(time.time() - t1),
            "s",
            flush=True,
        )
    for x in st.values():
        g = [n for n, y in x.get("att", {}).items() if good(y)]
        x["use"] = x["why"] == "native" or bool(g)
        if g and x["why"] == "fix":
            x["pick"] = g[0]
            x["mb"] = x["att"][g[0]]["mb"]
    dump()
    print("CHK usable", sum(x["use"] for x in st.values()), "/", len(st))
