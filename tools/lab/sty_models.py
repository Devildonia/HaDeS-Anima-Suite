from v2_common import *

ART = json.load(open(HERE + "/artist_tags.json", encoding="utf-8"))["test"]  # 5 artist tags, see README.md
OUT = S + "/styles"
M = {"base": "anima-base-v1.0", "v1": "Anima_from_HaDeS_v1.0", "v2": "Anima HaDeS v2.0", "v3": "Anima HaDeS v3.0"}
STY = ["", ART[0], ART[1], ART[2], ART[3], ART[4], "1990s (style), retro artstyle", "ukiyo-e", "oil painting (medium)", "flat color, bold outlines", "watercolor (medium)"]
SC = ["1girl, short brown hair, white coat, standing in a street, upper body", "no humans, a small house by a river, mountains, tree"]
J = [(i, k, s) for i in range(len(STY)) for k in range(2) for s in (1, 2)]
fn = lambda m, i, k, s: f"{OUT}/{m}_{i}_{k}_{s}.png"
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))
    C = {(i, k): e(Q + (STY[i] + ", " if STY[i] else "") + SC[k]) for i in range(len(STY)) for k in range(2)}
    ng = e(NEG)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    for a, f in M.items():
        m = comfy.sd.load_diffusion_model(get("diffusion_models", f + ".safetensors"))
        for i, k, s in J:
            if not os.path.exists(fn(a, i, k, s)):
                lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
                save(vae, comfy.sample.sample(m, comfy.sample.prepare_noise(lat, s), 18, 4.5, "euler", "normal", C[i, k], ng, lat, seed=s), fn(a, i, k, s))
        del m
        print("CHK rendered", a, flush=True)
im = {(a,) + j: np.asarray(Image.open(fn(a, *j)).convert("RGB").resize((48, 48), Image.BOX)).astype(float) / 255 for a in M for j in J}
d = lambda x, y: float(abs(im[x] - im[y]).mean())
for a in M:
    sep = np.mean([d((a, i, k, s), (a, j, k, s)) for k in (0, 1) for s in (1, 2) for i in range(1, 11) for j in range(1, i)])
    tag = [round(np.mean([d((a, i, k, s), (a, 0, k, s)) for k in (0, 1) for s in (1, 2)]), 3) for i in range(1, 11)]
    print(
        "CHK",
        a,
        "difference between styles",
        round(float(sep), 4),
        "effect of each tag",
        tag,
        "between seeds, no style",
        round(np.mean([d((a, 0, k, 1), (a, 0, k, 2)) for k in (0, 1)]), 3),
    )
for k in (0, 1):
    X = Image.new("RGB", (11 * 200, 4 * 200))
    for r, a in enumerate(M):
        for i in range(11):
            X.paste(Image.open(fn(a, i, k, 1)).resize((198, 198), 3), (i * 200, r * 200))
    X.save(f"{OUT}/sheet_{k}.png")
