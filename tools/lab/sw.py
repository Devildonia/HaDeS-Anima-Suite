from ab_common import *
import re, difflib, statistics as st

norm = lambda x: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", x.lower())).strip()
sim = lambda a, b: difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()
get = lambda k, n: folder_paths.get_full_path_or_raise(k, n)
NEG = "worst quality, low quality, score_1, score_2, score_3, artist name, nsfw, explicit"
X = [t[2] for t in TEXT2]
SEEDS = (11, 22, 33)
ARMS = ("both", "t5_other", "enc_other")
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))[0]
    m = comfy.sd.load_diffusion_model(get("diffusion_models", "Anima HaDeS v3.0.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    neg = [e(NEG)]
    jobs = []
    for i, (n, p, x) in enumerate(TEXT2):
        y = X[(i + 3) % 8]
        assert x in p
        a, b = e(Q + p), e(Q + p.replace(x, y))
        if i == 0:
            print("CHK meta", [k for k in a[1]], tuple(a[0].shape))
        for arm, cd in (("both", a), ("t5_other", [a[0], b[1]]), ("enc_other", [b[0], a[1]])):
            for s in SEEDS:
                f = f"{S}/sw/{n}_{s}_{arm}.png"
                jobs.append((n, s, arm, x, y, f))
                lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
                save(vae, comfy.sample.sample(m, comfy.sample.prepare_noise(lat, s), 18, 4.5, "euler", "normal", [cd], neg, lat, seed=s), f)
    del m
    mm.unload_all_models()
    random.Random(1).shuffle(jobs)
    res = []
    c = comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    for n, s, arm, x, y, f in jobs:
        im = torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).astype(np.float32) / 255)[None]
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
        res.append(dict(n=n, s=s, arm=arm, x=x, y=y, read=r, sx=sim(r, x), sy=sim(r, y), ex=norm(r) == norm(x), ey=norm(r) == norm(y)))
json.dump(res, open(S + "/sw/results.json", "w"))
for arm in ARMS:
    q = [r for r in res if r["arm"] == arm]
    print(
        "CHK",
        arm,
        "sim asked",
        round(st.mean(r["sx"] for r in q), 2),
        "sim other",
        round(st.mean(r["sy"] for r in q), 2),
        "exact asked/other",
        sum(r["ex"] for r in q),
        sum(r["ey"] for r in q),
        "of",
        len(q),
    )
for r in sorted(res, key=lambda r: (r["n"], r["s"], r["arm"])):
    if r["arm"] != "both":
        print("CHK", r["n"], r["s"], r["arm"], "| asked", r["x"], "| other", r["y"], "| READ", r["read"].replace("\n", " ")[:60])
G = Image.new("RGB", (9 * 200, 8 * 200))
for i, (n, *_) in enumerate(TEXT2):
    for j, s in enumerate(SEEDS):
        for k, a in enumerate(ARMS):
            G.paste(Image.open(f"{S}/sw/{n}_{s}_{a}.png").resize((200, 200)), ((j * 3 + k) * 200, i * 200))
G.save(S + "/sw/sheet.png")
