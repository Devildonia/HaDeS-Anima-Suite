from nb_common import *
from hd_prompts import HARD, TEXT, Q
import comfy.sample, numpy as np, json, re, difflib, random as rnd
from PIL import Image

NEG = "worst quality, low quality, score_1, score_2, score_3, artist name"
jobs = [(n, Q + p, "hard", c, (11, 22, 33)) for n, p, c in HARD] + [(n, Q + p, "text", x, (11, 22, 33, 44)) for n, p, x in TEXT]
T = torch.load(S + "/nb/translator.pt")
W = T["W"].to(dev)
cols = T["cols"].to(dev)
f = lambda n, s, a: f"{S}/hd/{n}_{s}_{a}.png"
with torch.inference_mode():
    N = Enc("qwen_3_06b_base.safetensors", "STABLE_DIFFUSION")
    H = Enc("qwen3.5_9b_w4a8_hybrid.safetensors", "MOSS_IMAGE")
    cd = {}
    e = lambda t: N.clip.encode_from_tokens_scheduled(N.clip.tokenize(t))
    neg = e(NEG)
    for n, t, *_ in jobs:
        c = e(t)[0]
        _, _, ends = target(N, t)
        p = feats(H, t, ends)[:, cols] @ W
        p[0] = T["first"].to(dev)
        cd[n] = {"native": [c], "9b": [[p[None].to(c[0]), c[1]]]}
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("vae", "qwen_image_vae.safetensors")))
    m = comfy.sd.load_diffusion_model(folder_paths.get_full_path_or_raise("diffusion_models", "Anima HaDeS v3.0.safetensors"))
    t0 = time.time()
    for n, _, _, _, seeds in jobs:
        for s in seeds:
            for a in ("native", "9b"):
                if os.path.exists(f(n, s, a)):
                    continue
                lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
                z = comfy.sample.prepare_noise(lat, s)
                im = vae.decode(comfy.sample.sample(m, z, 18, 4.5, "euler", "normal", cd[n][a], neg, lat, seed=s))
                im = im.reshape(-1, *im.shape[-3:])[0]
                Image.fromarray((im.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)).save(f(n, s, a))
    print("CHK images", round(time.time() - t0), "s", flush=True)

    # blind judge: file names never reach it, order shuffled
    def ask(img, q, k):
        x = torch.from_numpy(np.asarray(Image.open(img).convert("RGB")).astype(np.float32) / 255)[None]
        ids = H.clip.generate(
            H.clip.tokenize(q, image=x, min_length=1, thinking=False),
            do_sample=False,
            max_length=k,
            temperature=1.0,
            top_k=50,
            top_p=1.0,
            min_p=0.0,
            repetition_penalty=1.0,
            seed=0,
        )
        return H.clip.decode(ids).split("</think>")[-1].strip()

    todo = [(j, s, a) for j in jobs for s in j[4] for a in ("native", "9b")]
    rnd.Random(3).shuffle(todo)
    res = []
    t0 = time.time()
    norm = lambda x: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", x.lower())).strip()
    for (n, t, k, c, _), s, a in todo:
        if k == "hard":
            r = ask(
                f(n, s, a),
                "Look at the image carefully and answer each question with yes or no, in order, as a JSON list of strings only.\n"
                + "\n".join(f"{i + 1}. {q}" for i, q in enumerate(c)),
                60,
            )
            v = re.findall(r"\b(yes|no)\b", r.lower())
            res.append(dict(n=n, s=s, a=a, k=k, ok=[x == "yes" for x in v[: len(c)]], valid=len(v) == len(c)))
        else:
            r = ask(f(n, s, a), "Read the text written in this image. Copy it exactly letter by letter, including any misspelling. Answer only with the text.", 60)
            res.append(dict(n=n, s=s, a=a, k=k, read=r, sim=difflib.SequenceMatcher(None, norm(c), norm(r)).ratio(), exact=norm(c) == norm(r)))
        json.dump(res, open(S + "/hd/results.json", "w"))
    print("CHK judged", len(res), round(time.time() - t0), "s", flush=True)
