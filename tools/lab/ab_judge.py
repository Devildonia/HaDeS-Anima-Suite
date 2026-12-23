from ab_common import *
import re, difflib

norm = lambda x: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", x.lower())).strip()
fs = [(w, L, n, q) for w, N in (("moss", 42), ("anima", 28)) for L in range(-1, N) for n, _, q in SEL]
random.Random(5).shuffle(fs)
res = []
t0 = time.time()
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)

    def ask(x, q, k):
        ids = c.generate(
            c.tokenize(q, image=x, min_length=1, thinking=False), do_sample=False, max_length=k, temperature=1.0, top_k=50, top_p=1.0, min_p=0.0, repetition_penalty=1.0, seed=0
        )
        return c.decode(ids).split("</think>")[-1].strip()

    ims = {}
    for w, L, n, q in fs:
        im = Image.open(f"{S}/ab/{w}_{L}_{n}.png").convert("RGB")
        x = torch.from_numpy(np.asarray(im).astype(np.float32) / 255)[None]
        r = ask(
            x, "Read the text written in this image. Copy it exactly letter by letter, including any misspelling. If there is no text answer NONE. Answer only with the text.", 40
        )
        y = ask(x, q + " Answer yes or no.", 4)
        a = np.asarray(im.resize((24, 24), Image.BOX)).astype(float)
        b = np.asarray(Image.open(f"{S}/ab/{w}_-1_{n}.png").convert("RGB").resize((24, 24), Image.BOX)).astype(float)
        res.append(
            dict(
                w=w,
                L=L,
                n=n,
                read=r,
                sim=difflib.SequenceMatcher(None, norm(D[n][1]), norm(r)).ratio(),
                exact=norm(r) == norm(D[n][1]),
                scene=y.lower().startswith("yes"),
                dist=float(abs(a - b).mean() / 255),
            )
        )
        json.dump(res, open(S + "/ab/results.json", "w"))
print("CHK judged", len(res), round(time.time() - t0), "s")
