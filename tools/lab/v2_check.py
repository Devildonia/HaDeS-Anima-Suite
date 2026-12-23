from v2_common import *

D_ = json.load(open(O + "/fix.json"))
let = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())
with torch.inference_mode():
    c = comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    t0 = time.time()
    n = 0
    for x in D_:
        if not x["use"] or "spell" in x:
            continue
        im = Image.open(f"{O}/{'raw' if x['why'] == 'native' else 'fixed'}/{x['i']:04d}{'' if x['why'] == 'native' else '_' + x['pick']}.png").convert("RGB").crop(x["mb"])
        k = 640 / max(im.size)
        im = im.resize((max(32, round(im.width * k)), max(32, round(im.height * k))), Image.LANCZOS)
        x["spell"] = ask(
            c,
            torch.from_numpy(np.asarray(im).astype(np.float32) / 255)[None],
            "Spell the text in this image letter by letter, exactly as painted, including wrong, repeated or missing letters. Separate letters with hyphens and words with spaces. Answer only with the letters.",
            140,
        )
        n += 1
        if n % 50 == 0:
            json.dump(D_, open(O + "/fix.json", "w"), indent=0)
            print("CHK", n, round((time.time() - t0) / n, 2), "s each", flush=True)
for x in D_:
    if x["use"]:
        x["spell_ok"] = let(x["spell"]) == let(x["text"])
        x["use2"] = x["spell_ok"]
json.dump(D_, open(O + "/fix.json", "w"), indent=0)
U = [x for x in D_ if x["use"]]
print("CHK agree", sum(x["spell_ok"] for x in U), "/", len(U))
[print("CHK", x["i"], repr(x["text"]), repr(x["spell"][:90])) for x in U if not x["spell_ok"]]
