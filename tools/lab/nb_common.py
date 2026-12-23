import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.abspath(os.environ.get("LAB_DIR", HERE + "/out"))
os.makedirs(S, exist_ok=True)
sys.argv = [sys.argv[0], "--use-pytorch-cross-attention"]
root = os.path.abspath(os.environ.get("COMFYUI_DIR", HERE + "/../../../.."))
os.chdir(root)
sys.path[:0] = [root, HERE]
import comfy.options

comfy.options.enable_args_parsing()
import torch, random, time, comfy.sd, comfy.utils, comfy.model_management as mm, folder_paths
from tx_prompts import P, Q

dev = "cuda"
TAPS = [8, 16, 24, 31]
te = lambda n: folder_paths.get_full_path_or_raise("text_encoders", n)
# ---- corpus: synthetic Anima-style prompts (tags, natural language, mixed); no test prompt is in it
C = "red blue green yellow pink purple white black orange silver golden brown grey teal".split()
WHO = "girl boy woman man knight witch elf robot cat dog dragon fox rabbit child soldier princess pirate angel demon samurai nurse chef dancer".split()
WEAR = "dress jacket hoodie kimono armor coat shirt skirt sweater uniform cape swimsuit suit scarf hat boots gloves apron".split()
OBJ = "sword umbrella book lantern guitar apple cup candle flower camera shield staff balloon letter clock teapot basket mirror phone hammer".split()
DO = "holding|looking at|sitting on|jumping over|leaning against|running towards|hiding behind|reaching for|pointing at|carrying|painting|kicking|hugging|standing next to|floating above|sleeping beside".split(
    "|"
)
WHERE = "in a forest|on a beach|in a classroom|on a rooftop|in a library|under the rain|in a snowy field|in space|in a neon city|inside a cathedral|by a river|in a kitchen|at a train station|in ancient ruins|underwater|in a desert".split(
    "|"
)
TAG = "long hair|short hair|twintails|ponytail|braid|blue eyes|red eyes|green eyes|smile|open mouth|closed eyes|blush|looking at viewer|from behind|from above|from side|full body|upper body|close-up|cowboy shot|wide shot|night|sunset|day|cloudy sky|starry sky|depth of field|simple background|white background|animal ears|tail|wings|horns|glasses|hair ribbon|hair flower|barefoot|sitting|standing|lying|wind|petals|sparkle|dramatic lighting|backlighting|detailed background|1girl|1boy|2girls|solo|sketch|watercolor|monochrome|chibi".split(
    "|"
)
NUM = "one two three four five".split()
SIDE = "on the left|on the right|in the center|in the background|in the foreground".split("|")


def corpus(n, seed):
    r = random.Random(seed)
    c = r.choice
    out = []

    def who():
        return f"{c(['a', 'the', 'a small', 'a tall', 'an old', 'a young'])} {c(WHO)} with {c(C)} hair and a {c(C)} {c(WEAR)}"

    def nl():
        return c(
            [
                f"{who()} is {c(DO)} a {c(C)} {c(OBJ)} {c(WHERE)}",
                f"{who()} {c(SIDE)} is {c(DO)} {who()}",
                f"{c(NUM)} {c(C)} {c(OBJ)}s {c(SIDE)} and a {c(C)} {c(OBJ)} {c(SIDE)}",
                f"{who()} stands {c(WHERE)} while {who()} is {c(DO)} them",
                f"a {c(C)} {c(WHO)} {c(DO)} a {c(['huge', 'tiny', 'broken', 'glowing'])} {c(OBJ)} {c(WHERE)}",
            ]
        )

    tags = lambda k: ", ".join(r.sample(TAG, k))
    for _ in range(n):
        body = c(
            [
                lambda: tags(r.randint(8, 16)),
                lambda: nl() + ". " + nl().capitalize() + ".",
                lambda: tags(r.randint(3, 8)) + ", " + nl(),
                lambda: nl() + ", " + tags(r.randint(2, 6)),
            ]
        )()
        out.append(c([Q, "", "masterpiece, best quality, "]) + body)
    return out


class Enc:
    def __init__(s, file, kind):
        s.clip = comfy.sd.load_clip([te(file)], clip_type=getattr(comfy.sd.CLIPType, kind))
        s.clip.load_model()
        cs = s.clip.cond_stage_model
        s.name = cs.clip_name
        s.inner = getattr(cs, cs.clip)
        s.inner.set_clip_options({"execution_device": s.clip.patcher.load_device})
        w = getattr(s.clip.tokenizer, s.name)
        s.tok = w.tokenizer

    def ids(s, t):
        return s.tok(t, add_special_tokens=False)["input_ids"]

    def ends(s, ids):
        e, o = [], 0
        for t in s.tok.convert_ids_to_tokens(ids):
            o += len(t)
            e.append(o)
        return e

    def states(s, t, taps):
        ids = s.ids(t)
        emb, mask, num, info = s.inner.process_tokens([ids], s.clip.patcher.load_device)
        o = s.inner.transformer(None, mask, embeds=emb, num_tokens=num, intermediate_output=taps, final_layer_norm_intermediate=False, dtype=torch.float32, embeds_info=info)
        return ids, o


def feats(e9, t, ends06):
    ids, o = e9.states(t, TAPS)
    h = o[1][0].float()  # taps, tokens, 4096
    h = h / h.pow(2).mean(-1, keepdim=True).sqrt()
    e = e9.ends(ids)
    j, idx = 0, []
    for x in ends06:
        while e[j] < x:
            j += 1
        idx.append(j)
    x = h[:, idx].permute(1, 0, 2).reshape(len(idx), -1)
    return torch.cat([x, torch.ones(len(idx), 1, device=x.device)], 1)


def target(n, t):
    toks = n.clip.tokenize(t)
    ids = [x[0] for x in toks[n.name][0]]
    return ids, n.clip.encode_from_tokens(toks, return_dict=True)["cond"][0].float().to(dev), n.ends(ids)
