import sys

STEPS, BATCH, LR, RANK = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), 16
RUN = sys.argv[4]
LAM = float(sys.argv[6])
BLK = range(8, 18) if sys.argv[5] == "mid" else range(28)
from v2_common import *

ART = json.load(open(HERE + "/artist_tags.json", encoding="utf-8"))["train"]  # 12 artist tags, see README.md
import math, safetensors.torch as st_

items = [x for x in json.load(open(O + "/fix.json")) if x.get("use2")]
RG = json.load(open(O + "/reg.json"))
# style and artist tags protected by the no-text batches; none of them is used in the style test
TAGS = [
    ART[0],
    ART[1],
    ART[2],
    ART[3],
    ART[4],
    ART[5],
    ART[6],
    ART[7],
    ART[8],
    ART[9],
    ART[10],
    ART[11],
    "1980s (style)",
    "2000s (style)",
    "pastel colors",
    "ink wash painting",
    "colored pencil (medium)",
    "impressionism",
    "art nouveau",
    "comic, halftone",
    "pixel art",
    "lineart, monochrome",
    "chibi",
    "gouache (medium)",
]
with torch.no_grad():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    data = []
    reg = []
    p = comfy.sd.load_diffusion_model(get("diffusion_models", os.environ.get("LAB_M", "Anima HaDeS v3.0") + ".safetensors"))
    bm = p.model
    dm = bm.diffusion_model

    def lat(f):
        z = vae.encode(load(f))
        return bm.process_latent_in((z.unsqueeze(2) if z.ndim == 4 else z).float()).cpu()

    def txt(t):
        q = c.encode_from_tokens_scheduled(c.tokenize(t))[0]
        return q[0].cpu(), q[1]["t5xxl_ids"].cpu()

    for x in items:
        M = torch.zeros(1, 1, 1, 768, 768)
        a, b, cc, d = x["mb"]
        M[..., b:d, a:cc] = 1
        M = torch.nn.functional.avg_pool2d(M[0], 8)[None]
        data.append(
            (lat(f"{O}/{'raw' if x['why'] == 'native' else 'fixed'}/{x['i']:04d}{'' if x['why'] == 'native' else '_' + x['pick']}.png"), [txt(Q + x["cap"]), txt(x["cap"])], M)
        )
    for i, t in enumerate(RG):
        reg.append((lat(f"{O}/reg/{i:04d}.png"), [txt(t), txt(t[len(Q) :])] + [txt(Q + g + ", " + t[len(Q) :]) for g in random.Random(i).sample(TAGS, 3)]))
    NG = txt(NEG)
    print("CHK data", len(data), "reg", len(reg), tuple(data[0][0].shape), flush=True)
    del c, vae
    mm.unload_all_models()
    mm.load_models_gpu([p], force_full_load=True)
dm.requires_grad_(False)
names = [
    n
    for n, m in dm.named_modules()
    if isinstance(m, torch.nn.Linear)
    and m.weight.ndim == 2
    and (n.startswith("llm_adapter.blocks") or (n.startswith("blocks.") and int(n.split(".")[1]) in BLK and "adaln" not in n))
]
gen = torch.Generator(device=dev).manual_seed(0)
L = {}
ON = [True]
for n in names:
    m = comfy.utils.get_attr(dm, n)
    a = torch.empty(RANK, m.weight.shape[1], device=dev)
    torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gen)
    L[n] = (torch.nn.Parameter(torch.zeros(m.weight.shape[0], RANK, device=dev)), torch.nn.Parameter(a))
    m.register_forward_hook(lambda mod, i, o, n=n: o if not ON[0] else o + ((i[0].float() @ L[n][1].T) @ L[n][0].T).to(o.dtype))
import comfy.quant_ops, types

_ck = comfy.quant_ops.ck
_orig = _ck.rms_rope_split_half


def _rr(x, pe, sc, eps):
    h = torch.nn.functional.rms_norm(x.float(), x.shape[-1:], sc.float(), eps)
    sh = h.shape
    h = h.reshape(*sh[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2)
    h = pe[..., 0] * h[..., 0] + pe[..., 1] * h[..., 1]
    return h.movedim(-1, -2).reshape(sh).to(x.dtype)


_chk = []


def rr(q, k, pe, a, b=None, epsilon=1e-6, rot_dim=0):
    out = _rr(q, pe, a, epsilon), _rr(k, pe, b, epsilon)
    if not _chk:
        with torch.no_grad():
            r = _orig(q.detach(), k.detach(), pe, a, b, epsilon)
        _chk.append(max(float((u.detach().float() - v.float()).abs().max() / v.float().abs().max()) for u, v in zip(out, r)))
        print("CHK rope op vs original, max relative diff", _chk[0], flush=True)
    return out


_ck.rms_rope_split_half = rr
ps = [q for u in L.values() for q in u]
opt = torch.optim.AdamW(ps, lr=LR, weight_decay=0.01)
dt = torch.bfloat16
EMA = [q.detach().clone() for q in ps]
print("CHK lora modules", len(names), "params M", round(sum(q.numel() for q in ps) / 1e6, 1), "dtype", bm.get_dtype(), flush=True)


def pred(xt, t, cs):
    cx = torch.cat([dm.preprocess_text_embeds(q[0].to(dev, dt), q[1].to(dev).reshape(1, -1)) for q in cs])
    return dm(xt.to(dt), t.to(dt), cx, transformer_options={}).float()


def fw(src, t, noise, cs):
    x0 = torch.cat([d[0] for d in src]).to(dev)
    tt = t.view(-1, 1, 1, 1, 1)
    xt = (1 - tt) * x0 + tt * noise
    with torch.no_grad():
        ON[0] = False
        v0 = pred(xt, t, cs)
        ON[0] = True
    v = pred(xt, t, cs)
    k = (v - v0) ** 2
    if len(src[0]) == 2:
        return LAM * k.mean(), k.mean(), None
    M = torch.cat([d[2] for d in src]).to(dev)
    T = lambda e, m: (e * m).mean((1, 2, 3, 4)) / m.mean((1, 2, 3, 4)).clamp(min=0.08)
    w = noise - x0
    a, b, o = T((v - w) ** 2, M), T((v0 - w) ** 2, M), T(k, 1 - M)
    return (a + LAM * o).mean(), o.mean(), (a - b).mean()


def save_l(s):
    sd = {}
    for k, n in enumerate(L):
        u, d = EMA[2 * k], EMA[2 * k + 1]
        sd[f"diffusion_model.{n}.lora_up.weight"] = u.detach().cpu().contiguous()
        sd[f"diffusion_model.{n}.lora_down.weight"] = d.detach().cpu().contiguous()
        sd[f"diffusion_model.{n}.alpha"] = torch.tensor(float(RANK))
    st_.save_file(sd, f"{O}/{RUN}_{s}.safetensors")


r = random.Random(0)
mm.in_training = True
t0 = time.time()
hist = []
KR = []
KO = []
with torch.inference_mode(False), torch.enable_grad():
    for s in range(1, STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1, s / 50) * (0.02 + 0.98 * (0.5 + 0.5 * math.cos(math.pi * s / STEPS)))
        for g in (0, 1) if s % 2 else (0, 0, 1):  # one or two sign batches and one no-text batch per step
            src = r.sample(reg if g else data, BATCH)
            cs = [NG if g and r.random() < 0.2 else r.choice(d[1]) for d in src]
            u = (torch.rand(BATCH, device=dev, generator=gen) + torch.arange(BATCH, device=dev)) / BATCH
            t = 3 * u / (1 + 2 * u)
            loss, keep, gain = fw(src, t, torch.randn((BATCH,) + data[0][0].shape[1:], device=dev, generator=gen), cs)
            (loss / 2).backward()
            (KR if g else KO).append(float(keep))
            gain is not None and hist.append(float(gain))
        gn = torch.nn.utils.clip_grad_norm_(ps, 0.15)
        opt.step()
        opt.zero_grad()
        dec = min(0.995, (1 + s) / (10 + s))
        with torch.no_grad():
            torch._foreach_lerp_(EMA, ps, 1 - dec)
        if s in (1, 5) or s % 100 == 0:
            print(
                "CHK step",
                s,
                "text gain vs HaDeS",
                round(sum(hist[-100:]) / len(hist[-100:]), 4),
                "drift outside",
                round(sum(KO[-100:]) / len(KO[-100:]), 5),
                "drift no-text",
                round(sum(KR[-50:]) / max(1, len(KR[-50:])), 5),
                "grad",
                round(float(gn), 4),
                round((time.time() - t0) / s, 2),
                "s/step mem",
                round(torch.cuda.max_memory_allocated() / 1e9, 1),
                flush=True,
            )
        if s % 100 == 0 or s == STEPS:
            save_l(s)
print("CHK done", round(time.time() - t0), "s")
