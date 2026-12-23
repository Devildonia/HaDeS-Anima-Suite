import sys

STEPS, BATCH, LR, RANK = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), 16
RUN = sys.argv[4]
BLK = range(8, 18) if sys.argv[5] == "mid" else range(28)
from ab_common import *
import math, safetensors.torch as st_

O = S + "/mvp"
items = [x for x in json.load(open(O + "/items.json")) if x["ok"]]
get = lambda k, n: folder_paths.get_full_path_or_raise(k, n)
with torch.no_grad():
    c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    data = []
    p = comfy.sd.load_diffusion_model(get("diffusion_models", "Anima HaDeS v3.0.safetensors"))
    bm = p.model
    dm = bm.diffusion_model
    for x in items:
        im = torch.from_numpy(np.asarray(Image.open(f"{O}/img/{x['i']:04d}.png").convert("RGB")).astype(np.float32) / 255)[None]
        z = vae.encode(im)
        if z.ndim == 4:
            z = z.unsqueeze(2)
        cap = "" if x["i"] % 10 == 9 else "no humans, " + x["cap"]
        q = c.encode_from_tokens_scheduled(c.tokenize(cap))[0]
        data.append((bm.process_latent_in(z.float()).cpu(), q[0].cpu(), q[1]["t5xxl_ids"].cpu()))
    print("CHK data", len(data), tuple(data[0][0].shape), "latent std", round(float(data[0][0].std()), 2), flush=True)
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
for n in names:
    m = comfy.utils.get_attr(dm, n)
    a = torch.empty(RANK, m.weight.shape[1], device=dev)
    torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gen)
    L[n] = (torch.nn.Parameter(torch.zeros(m.weight.shape[0], RANK, device=dev)), torch.nn.Parameter(a))
    m.register_forward_hook(lambda mod, i, o, n=n: o + ((i[0].float() @ L[n][1].T) @ L[n][0].T).to(o.dtype))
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
print("CHK lora modules", len(names), "params M", round(sum(q.numel() for q in ps) / 1e6, 1), "dtype", bm.get_dtype(), flush=True)


def fw(b, t, noise):
    x0 = torch.cat([data[i][0] for i in b]).to(dev)
    xt = (1 - t.view(-1, 1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1, 1) * noise
    cx = []
    for i in b:
        cx.append(dm.preprocess_text_embeds(data[i][1].to(dev, dt), data[i][2].to(dev).reshape(1, -1)))
    v = dm(xt.to(dt), t.to(dt), torch.cat(cx), transformer_options={})
    return ((v.float() - (noise - x0)) ** 2).mean((1, 2, 3, 4))


def save_l(s):
    sd = {}
    for n, (u, d) in L.items():
        sd[f"diffusion_model.{n}.lora_up.weight"] = u.detach().cpu().contiguous()
        sd[f"diffusion_model.{n}.lora_down.weight"] = d.detach().cpu().contiguous()
        sd[f"diffusion_model.{n}.alpha"] = torch.tensor(float(RANK))
    st_.save_file(sd, f"{O}/{RUN}_{s}.safetensors")


r = random.Random(0)
mm.in_training = True
t0 = time.time()
hist = []
with torch.inference_mode(False), torch.enable_grad():
    for s in range(1, STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1, s / 30)
        b = r.sample(range(len(data)), BATCH)
        u = torch.rand(BATCH, device=dev, generator=gen)
        t = 3 * u / (1 + 2 * u)
        loss = fw(b, t, torch.randn((BATCH,) + data[0][0].shape[1:], device=dev, generator=gen)).mean()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        opt.zero_grad()
        hist.append(float(loss))
        if s in (1, 5) or s % 100 == 0:
            print(
                "CHK step",
                s,
                "loss",
                round(sum(hist[-100:]) / len(hist[-100:]), 4),
                "grad",
                round(float(gn), 4),
                round((time.time() - t0) / s, 2),
                "s/step mem",
                round(torch.cuda.max_memory_allocated() / 1e9, 1),
                flush=True,
            )
        if s == STEPS // 2 or s == STEPS:
            save_l(s)
print("CHK done", round(time.time() - t0), "s")
