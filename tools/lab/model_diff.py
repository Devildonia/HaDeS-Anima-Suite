import os

os.chdir(os.environ["LAB_DIR"])  # base, other and third model as absolute paths
# official turbo v1.2 minus anima-base-v1.0: change per block and part, similarity with the public LoRAs
import re, sys, json, torch, collections
from safetensors import safe_open
from safetensors.torch import load_file

N = lambda s: re.sub(r"[._]", "_", re.sub(r"^(model\.diffusion_model\.|diffusion_model\.|lora_unet_|transformer\.|net\.)+", "", s))


def L(n):
    d = load_file(f"turbos/{n}.safetensors")
    o = {}
    for q in d:
        if re.search(r"lora_down|lora_A", q):
            st = re.split(r"\.(?:lora_down|lora_A)", q)[0]
            a = d.get(st + ".alpha")
            dn = d[q].float().flatten(1)
            s = float(a) / dn.shape[0] if a is not None else 1.0
            o[N(st)] = (d[q.replace("lora_down", "lora_up").replace("lora_A", "lora_B")].float().flatten(1) * s, dn)
    return o


D = {n: L(n) for n in ("bif", "einhorn8", "rdbt")}
a = safe_open(sys.argv[1], "pt")
b = safe_open(sys.argv[2], "pt")
ka = {N(k): k for k in a.keys()}
kb = {N(k): k for k in b.keys()}
print("CHK keys base", len(ka), "turbo", len(kb), "only one", len(set(ka) ^ set(kb)))
num = collections.Counter()
den = collections.Counter()
dt = {n: [0.0, 0.0, 0.0] for n in D}
en = collections.defaultdict(list)
same = 0
for k in ka:
    if k not in kb:
        continue
    x = a.get_tensor(ka[k]).cuda().float()
    y = b.get_tensor(kb[k]).cuda().float()
    d = y - x
    if d.abs().max() == 0:
        same += 1
    m = re.match(r"blocks_(\d+)_", k)
    if not m or d.ndim != 2:
        continue
    i = int(m[1])
    p = "cross" if "cross_attn" in k else "self" if "self_attn" in k else "mlp" if "mlp" in k else "mod"
    for g in (f"b{i:02d}", p):
        num[g] += float((d * d).sum())
        den[g] += float((x * x).sum())
    if i in (4, 14, 22, 26) and p in ("self", "mlp"):
        s = torch.linalg.svdvals(d) ** 2
        en[p].append([round(float(s[:r].sum() / s.sum()), 3) for r in (2, 16, 64, 256)])
    q = k[:-7] if k.endswith("_weight") else k
    for n in D:
        if q in D[n]:
            u, v = (t.cuda() for t in D[n][q])
            w = u @ v
            dt[n][0] += float((w * d).sum())
            dt[n][1] += float((w * w).sum())
            dt[n][2] += float((d * d).sum())
print("CHK identical tensors", same)
print("CHK change % per group", {g: round(100 * (num[g] / den[g]) ** 0.5, 2) for g in sorted(num)})
print("CHK similarity", {n: round(t[0] / (t[1] * t[2]) ** 0.5, 4) if t[1] else None for n, t in dt.items()})
print("CHK energy at rank 2/16/64/256", {p: torch.tensor(v).mean(0).tolist() for p, v in en.items()})
if len(sys.argv) > 3:
    t = safe_open(sys.argv[3], "pt")
    kt = {N(k): k for k in t.keys()}
    r = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    for k in ka:
        m = re.match(r"blocks_(\d+)_", k)
        if not m or not k.endswith("weight"):
            continue
        x = a.get_tensor(ka[k]).cuda().float()
        d = (b.get_tensor(kb[k]).cuda().float() - x).flatten()
        e = (t.get_tensor(kt[k]).cuda().float() - x).flatten()
        for g in ("all", f"b{int(m[1]):02d}"):
            r[g][0] += float(d @ e)
            r[g][1] += float(d @ d)
            r[g][2] += float(e @ e)
    print("CHK similarity with third model", {g: round(v[0] / max((v[1] * v[2]) ** 0.5, 1e-12), 3) for g, v in sorted(r.items())})
