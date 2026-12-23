import os

LAB = os.environ["LAB_DIR"]
import re, sys, json, torch, collections
from safetensors import safe_open
from safetensors.torch import load_file

torch.set_num_threads(8)
base = safe_open(sys.argv[1], "pt")
canon = {re.sub(r"[._]", "_", re.sub(r"^(net|model\.diffusion_model|diffusion_model)\.", "", k[:-7])): k for k in base.keys() if k.endswith(".weight")}
out = {}
for n in ("bif", "einhorn8", "rdbt"):
    d = load_file(f"{LAB}/turbos/{n}.safetensors")
    E = collections.defaultdict(float)
    K = collections.defaultdict(float)
    miss = 0
    for q in [k for k in d if re.search(r"(lora_down|lora_A)", k)]:
        stem = re.split(r"\.(?:lora_down|lora_A)", q)[0]
        up = d.get(q.replace("lora_down", "lora_up").replace("lora_A", "lora_B"))
        c = re.sub(r"[._]", "_", re.sub(r"^(diffusion_model\.|lora_unet_|transformer\.|net\.)+", "", stem))
        w = canon.get(c)
        if up is None or w is None:
            miss += 1
            continue
        dn = d[q].float().flatten(1)
        up = up.float().flatten(1)
        a = d.get(stem + ".alpha")
        s = float(a) / dn.shape[0] if a is not None else 1.0
        e = float(((up.T @ up) * (dn @ dn.T)).sum()) * s * s
        b = float(base.get_tensor(w).float().pow(2).sum())
        m = re.search(r"^blocks_(\d+)_(.*)", c)
        L = int(m[1]) if m else -1
        E[L] += e
        K[L] += b
        E["t:" + (m[2] if m else re.sub(r"\d+", "N", c))] += e
        K["t:" + (m[2] if m else re.sub(r"\d+", "N", c))] += b
    out[n] = {str(k): (E[k] / K[k]) ** 0.5 for k in E}
    print("==", n, "unmatched", miss)
    print(" blocks % change:", " ".join(f"{L}:{100 * out[n][str(L)]:.1f}" for L in range(28) if str(L) in out[n]))
    print(" by part:", {k[2:]: round(100 * v, 1) for k, v in sorted(out[n].items(), key=lambda x: -x[1]) if k.startswith("t:")})
json.dump(out, open(LAB + "/turbos/map.json", "w"))
