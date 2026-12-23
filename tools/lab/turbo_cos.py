import os

os.chdir(os.environ["LAB_DIR"])
import re, torch, itertools
from safetensors.torch import load_file


def L(n):
    d = load_file(f"turbos/{n}.safetensors")
    o = {}
    for q in d:
        if re.search(r"lora_down|lora_A", q):
            st = re.split(r"\.(?:lora_down|lora_A)", q)[0]
            a = d.get(st + ".alpha")
            dn = d[q].float().flatten(1)
            s = float(a) / dn.shape[0] if a is not None else 1.0
            o[re.sub(r"[._]", "_", re.sub(r"^(diffusion_model\.|lora_unet_|transformer\.|net\.)+", "", st))] = (
                d[q.replace("lora_down", "lora_up").replace("lora_A", "lora_B")].float().flatten(1) * s,
                dn,
            )
    return o


D = {n: L(n) for n in ("bif", "einhorn8", "rdbt")}
dot = lambda x, y: float(((x[0].T @ y[0]) * (x[1] @ y[1].T)).sum())
for a, b in itertools.combinations(D, 2):
    k = [q for q in D[a] if q in D[b]]
    print(
        a,
        b,
        "shared layers",
        len(k),
        "similarity",
        round(sum(dot(D[a][q], D[b][q]) for q in k) / (sum(dot(D[a][q], D[a][q]) for q in k) * sum(dot(D[b][q], D[b][q]) for q in k)) ** 0.5, 3),
    )
