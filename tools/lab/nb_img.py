from nb_common import *
import comfy.sample, numpy as np, torch.nn.functional as F
from PIL import Image

NEG = "worst quality, low quality, score_1, score_2, score_3, artist name"
T = torch.load(S + "/nb/translator.pt")
W = T["W"].to(dev)
cols = T["cols"].to(dev)
fx = torch.load(S + "/nb/test_feats_hybrid.pt")[:8]
clip = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("vae", "qwen_image_vae.safetensors")))
enc = lambda t: clip.encode_from_tokens_scheduled(clip.tokenize(t))


def src9(i):
    p = fx[i][1].to(dev)[:, cols] @ W
    p[0] = T["first"].to(dev)
    return p[None].cpu()


with torch.inference_mode():
    nat = [enc(p[1])[0] for p in P]
    neg = enc(NEG)
    m = comfy.sd.load_diffusion_model(folder_paths.get_full_path_or_raise("diffusion_models", "Anima HaDeS v3.0.safetensors"))
    for i, p in enumerate(P):
        w = (i + 3) % 8
        for arm, s in (("native", nat[i][0]), ("9b", src9(i)), ("wrong06", nat[w][0]), ("wrong9b", src9(w))):
            c = [[s.to(nat[i][0]), nat[i][1]]]
            lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
            z = comfy.sample.prepare_noise(lat, 42)
            im = vae.decode(comfy.sample.sample(m, z, 20, 4.5, "euler", "normal", c, neg, lat, seed=42))
            im = im.reshape(-1, *im.shape[-3:])[0]
            Image.fromarray((im.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)).save(f"{S}/nb/{p[0]}_{arm}.png")
        print("CHK", p[0], flush=True)
arms = ("native", "9b", "wrong06", "wrong9b")
X = Image.new("RGB", (8 * 300, 1200))
for c, p in enumerate(P):
    for r, a in enumerate(arms):
        X.paste(Image.open(f"{S}/nb/{p[0]}_{a}.png").resize((300, 300)), (c * 300, r * 300))
X.save(S + "/nb/sheet.png")
