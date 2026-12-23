from nb_common import *
import comfy.sample

get = lambda k, n: comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise(k, n))
u, t, v = get("diffusion_models", "Anima HaDeS v3.0.safetensors"), get("text_encoders", "qwen_3_06b_base.safetensors"), get("vae", "qwen_image_vae.safetensors")
from comfy.model_detection import unet_prefix_from_state_dict as pf

pre = pf(u)
print("CHK unet prefix", repr(pre))
aio = {"model.diffusion_model." + k[len(pre) :]: x for k, x in u.items() if k.startswith(pre)}
aio.update({"cond_stage_model.qwen3_06b.transformer." + k: x for k, x in t.items()})
aio.update({"first_stage_model." + k: x for k, x in v.items()})
print("CHK AIO size GB", round(sum(x.numel() * x.element_size() for x in aio.values()) / 1e9, 2), "tensors", len(aio))


def img(m, c, va):
    e = lambda s: c.encode_from_tokens_scheduled(c.tokenize(s))
    lat = comfy.sample.fix_empty_latent_channels(m, torch.zeros(1, 16, 1, 96, 96))
    return va.decode(comfy.sample.sample(m, comfy.sample.prepare_noise(lat, 42), 12, 4.5, "euler", "normal", e(P[0][1]), e("low quality"), lat, seed=42))


with torch.inference_mode():
    m, c, va = comfy.sd.load_state_dict_guess_config(dict(aio))[:3]
    print("CHK loaded", type(m.model).__name__, type(c.cond_stage_model).__name__, va is not None, flush=True)
    a = img(m, c, va)
    b = img(comfy.sd.load_diffusion_model_state_dict(dict(u)), comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")]), comfy.sd.VAE(sd=dict(v)))
    print("CHK AIO vs separate files, max pixel diff", float((a - b).abs().max()), flush=True)
    del m, c, va
    mm.unload_all_models()
    torch.cuda.empty_cache()
    N = Enc("qwen_3_06b_base.safetensors", "STABLE_DIFFUSION")
    H = Enc("qwen3.5_9b_int8_convrot.safetensors", "MOSS_IMAGE")
    T = torch.load(S + "/nb/translator.pt")
    W = T["W"].to(dev)
    fx = torch.load(S + "/nb/test_feats_hybrid.pt")[:8]
    for i, p in enumerate(P):
        _, y, e = target(N, p[1])
        x = feats(H, p[1], e)[1:]
        h = fx[i][1].to(dev)[1:]
        cs = [round(float(torch.cosine_similarity(x[:, k * 4096 : (k + 1) * 4096], h[:, k * 4096 : (k + 1) * 4096]).mean()), 3) for k in range(4)]
        yb = T["ybar"].to(dev)
        f = lambda q: round(float(1 - ((q @ W - y[1:]) ** 2).sum() / ((y[1:] - yb) ** 2).sum()), 3)
        print("CHK int8 vs hybrid cos per tap", cs, "| R2 hybrid", f(h), "int8", f(x), flush=True)
