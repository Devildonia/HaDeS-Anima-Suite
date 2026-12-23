import sys

which, only = sys.argv[1], sys.argv[2]
from ab_common import *

get = lambda k, n: folder_paths.get_full_path_or_raise(k, n)
with torch.inference_mode():
    if which == "moss":
        c = comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
        fix = lambda p: p.replace("no humans, ", "").replace("1girl", "a girl")
        neg = ""
        steps, cfg, sch, N, ch, k = 8, 1.0, "simple", 42, 128, 48
        m = comfy.sd.load_diffusion_model(get("diffusion_models", "HaDeS_MOSS_v1.0_Turbo.safetensors"))
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", [f for f in folder_paths.get_filename_list("vae") if "flux2" in f.lower()][0])))
    else:
        c = comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")])
        fix = lambda p: Q + p
        neg = "worst quality, low quality, score_1, score_2, score_3, artist name, nsfw, explicit"
        steps, cfg, sch, N = 18, 4.5, "normal", 28
        m = comfy.sd.load_diffusion_model(get("diffusion_models", "Anima HaDeS v3.0.safetensors"))
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae", "qwen_image_vae.safetensors")))
    e = lambda t: c.encode_from_tokens_scheduled(c.tokenize(t))
    C = {n: e(fix(D[n][0])) for n, *_ in SEL}
    ng = e(neg)
    t0 = time.time()
    blocks = None if which == "moss" else m.model.diffusion_model.blocks
    for L in [-1] if only == "ref" else range(-1, N):
        mm_ = m
        if which == "moss" and L >= 0:
            mm_ = m.clone()
            mm_.set_model_patch_replace(lambda a, x: {"img": a["img"]}, "dit", "single_block", L)
        if which == "anima" and L >= 0:
            blocks[L].forward = lambda x, *a, **kw: x
        for n, s, _ in SEL:
            f = f"{S}/ab/{which}_{L}_{n}.png"
            if os.path.exists(f):
                continue
            lat = torch.zeros(1, 128, 48, 48) if which == "moss" else torch.zeros(1, 16, 1, 96, 96)
            lat = comfy.sample.fix_empty_latent_channels(mm_, lat)
            save(vae, comfy.sample.sample(mm_, comfy.sample.prepare_noise(lat, s), steps, cfg, "euler", sch, C[n], ng, lat, seed=s), f)
        if which == "anima" and L >= 0:
            del blocks[L].forward
    print("CHK", which, only, round(time.time() - t0), "s", flush=True)
