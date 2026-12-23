from v2_common import *
T="Copper Dolphin Club|WARNING: NOISY OCTOPUS|Protected Biscuit|The Gardener's Telescope|Return the bicycle on Friday|Discover the Frozen Volcano|Smoky pancake and cheese|Lunar Orchestra Club|Stubborn Astronaut|Hidden Lagoon|Submarine Four to Peninsula|Wonderful Grandma".replace("Protected Biscuit","Collect the Biscuit").replace("Frozen Volcano","Arctic Volcano").replace("Submarine Four to Peninsula","Submarine and Peninsula").split("|")
tr=[norm(x["text"]) for x in json.load(open(O+"/fix.json")) if x.get("use2")]; voc=set(w for t in tr for w in t.split()); T=[t for t in T]
print("CHK in training as a whole:",[t for t in T if norm(t) in tr],"words not in training:",sorted({w for t in T for w in norm(t).split()}-voc),"test words in training:",sorted({w for _,_,x in TEST for w in norm(x).split()}&voc))
J=[(f"k_{n[2:]}",p.replace(x,t),t,s) for (n,p,x),t in zip(TEST,T) for s in TSEED[:3]]
with torch.inference_mode():
    c=comfy.sd.load_clip([te("qwen_3_06b_base.safetensors")]); e=lambda t:c.encode_from_tokens_scheduled(c.tokenize(t)); C={p:e(Q+p) for _,p,_,_ in J}; ng=e(NEG); m0=comfy.sd.load_diffusion_model(get("diffusion_models","Anima HaDeS v3.0.safetensors")); vae=comfy.sd.VAE(sd=comfy.utils.load_torch_file(get("vae","qwen_image_vae.safetensors")))
    for a in ("base","v2b"):
        m=m0 if a=="base" else comfy.sd.load_lora_for_models(m0,None,comfy.utils.load_torch_file(O+"/texto_v2b_1500.safetensors"),1.0,0)[0]
        for n,p,_,s in J:
            f=f"{O}/eval/{n}_{s}_{a}.png"
            if not os.path.exists(f): lat=comfy.sample.fix_empty_latent_channels(m,torch.zeros(1,16,1,96,96)); save(vae,comfy.sample.sample(m,comfy.sample.prepare_noise(lat,s),18,4.5,"euler","normal",C[p],ng,lat,seed=s),f)
    del m,m0; mm.unload_all_models(); c=comfy.sd.load_clip([te("qwen3.5_9b_int8_convrot.safetensors")],clip_type=comfy.sd.CLIPType.MOSS_IMAGE); R={(n,s,a):ask(c,load(f"{O}/eval/{n}_{s}_{a}.png"),READ,40) for n,_,_,s in J for a in ("base","v2b")}
old=json.load(open(O+"/eval_test.json")); wr=lambda r,x:[w in norm(r).split() for w in norm(x).split() if w not in SMALL]
print("CHK same texts exact",{a:sum(norm(R[n,s,a])==norm(t) for n,_,t,s in J) for a in ("base","v2b")},"/",len(J))
for a in ("base","v2b"):
    k=[b for n,_,t,s in J for b in wr(R[n,s,a],t)]; u=[b for n,_,x in TEST for s in TSEED for b in wr(old[f"{n}_{s}_{a}"]["read"],x)]; print("CHK",a,"words right: training words",sum(k),"/",len(k),"exam words",sum(u),"/",len(u))
for n,_,t,s in J: print("CHK",n,s,repr(t),"|",repr(R[n,s,"base"][:45]),"|",repr(R[n,s,"v2b"][:45]))
json.dump({f"{n}_{s}_{a}":v for (n,s,a),v in R.items()},open(O+"/eval_vocab.json","w"))
