import os
import sys
import time
import types
import tempfile
import importlib.util
import torch
import safetensors.torch

# Allow running both inside ComfyUI and in a standalone PyTorch environment without ComfyUI installed
COMFY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if (
    not os.environ.get("HADES_FORCE_STANDALONE_STUBS")
    and os.path.isdir(os.path.join(COMFY_ROOT, "comfy"))
    and COMFY_ROOT not in sys.path
):
    sys.path.insert(0, COMFY_ROOT)


def _install_standalone_comfy_stubs():
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.models_dir = tempfile.gettempdir()
    folder_paths.get_filename_list = lambda _: ["None"]
    folder_paths.get_folder_paths = lambda _: [tempfile.gettempdir()]
    folder_paths.get_full_path_or_raise = lambda _, name: name
    folder_paths.get_output_directory = lambda: tempfile.gettempdir()
    sys.modules["folder_paths"] = folder_paths

    comfy = types.ModuleType("comfy")
    comfy.sd = types.ModuleType("comfy.sd")
    comfy.sd.load_lora_for_models = lambda m, c, sd, sm, sc: (m, c)
    comfy.sd.CLIPType = types.SimpleNamespace(QWEN_IMAGE=18, STABLE_DIFFUSION=1)
    comfy.sd.load_diffusion_model_state_dict = lambda sd, model_options=None, metadata=None: None
    comfy.sd.load_diffusion_model = lambda path, model_options=None: None
    comfy.sd.load_text_encoder_state_dicts = lambda sds, **kw: None
    comfy.sd.load_clip_model_patcher = lambda *a, **kw: None

    comfy.utils = types.ModuleType("comfy.utils")
    comfy.utils.PROGRESS_BAR_ENABLED = False
    comfy.utils.load_torch_file = lambda p, safe_load=True, return_metadata=False: (
        (safetensors.torch.load_file(p), {}) if return_metadata else safetensors.torch.load_file(p)
    )
    comfy.utils.save_torch_file = lambda sd, p, metadata=None: safetensors.torch.save_file(sd, p, metadata=metadata)
    comfy.utils.common_upscale = lambda samples, w, h, method, crop: torch.nn.functional.interpolate(
        samples.float(), size=(h, w), mode="bilinear", align_corners=False
    ).to(samples.dtype)

    comfy.utils.string_to_seed = lambda data: sum(map(ord, data)) + 1
    comfy.float = types.ModuleType("comfy.float")
    comfy.float.stochastic_rounding = lambda value, dtype, seed=0: value.to(dtype)

    comfy.lora = types.ModuleType("comfy.lora")
    comfy.lora.calculate_weight = lambda patches, w, k: w
    comfy.lora.model_lora_keys_unet = lambda model, key_map=None: key_map or {}
    comfy.lora.model_lora_keys_clip = lambda model, key_map=None: key_map or {}
    comfy.lora.load_lora = lambda sd, key_map: sd

    comfy.model_management = types.ModuleType("comfy.model_management")
    comfy.model_management.get_torch_device = lambda: torch.device("cpu")
    comfy.model_management.intermediate_device = lambda: torch.device("cpu")
    comfy.model_management.get_free_memory = lambda dev=None: 8 * (1024 ** 3)
    comfy.model_management.load_models_gpu = lambda models, **kw: None
    comfy.model_management.cast_to_device = lambda t, device, dtype, copy=False: t.to(device=device, dtype=dtype, copy=copy)

    comfy.patcher_extension = types.ModuleType("comfy.patcher_extension")
    comfy.patcher_extension.WrappersMP = types.SimpleNamespace(APPLY_MODEL="apply_model")

    comfy.weight_adapter = types.ModuleType("comfy.weight_adapter")
    comfy.weight_adapter.WeightAdapterBase = type("WeightAdapterBase", (), {})

    comfy.model_patcher = types.ModuleType("comfy.model_patcher")

    class _StubLazyCastingParamPiece(torch.nn.Parameter):
        pass

    comfy.model_patcher.LazyCastingParamPiece = _StubLazyCastingParamPiece

    comfy.quant_ops = types.ModuleType("comfy.quant_ops")
    comfy.quant_ops.QuantizedTensor = type("QuantizedTensor", (), {})

    comfy.sample = types.ModuleType("comfy.sample")
    comfy.sample.fix_empty_latent_channels = lambda model, lat, *a: lat
    comfy.sample.prepare_noise = lambda lat, seed, batch_inds=None: torch.zeros_like(lat)
    comfy.sample.sample = lambda model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, **kw: latent_image

    comfy.samplers = types.ModuleType("comfy.samplers")
    comfy.samplers.SAMPLER_NAMES = ["er_sde", "euler", "euler_ancestral", "dpmpp_2m_sde_gpu", "dpmpp_2m", "uni_pc"]
    comfy.samplers.SCHEDULER_NAMES = ["normal", "beta", "simple", "sgm_uniform", "karras", "exponential", "ddim_uniform"]
    comfy.samplers.KSampler = type("KSampler", (), {"DISCARD_PENULTIMATE_SIGMA_SAMPLERS": {"dpm_2", "dpm_2_ancestral", "uni_pc", "uni_pc_bh2"}})

    comfy.model_sampling = types.ModuleType("comfy.model_sampling")

    class _StubCONST:
        pass

    class _StubModelSamplingDiscreteFlow:
        def __init__(self, cfg=None):
            self.shift = 3.0
            self.multiplier = 1.0

        def set_parameters(self, shift=1.0, timesteps=1000, multiplier=1.0):
            self.shift = shift
            self.multiplier = multiplier

        def percent_to_sigma(self, pct):
            if pct <= 0.0:
                return 1.0
            if pct >= 1.0:
                return 0.0
            t = 1.0 - float(pct)
            return (self.shift * t) / (1.0 + (self.shift - 1.0) * t)

    comfy.model_sampling.CONST = _StubCONST
    comfy.model_sampling.ModelSamplingDiscreteFlow = _StubModelSamplingDiscreteFlow

    sys.modules["comfy"] = comfy
    sys.modules["comfy.sd"] = comfy.sd
    sys.modules["comfy.utils"] = comfy.utils
    sys.modules["comfy.float"] = comfy.float
    sys.modules["comfy.lora"] = comfy.lora
    sys.modules["comfy.model_management"] = comfy.model_management
    sys.modules["comfy.model_patcher"] = comfy.model_patcher
    sys.modules["comfy.quant_ops"] = comfy.quant_ops
    sys.modules["comfy.sample"] = comfy.sample
    sys.modules["comfy.samplers"] = comfy.samplers
    sys.modules["comfy.model_sampling"] = comfy.model_sampling
    comfy.cli_args = types.ModuleType("comfy.cli_args")
    comfy.cli_args.args = types.SimpleNamespace(disable_metadata=False)
    sys.modules["comfy.cli_args"] = comfy.cli_args
    sys.modules["comfy.weight_adapter"] = comfy.weight_adapter
    sys.modules["comfy.patcher_extension"] = comfy.patcher_extension

    comfy.sd1_clip = types.ModuleType("comfy.sd1_clip")
    comfy.sd1_clip.escape_important = comfy.sd1_clip.unescape_important = lambda text: text
    comfy.sd1_clip.token_weights = lambda text, weight: [(text, weight)]
    sys.modules["comfy.sd1_clip"] = comfy.sd1_clip
    sys.modules["comfy.text_encoders"] = types.ModuleType("comfy.text_encoders")
    anima = types.ModuleType("comfy.text_encoders.anima")
    anima.T5XXLTokenizer = type("T5XXLTokenizer", (), {"tokenize_with_weights": lambda self, text: [text.split()]})
    sys.modules["comfy.text_encoders.anima"] = anima
    sys.modules["nodes"] = types.ModuleType("nodes")
    sys.modules["nodes"].PreviewImage = None
    sys.modules["comfy_execution"] = types.ModuleType("comfy_execution")
    graph = types.ModuleType("comfy_execution.graph")
    graph.ExecutionBlocker = type("ExecutionBlocker", (), {"__init__": lambda self, message: setattr(self, "message", message)})
    sys.modules["comfy_execution.graph"] = graph

    comfy.lora_convert = types.ModuleType("comfy.lora_convert")
    comfy.lora_convert.convert_lora = lambda sd: sd
    sys.modules["comfy.lora_convert"] = comfy.lora_convert
    latent_preview = types.ModuleType("latent_preview")
    latent_preview.prepare_callback = lambda model, steps, x0_output_dict=None: None
    sys.modules["latent_preview"] = latent_preview


if os.environ.get("HADES_FORCE_STANDALONE_STUBS"):
    _install_standalone_comfy_stubs()
    import folder_paths
    import comfy.lora
    import comfy.sd
    import comfy.utils
    import comfy.model_management
    import comfy.sample
    import comfy.samplers
    import comfy.model_sampling
else:
    try:
        import folder_paths
        import comfy.lora
        import comfy.sd
        import comfy.utils
        import comfy.model_management
        import comfy.sample
        import comfy.samplers
        import comfy.model_sampling
    except ImportError:
        _install_standalone_comfy_stubs()
        import folder_paths
        import comfy.lora
        import comfy.sd
        import comfy.utils
        import comfy.model_management
        import comfy.sample
        import comfy.samplers
        import comfy.model_sampling

# Latent previews need a real model's load_device / latent_format; the dummy patchers have neither
import latent_preview
latent_preview.prepare_callback = lambda model, steps, x0_output_dict=None: None

if not hasattr(folder_paths, "get_output_directory"):
    folder_paths.get_output_directory = lambda: tempfile.gettempdir()
if not hasattr(folder_paths, "get_save_image_path"):
    folder_paths.get_save_image_path = lambda prefix, output_dir: (output_dir, os.path.basename(prefix), 1, "", os.path.basename(prefix))
if not hasattr(comfy.utils, "save_torch_file"):
    comfy.utils.save_torch_file = lambda sd, p, metadata=None: safetensors.torch.save_file(sd, p, metadata=metadata)

PKG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INIT_PATH = os.path.join(PKG_DIR, "__init__.py")
spec = importlib.util.spec_from_file_location(
    "hades_anima_suite", INIT_PATH, submodule_search_locations=[PKG_DIR]
)
hades = importlib.util.module_from_spec(spec)
sys.modules["hades_anima_suite"] = hades
spec.loader.exec_module(hades)


class DummyInnerModel:
    def __init__(self, sd):
        self._sd = sd

    def state_dict(self):
        return self._sd


class DummyModelSampling:
    def __init__(self, shift=3.0, multiplier=1.0):
        self.shift = shift
        self.multiplier = multiplier
        self.sigmas = torch.linspace(10.0, 0.0, 100)
        self._buffers = {"sigmas": self.sigmas}

    def set_parameters(self, shift=1.0, timesteps=1000, multiplier=1.0):
        self.shift = shift
        self.multiplier = multiplier

    def percent_to_sigma(self, pct):
        u = 1.0 - float(pct)
        return float(self.shift * u / (1.0 + (self.shift - 1.0) * u))


class DummyModelPatcher:
    def __init__(self, sd, image_model="anima"):
        inner = DummyInnerModel({k: v.clone() for k, v in sd.items()})
        inner.model_config = types.SimpleNamespace(unet_config={"image_model": image_model})
        inner.diffusion_model = inner
        self.model = inner
        self.patches = {}
        self.backup = {}
        self.object_patches = {}
        self.wrappers = {}
        self.model_keys = set(sd.keys())
        self.model_options = {"transformer_options": {}}

    def clone(self):
        c = DummyModelPatcher(self.model.state_dict())
        # Preserve the Anima topology gate (real ComfyUI ModelPatcher clones keep model_config)
        if hasattr(self.model, "model_config"):
            c.model.model_config = self.model.model_config
        c.patches = {k: list(v) for k, v in self.patches.items()}
        c.backup = dict(self.backup)
        c.object_patches = dict(self.object_patches)
        c.wrappers = {t: {k: list(v) for k, v in w.items()} for t, w in self.wrappers.items()}
        c.model_options = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in self.model_options.items()}
        return c

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)

    def run_apply_model_wrappers(self, sigma, transformer_options):
        """Emulates BaseModel.apply_model running the APPLY_MODEL wrappers; returns the transformer_options they pass on."""
        seen = {}
        executor = types.SimpleNamespace(class_obj=types.SimpleNamespace(model_sampling=self.get_model_object("model_sampling")))
        executor.__call__ = None
        for wrapper in self.wrappers.get("apply_model", {}).get("hades_nag", []):
            class _Exec:
                class_obj = executor.class_obj

                def __call__(self, x, t, c_concat, c_crossattn, control, to, **kw):
                    seen.update(to)
            wrapper(_Exec(), None, torch.tensor([float(sigma)]), None, None, None, transformer_options)
        return seen

    def get_model_object(self, name):
        if name in self.object_patches:
            return self.object_patches[name]
        if name == "model_sampling":
            return DummyModelSampling()
        if name == "latent_format":
            return types.SimpleNamespace(
                latent_channels=16, spacial_downscale_ratio=8, temporal_downscale_ratio=1, latent_dimensions=2,
                fix_empty_latent=lambda lat: lat,
            )
        return None

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        for k, v in patches.items():
            self.patches.setdefault(k, []).append((strength_patch, v, strength_model, None, None))
        return list(patches)


    def get_key_patches(self, filter_prefix=None):
        # Mirrors ComfyUI: [(stored weight, convert_func)] + the key's patches. Dummy state dicts may omit "diffusion_model."
        out = {}
        for k, v in self.model.state_dict().items():
            pk = k if filter_prefix is None or k.startswith(filter_prefix) else filter_prefix + k
            v = self.backup[pk].weight if pk in self.backup else v
            out[pk] = [(v, lambda a, **kw: a)] + self.patches.get(pk, [])
        return out

    def set_model_patch(self, patch, name):
        to = self.model_options["transformer_options"]
        to.setdefault("patches", {})
        to["patches"][name] = to["patches"].get(name, []) + [patch]

    def set_model_attn1_patch(self, patch):
        self.set_model_patch(patch, "attn1_patch")

    def set_model_attn2_patch(self, patch):
        self.set_model_patch(patch, "attn2_patch")

    def model_state_dict_for_saving(self, model=None, prefix=""):
        # Mirrors ComfyUI: keys are relative to the diffusion model, values come back with patches baked in.
        out = {}
        for k, v in self.model.state_dict().items():
            if k.startswith(prefix):
                patches = self.patches.get(k, [])
                out[k[len(prefix):]] = self.calculate_weight(patches, v, k) if patches else v
        return out

    def calculate_weight(self, patches, weight, key):
        out = weight.clone()
        for strength, v, strength_model, offset, function in patches:
            if isinstance(v, comfy.weight_adapter.WeightAdapterBase):
                out = v.calculate_weight(out, key, strength, strength_model, offset, function)
            elif isinstance(v, tuple) and len(v) == 2 and v[0] == "diff":
                out += strength * v[1][0].to(out.device, out.dtype)
            elif isinstance(v, tuple) and len(v) == 2 and v[0] == "set":
                out.copy_(v[1][0].to(out.device, out.dtype))
        return out


class DummyCLIP:
    def __init__(self, sd):
        self.patcher = DummyModelPatcher(sd)
        self.cond_stage_model = self.patcher.model
        self.last_tokens = None

    def clone(self):
        c = DummyCLIP(self.patcher.model.state_dict())
        c.patcher = self.patcher.clone()
        return c

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        self.patcher.add_patches(patches, strength_patch, strength_model)

    def tokenize(self, text):
        return {
            "qwen3_06b": [[(101, 1.0, 0), (102, 1.0, 1)]],
            "t5xxl": [[(201, 1.0, 0), (202, 1.5, 1)]],
        }

    def encode_from_tokens_scheduled(self, tokens):
        self.last_tokens = tokens
        return [[torch.zeros(1, 4, 16), {"pooled_output": torch.zeros(1, 16), "tokens": tokens}]]


class DummyVAE:
    def __init__(self, latent_channels=16, noisy_corner=False):
        self.latent_channels = latent_channels
        self.noisy_corner = noisy_corner
        self.last_decode_method = None
        self.device = torch.device("cpu")
        self.vae_dtype = torch.float32

    def memory_used_decode(self, shape, dtype):
        return 0.0

    def spacial_compression_decode(self):
        return 8

    def temporal_compression_decode(self):
        return 4

    def _make_img(self, z):
        b = z.shape[0]
        h = z.shape[-2] * 8
        w = z.shape[-1] * 8
        img = torch.full((b, h, w, 3), 0.5, dtype=torch.float32)
        if self.noisy_corner and h >= 32 and w >= 32:
            torch.manual_seed(42)
            img[:, h - 12 : h, w - 12 : w, :] = torch.randint(0, 2, (b, 12, 12, 3)).float()
        return img

    def decode(self, z):
        self.last_decode_method = "direct"
        return self._make_img(z)

    def decode_tiled(self, z, **kwargs):
        self.last_decode_method = "tiled"
        return self._make_img(z)

    def encode(self, img):
        b, h, w, _ = img.shape
        return torch.randn(b, self.latent_channels, h // 8, w // 8, dtype=torch.float32)


class DummyWan3DVAE(DummyVAE):
    """Exact mock of ComfyUI's Wan 2.1 VAE (latent_dim=3, not_video=False, 5D decode output [B, T, H, W, 3])."""

    def __init__(self, latent_channels=16, noisy_corner=False):
        super().__init__(latent_channels=latent_channels, noisy_corner=noisy_corner)
        self.latent_dim = 3
        self.not_video = False

    def _make_5d_img(self, z):
        if z.ndim != 5:
            raise IndexError(f"Wan 2.1 VAE expects 5D [B, C, T, H, W] latent, got {z.shape}")
        b, _, t, h_lat, w_lat = z.shape
        h, w = h_lat * 8, w_lat * 8
        img = torch.full((b, t, h, w, 3), 0.5, dtype=torch.float32)
        if self.noisy_corner and h >= 32 and w >= 32:
            torch.manual_seed(42)
            img[:, :, h - 12 : h, w - 12 : w, :] = torch.randint(0, 2, (b, t, 12, 12, 3)).float()
        return img

    def decode(self, z):
        self.last_decode_method = "direct"
        return self._make_5d_img(z)

    def decode_tiled(self, z, **kwargs):
        self.last_decode_method = "tiled"
        return self._make_5d_img(z)

    def encode(self, img):
        # Mimics comfy/sd.py line 1416: when latent_dim == 3 and not_video == False, 4D [B, H, W, 3]
        # treats B as video frames T of a single batch item (B_out=1, T_out=1 + (B-1)//4)!
        if img.ndim == 4:
            f, h, w, _ = img.shape
            t_out = 1 + max(0, f - 1) // 4
            return torch.randn(1, self.latent_channels, t_out, h // 8, w // 8, dtype=torch.float32)
        b, t, h, w, _ = img.shape
        return torch.randn(b, self.latent_channels, t, h // 8, w // 8, dtype=torch.float32)


class FakeLoRAAdapter:
    def __init__(self, up, down, alpha):
        self.weights = (up, down, alpha, None, None, None)


def test_1_dynamic_topology_and_diffusers_keys():
    # 1. Standard 28-block keys
    assert hades.get_anima_block_idx("diffusion_model.blocks.0.attn.qkv.weight") == 0
    assert hades.get_anima_block_idx("diffusion_model.blocks.27.mlp.fc2.weight") == 27
    assert hades.get_anima_block_idx("diffusion_model.llm_adapter.blocks.5.cross_attn.weight") == 33

    # 2. Kohya underscore keys
    assert hades.get_anima_block_idx("lora_unet_blocks_14_attn_qkv") == 14
    assert hades.get_anima_block_idx("lora_unet_llm_adapter_blocks_3_proj") == 31

    # 3. Diffusers transformer_blocks.* and text_conditioner.* keys
    assert hades.get_anima_block_idx("transformer_blocks.0.attn1.to_q.lora_A.weight") == 0
    assert hades.get_anima_block_idx("lora_transformer_blocks_21_ff_net_0_proj") == 21
    assert hades.get_anima_block_idx("text_conditioner.blocks.4.cross_attn.to_q") == 32

    # 4. 40-block (2.9B) and 52-block (3.8B) Anima variant detection and slider bands
    keys_40 = [f"diffusion_model.blocks.{i}.weight" for i in range(40)] + [
        f"diffusion_model.llm_adapter.blocks.{j}.weight" for j in range(6)
    ]
    assert hades.detect_anima_topology(keys_40) == (40, 6)
    assert hades.get_anima_block_idx("diffusion_model.blocks.39.weight", n_dit=40, n_adapter=6) == 27

    keys_52 = [f"diffusion_model.blocks.{i}.weight" for i in range(52)] + [
        f"diffusion_model.llm_adapter.blocks.{j}.weight" for j in range(6)
    ]
    assert hades.detect_anima_topology(keys_52) == (52, 6)
    assert hades.get_anima_block_idx("diffusion_model.blocks.51.weight", n_dit=52, n_adapter=6) == 27

    # 4b. Sparse partial LoRA topology snapping (e.g. partial 40L LoRA touching only block 34 -> snaps to 40L)
    sparse_40 = ["diffusion_model.blocks.2.weight", "diffusion_model.blocks.34.weight"]
    assert hades.detect_anima_topology(sparse_40) == (40, 6)
    sparse_52 = ["diffusion_model.blocks.5.weight", "diffusion_model.blocks.46.weight"]
    assert hades.detect_anima_topology(sparse_52) == (52, 6)

    # 4c. Non-block llm_adapter tensors (embed, in_proj, out_proj, norm) map to adapter bands 28 / 33 (never None!)
    assert hades.get_anima_block_idx("llm_adapter.embed.weight") == 28
    assert hades.get_anima_block_idx("llm_adapter.in_proj.weight") == 28
    assert hades.get_anima_block_idx("llm_adapter.out_proj.weight") == 33
    assert hades.get_anima_block_idx("llm_adapter.norm.weight") == 33
    assert hades.get_anima_block_idx("diffusion_model.llm_adapter.out_proj.weight") == 33

    # 4d. All 17 nodes share the unified "HaDeS/Anima ..." root category
    for node_name, node_cls in hades.NODE_CLASS_MAPPINGS.items():
        cat = getattr(node_cls, "CATEGORY", "")
        assert cat.startswith("HaDeS/Anima "), f"Node {node_name} has non-unified category: {cat}"

    # 5. Non-block Kohya / Diffusers / LyCORIS canonicalization
    assert (
        hades.canonicalize_anima_lora_key("lora_unet_final_layer_linear.lora_up.weight")
        == "diffusion_model.final_layer.linear.lora_up.weight"
    )
    assert (
        hades.canonicalize_anima_lora_key("lora_unet_t_embedder_1_linear_1.lora_down.weight")
        == "diffusion_model.t_embedder.1.linear_1.lora_down.weight"
    )
    assert (
        hades.canonicalize_anima_lora_key("base_model.model.transformer_blocks.3.attn2.to_v.lora_A.weight")
        == "diffusion_model.blocks.3.cross_attn.v_proj.lora_down.weight"
    )
    print("[OK] Test 1: Dynamic topology (28/40/52 blocks) + Kohya, Diffusers & non-block regex verified")


def test_2_qr_svd_accuracy_and_speed():
    merger = hades.HaDeSAnimaStandaloneLoraMerger()
    torch.manual_seed(42)
    m, n, r = 512, 1024, 16
    up_a = torch.randn(m, r)
    down_a = torch.randn(r, n)
    up_b = torch.randn(m, r)
    down_b = torch.randn(r, n)

    t0 = time.perf_counter()
    lora_up, lora_down, _ = merger._qr_svd_factor_merge(
        up_a, down_a, 0.7, up_b, down_b, 0.8, target_rank=32, device=torch.device("cpu")
    )
    qr_elapsed = time.perf_counter() - t0

    exact_delta = (0.7 * (up_a @ down_a)) + (0.8 * (up_b @ down_b))
    reconstructed = lora_up @ lora_down
    rel_err = (torch.norm(exact_delta - reconstructed) / torch.norm(exact_delta)).item()
    assert rel_err < 1e-5, f"QR-SVD reconstruction relative error too high: {rel_err}"
    print(f"[OK] Test 2: QR-SVD exact reconstruction verified (rel_err={rel_err:.2e}, time={qr_elapsed*1000:.1f}ms)")


def test_3_reactive_predictive_model_merger_and_llm_adapter_lock():
    torch.manual_seed(7)
    base_sd = {}
    sd1 = {}
    sd2 = {}
    for b in range(28):
        k = f"blocks.{b}.mlp.weight"
        w0 = torch.randn(32, 32)
        base_sd[k] = w0
        noise_scale = 0.01 if b < 15 else 0.08
        sd1[k] = w0 + torch.randn(32, 32) * 0.01
        sd2[k] = w0 + torch.randn(32, 32) * noise_scale
    for ab in range(6):
        ak = f"llm_adapter.blocks.{ab}.self_attn.q_proj.weight"
        w_ad = torch.randn(32, 32)
        base_sd[ak] = w_ad
        sd1[ak] = w_ad.clone()
        sd2[ak] = w_ad + torch.randn(32, 32) * 0.2
    for non_blk_ad in ("llm_adapter.embed.weight", "llm_adapter.in_proj.weight", "llm_adapter.out_proj.weight", "llm_adapter.norm.weight"):
        w_nb = torch.randn(32, 32)
        base_sd[non_blk_ad] = w_nb
        sd1[non_blk_ad] = w_nb.clone()
        sd2[non_blk_ad] = w_nb + torch.randn(32, 32) * 0.5

    m_base = DummyModelPatcher(base_sd)
    m1 = DummyModelPatcher(sd1)
    m2 = DummyModelPatcher(sd2)

    pred = hades.HaDeSAnimaPredictiveModelMerger()
    out_m, info = pred.predictive_merge(
        m1, m2, "Interference Guard (Anti-Burn / Artifact Shield)", 0.5, 1.5, protect_llm_adapter=True
    )
    vec_line = info.split("--- VECTORS OVERRIDE (34 BLOCKS) ---")[1].split("\n")[1].strip()
    ratios = [float(x) for x in vec_line.split(",")]
    assert sum(ratios[:10]) / 10 > sum(ratios[20:28]) / 8
    # Verify llm_adapter blocks 28..33 AND non-block adapter tensors (embed/in_proj/out_proj/norm) are locked at 0.0
    assert all(r == 0.0 for r in ratios[28:]), f"Expected llm_adapter blocks 28..33 to be 0.0, got {ratios[28:]}"
    for k_patch in out_m.patches.keys():
        assert "llm_adapter" not in k_patch, f"Non-block llm_adapter key '{k_patch}' leaked into patches despite protect_llm_adapter=True!"

    # Verify identical tensors produce 0 redundant patches in RAM
    m_same1 = DummyModelPatcher(sd1)
    m_same2 = DummyModelPatcher(sd1)
    _, merged_same, _ = hades.apply_model_block_merge(m_same1, m_same2, [0.5] * 34, 0.5)
    assert merged_same == 0, f"Expected 0 patches for identical model weights, got {merged_same}"

    # Lazy merge: the patch references model2's stored tensor (no merged copy in RAM) and bakes to w1 + (w2 - w1) * r
    k_mlp = "blocks.3.mlp.weight"
    m_lazy, n_lazy, _ = hades.apply_model_block_merge(DummyModelPatcher(sd1), m2, [0.3] * 34, 0.3)
    assert n_lazy > 0
    adapter = m_lazy.patches["diffusion_model." + k_mlp][0][1]
    assert isinstance(adapter, hades.AnimaMergeAdapter)
    assert adapter.weights[1][0][0] is m2.model.state_dict()[k_mlp], "merge patch must reference model2's tensor, not a copy"
    w1, w2 = sd1[k_mlp].float(), sd2[k_mlp].float()
    baked = m_lazy.calculate_weight(m_lazy.patches["diffusion_model." + k_mlp], sd1[k_mlp], k_mlp)
    assert torch.equal(baked, (w1 + (w2 - w1) * 0.3).to(sd1[k_mlp].dtype)), "lazy merge must match the baked formula"

    # Task Vectors test
    _, info_tv = pred.predictive_merge(
        m1, m2, "Style Transfer (Keep A identity, B style)", 0.5, 1.2, base_model=m_base
    )
    assert "Task Vectors (vs base_model)" in info_tv
    print("[OK] Test 3: Predictive Merger + llm_adapter Bridge Lock (0.0) + Zero-RAM identical tensor skip verified")


def test_4_subspace_multi_lora_per_secondary_slot():
    torch.manual_seed(99)
    sd = {
        "diffusion_model.blocks.2.attn.weight": torch.ones(32, 32),
        "diffusion_model.blocks.22.mlp.weight": torch.ones(32, 32),
    }
    clip_sd = {"qwen.model.layers.0.self_attn.weight": torch.ones(32, 32)}
    m = DummyModelPatcher(sd)
    c = DummyCLIP(clip_sd)

    loader = hades.HaDeSAnimaPredictiveMultiLoraLoader()

    u_pri = torch.randn(32, 4)
    d_pri = torch.randn(4, 32)
    q_u, _ = torch.linalg.qr(torch.randn(32, 8), mode="reduced")
    q_d, _ = torch.linalg.qr(torch.randn(32, 8), mode="reduced")
    u_pri_orth = q_u[:, :4]
    d_pri_orth = q_d[:, :4].T
    u_s3_orth = q_u[:, 4:8]
    d_s3_orth = q_d[:, 4:8].T

    fake_loras = {
        "char_pri.safetensors": {
            "diffusion_model.blocks.2.attn.weight": FakeLoRAAdapter(u_pri_orth, d_pri_orth, 4.0),
            "diffusion_model.blocks.22.mlp.weight": FakeLoRAAdapter(u_pri, d_pri, 4.0),
        },
        "col_s2.safetensors": {
            "diffusion_model.blocks.2.attn.weight": FakeLoRAAdapter(u_pri_orth * 1.5, d_pri_orth, 4.0),
            "diffusion_model.blocks.22.mlp.weight": FakeLoRAAdapter(u_pri, d_pri, 4.0),
        },
        "orth_s3.safetensors": {
            "diffusion_model.blocks.2.attn.weight": FakeLoRAAdapter(u_s3_orth, d_s3_orth, 4.0),
            "diffusion_model.blocks.22.mlp.weight": FakeLoRAAdapter(u_s3_orth, d_s3_orth, 4.0),
        },
    }
    orig_loader = hades.load_anima_lora_patches
    hades.load_anima_lora_patches = lambda name, model, clip, protect_llm_adapter=True: (fake_loras[name], "")

    _, _, info = loader.apply_predictive_multi_lora(
        m, c, True, "Anti-Overcook (Damped Safe Blend)", 1.5,
        "char_pri.safetensors", True, 1.0,
        "col_s2.safetensors", True, 1.0,
        "orth_s3.safetensors", True, 1.0,
        "None", False, 1.0,
    )
    hades.load_anima_lora_patches = orig_loader
    s2_vec = [float(x) for x in info.split("SECONDARY SLOT S2")[1].split("\n")[1].split(",")]
    s3_vec = [float(x) for x in info.split("SECONDARY SLOT S3")[1].split("\n")[1].split(",")]
    assert s2_vec[2] < s3_vec[2]
    assert all(x == 0.0 for x in s2_vec[28:])
    print("[OK] Test 4: Subspace Multi-LoRA per-slot curves + Bridge protection verified")


def test_5_cross_format_diffusers_kohya_lora_svd_merge():
    with tempfile.TemporaryDirectory() as tmpdir:
        merger = hades.HaDeSAnimaStandaloneLoraMerger()
        merger.output_dir = tmpdir

        lora_a_path = os.path.join(tmpdir, "kohya_donor.safetensors")
        lora_b_path = os.path.join(tmpdir, "diffusers_donor.safetensors")

        # Donor A uses Kohya format; Donor B uses Diffusers transformer_blocks format + dirty text_conditioner key
        sd_a = {
            "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight": torch.randn(32, 8, dtype=torch.float16),
            "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight": torch.randn(8, 32, dtype=torch.float16),
            "lora_unet_blocks_0_self_attn_q_proj.alpha": torch.tensor(8.0, dtype=torch.float16),
            "lora_unet_blocks_0_attn1_norm_q.lora_up.weight": torch.randn(8, 4, dtype=torch.float16),
            "lora_unet_blocks_0_attn1_norm_q.lora_down.weight": torch.randn(4, 8, dtype=torch.float16),
        }
        sd_b = {
            "transformer.transformer_blocks.0.attn1.to_q.lora_B.weight": torch.randn(32, 8, dtype=torch.float16),
            "transformer.transformer_blocks.0.attn1.to_q.lora_A.weight": torch.randn(8, 32, dtype=torch.float16),
            "transformer.transformer_blocks.0.attn1.norm_q.lora_B.weight": torch.randn(8, 4, dtype=torch.float16),
            "transformer.transformer_blocks.0.attn1.norm_q.lora_A.weight": torch.randn(4, 8, dtype=torch.float16),
            "transformer.transformer_blocks.0.attn2.norm_k.lora_B.weight": torch.randn(8, 4, dtype=torch.float16),
            "transformer.transformer_blocks.0.attn2.norm_k.lora_A.weight": torch.randn(4, 8, dtype=torch.float16),
            "transformer.text_conditioner.blocks.0.attn1.to_q.lora_B.weight": torch.randn(32, 4, dtype=torch.float16),
            "transformer.text_conditioner.blocks.0.attn1.to_q.lora_A.weight": torch.randn(4, 32, dtype=torch.float16),
            # DoRA layer on block 1 must be excluded as a whole (never partially merged without its dora_scale)
            "transformer.transformer_blocks.1.attn1.to_q.dora_scale": torch.ones(32, 1, dtype=torch.float16),
            "transformer.transformer_blocks.1.attn1.to_q.lora_B.weight": torch.randn(32, 4, dtype=torch.float16),
            "transformer.transformer_blocks.1.attn1.to_q.lora_A.weight": torch.randn(4, 32, dtype=torch.float16),
        }
        safetensors.torch.save_file(sd_a, lora_a_path)
        safetensors.torch.save_file(sd_b, lora_b_path)

        orig_get_full_path = folder_paths.get_full_path_or_raise
        folder_paths.get_full_path_or_raise = lambda folder, name: os.path.join(tmpdir, name)
        try:
            saved_path, info = merger.merge_and_save(
                "kohya_donor.safetensors", "diffusers_donor.safetensors",
                "Character + Style Fusion (A identity, B style)", 0.5, 1.0, 16, "kohya_donor",
                merge_mode="Additive (A + B, Multi-LoRA match)", protect_llm_adapter=True, overwrite_existing=False,
                topology_override="Anima 2.9B (40 DiT + 6 Adapter)"
            )
            assert os.path.basename(saved_path) == "kohya_donor_001.safetensors"
            assert "Layers QR-SVD Merged: 2" in info, f"Expected Kohya + Diffusers q_proj & norm_q layers to collide and merge via QR-SVD! Info:\n{info}"
            assert "Adapter Stripped: 2" in info
            assert "Warning: Skipped" in info
            merged_sd = safetensors.torch.load_file(saved_path)
            assert "diffusion_model.blocks.0.self_attn.q_proj.lora_up.weight" in merged_sd
            assert "diffusion_model.blocks.0.self_attn.q_norm.lora_up.weight" in merged_sd
            assert "diffusion_model.blocks.0.cross_attn.k_norm.lora_up.weight" in merged_sd
            assert "diffusion_model.blocks.1.self_attn.q_proj.lora_up.weight" not in merged_sd, (
                "DoRA layer should be completely excluded rather than merged without its dora_scale!"
            )
            assert not any("llm_adapter" in k for k in merged_sd.keys())
            print("[OK] Test 5: Cross-format Diffusers + Kohya QR-SVD LoRA merge, DoRA prefix guard & dirty llm_adapter stripping verified")
        finally:
            folder_paths.get_full_path_or_raise = orig_get_full_path


def test_6_clip_proportional_36_layer_depth():
    sd1 = {"embed_tokens.weight": torch.zeros(16, 16), "model.norm.weight": torch.zeros(16)}
    sd2 = {"embed_tokens.weight": torch.ones(16, 16), "model.norm.weight": torch.ones(16)}
    for i in range(36):
        sd1[f"model.layers.{i}.mlp.weight"] = torch.zeros(16, 16)
        sd2[f"model.layers.{i}.mlp.weight"] = torch.ones(16, 16)
    c1 = DummyCLIP(sd1)
    c2 = DummyCLIP(sd2)
    clip_merger = hades.HaDeSAnimaCLIPBlockMerger()
    _, info = clip_merger.merge_clips(c1, c2, 0.5, 0.2, 0.3, 0.6, 0.9, 0.4)
    assert "Depth: 36L" in info
    print(f"[OK] Test 6: CLIP Block Merger proportional 36-layer depth verified ({info})")


def test_7_prompt_studio_and_aesthetic_slop_guard():
    studio = hades.HaDeSAnimaPromptStudio()
    clip = DummyCLIP({})
    raw_pos = (
        "score_9, score_8_up, masterpiece, best quality, 1girl, hatsune_miku_(vocaloid), "
        "Blue_Hair, ^_^, safe_for_work, (cyan_eyes, score_7_up, Long_Hair:1.4), "
        "Digital artwork of Fern from Sousou no Frieren standing under a golden sky."
    )
    pos_cond, neg_cond, fmt_pos, fmt_neg, info = studio.process_prompt(
        "Anima Aesthetic (Strip score_* & Slop Guard)",
        "Flat Vector / Graphic (Non-Anime Dataset Header)",
        True,
        1.5,
        "widget_char_ignored",
        "@widget_artist_ignored",
        raw_pos,
        "worst_quality, low_quality, score_1, score_2, score_3, artist_name",
        clip=clip,
        character="fern, frieren, sousou no frieren",
        artist="(@yalmyu:1.0), by zocehuy, (@zomzomzomsauce:1.2)",
    )
    assert "ignored" not in fmt_pos, f"Linked artist / character sockets must replace the inline widgets, got: {fmt_pos}"
    # Unlinked sockets (None) fall back to the widgets; a linked but empty socket still replaces its widget
    _, _, fmt_w, _, _ = studio.process_prompt("Anima Base 2B (Keep Quality Tags)", "Standard Anime / Illustration", True, 1.0,
                                              "frieren", "@zocehuy", "1girl", "", character="")
    assert "frieren" not in fmt_w and "@zocehuy" in fmt_w, fmt_w
    # Only score_*_up keeps its underscores; ordinary *_up tags are converted like any other tag
    up_tags = hades.format_anima_prompt_text("arms_up, looking_up, score_8_up", "Anima Base 2B (Keep Quality Tags)", "Standard Anime / Illustration")[0]
    assert "arms up" in up_tags and "looking up" in up_tags and "score_8_up" in up_tags, up_tags
    assert "score_9" not in fmt_pos and "score_7_up" not in fmt_pos and "masterpiece" not in fmt_pos
    assert "score_1" not in fmt_neg and "worst quality" in fmt_neg, f"Expected score_* stripped from Aesthetic negative prompt, got: {fmt_neg}"
    assert r"hatsune miku \(vocaloid\)" in fmt_pos, f"Expected unescaped Booru parens to be escaped, got: {fmt_pos}"

    # Verify canonical header: L1 = single dataset trigger (ye-pop); body is last line (no title -> 2 lines)
    lines = fmt_pos.split("\n")
    assert lines[0] == "ye-pop", f"Expected canonical header trigger 'ye-pop' on Line 1, got: {lines[:2]}"
    assert "deviantart" not in lines[0], "Canonical header must carry a single trigger, not Dual Legacy"
    body = lines[-1]

    # Verify Canonical Order in the body line:
    # [Quality/Safety: safe_for_work] -> [Subject: 1girl] -> [Characters: fern, frieren, sousou no frieren, hatsune miku...]
    # -> [Artists: @yalmyu, @zocehuy, @zomzomzomsauce] -> [General Tags] -> [Natural Language]
    assert "@zocehuy" in body and "(@zomzomzomsauce:1.2)" in body and "(@yalmyu:1.0)" in body
    assert "@by" not in body, "Leading 'by ' must be stripped from artist entries"
    assert "fern, frieren, sousou no frieren" in body

    # Verify Natural Language capitalization preservation
    assert "Digital artwork of Fern from Sousou no Frieren standing under a golden sky." in body, (
        f"Natural language sentence capitalization must be preserved! Got:\n{body}"
    )

    # Verify Anima 2.9B / 3.8B Expanded keeps score_* tags per SKILL.md
    _, _, fmt_pos_29b, fmt_neg_29b, _ = studio.process_prompt(
        "Anima 2.9B / 3.8B Expanded (Keep Quality Tags)",
        "Standard Anime / Illustration",
        True,
        1.0,
        "",
        "",
        "score_9, masterpiece, 1girl",
        "worst_quality, score_1",
        clip=None,
    )
    assert "score_9" in fmt_pos_29b and "masterpiece" in fmt_pos_29b and "score_1" in fmt_neg_29b

    # Verify Anima Aesthetic v1.0b keeps optional quality tags but still strips forbidden score_*
    _, _, fmt_pos_v10b, fmt_neg_v10b, _ = studio.process_prompt(
        "Anima Aesthetic v1.0b (Keep masterpiece, best quality)",
        "Standard Anime / Illustration",
        True,
        1.0,
        "",
        "",
        "score_9, masterpiece, best quality, 1girl",
        "worst_quality, score_1, masterpiece",
        clip=None,
    )
    assert "masterpiece" in fmt_pos_v10b and "best quality" in fmt_pos_v10b, f"v1.0b must keep optional quality tags: {fmt_pos_v10b}"
    assert "score_9" not in fmt_pos_v10b, f"v1.0b must still strip score_*: {fmt_pos_v10b}"
    assert "score_1" not in fmt_neg_v10b and "masterpiece" in fmt_neg_v10b, f"v1.0b negative: score_* stripped, quality kept: {fmt_neg_v10b}"

    assert pos_cond is not None and neg_cond is not None
    # Verify pos_cond token weight scaling: original 1.5 with multiplier 1.5 -> 1.0 + (0.5 * 1.5) = 1.75
    pos_tokens = pos_cond[0][1]["tokens"]["t5xxl"][0]
    assert abs(pos_tokens[1][1] - 1.75) < 1e-5, f"Expected T5 scaled weight 1.75, got {pos_tokens[1][1]}"

    # Error 1 Check: multi-word booru tags must not trick aesthetic guard into treating line as prose
    multi_tag_pos = "masterpiece, standing in the rain, wearing a red dress, holding a big umbrella, 1girl"
    _, _, fmt_multi, _, _ = studio.process_prompt(
        "Anima Aesthetic (Strip score_* & Slop Guard)",
        "Standard Anime / Illustration",
        True,
        1.0,
        "",
        "",
        multi_tag_pos,
        "",
        clip=None,
    )
    assert "masterpiece" not in fmt_multi, f"Aesthetic guard must strip 'masterpiece' even when multi-word tags are present! Got: {fmt_multi}"

    # Error 4 Check: grammatical colon in natural language sentence must not be rejected as tag-weight
    prose_colon_pos = "Abstract, oil painting. Left: white, draped figure. Right: dark backdrop."
    _, _, fmt_colon, _, _ = studio.process_prompt(
        "Anima Aesthetic (Strip score_* & Slop Guard)",
        "Standard Anime / Illustration",
        True,
        1.0,
        "",
        "",
        prose_colon_pos,
        "",
        clip=None,
    )
    assert "Left: white, draped figure. Right: dark backdrop." in fmt_colon, (
        f"Grammatical colon in natural language prose must be preserved! Got: {fmt_colon}"
    )

    # Tags and prose on one line: the prose keeps its commas, its order and its capitals
    prose = "A mechanic sits on the floor of a workshop, repairing a robot. Goggles rest on her forehead, one sleeve rolled up. Tools, cables and half-built robots fill the room."
    base, style = "Anima Base 2B (Keep Quality Tags)", "Standard Anime / Illustration"
    for tags, sep in (("masterpiece, score_7", ", "), ("masterpiece, score_7", ". "), ("masterpiece, score_7, 1girl, red eyes", ", "), ("masterpiece", "\n")):
        for body in (prose, prose[:-1]):
            mixed = hades.format_anima_prompt_text(tags + sep + body, base, style, artist_tag="@zocehuy")[0]
            assert mixed.endswith(", " + body) and mixed.startswith("masterpiece") and "@zocehuy, " in mixed, mixed
    # A weight inside the prose changes nothing else: same order, commas and capitals
    for weighted in (prose.replace("a robot", "a (red robot:2)"), prose.replace("Goggles", "(Goggles:1.5)"), prose.replace("A mechanic", "(A mechanic:2)")):
        assert weighted != prose
        for tags in ("", "masterpiece, 1girl, ", "masterpiece, 1girl\n\n"):
            out = hades.format_anima_prompt_text(tags + weighted, "Anima Base 2B (Keep Quality Tags)", style)[0]
            assert out == tags.replace("\n\n", ", ") + weighted, out
    tag_list = hades.format_anima_prompt_text("(Red_Hair:1.2), 1girl, (masterpiece:1.1), standing in the rain", "Anima Base 2B (Keep Quality Tags)", style)[0]
    assert tag_list == "(masterpiece:1.1), 1girl, (red hair:1.2), standing in the rain", tag_list
    mixed = hades.format_anima_prompt_text("masterpiece, score_7, " + prose, "Anima Aesthetic (Strip score_* & Slop Guard)", style)[0]
    assert mixed == prose, mixed
    # Prose alone is left as written, also with a ratio in it
    for body in (prose, "Vash stands in a desert town, revolver lowered. Behind him, a huge shadow crosses the street, vertical 3:4 format."):
        assert hades.format_anima_prompt_text(body, base, style)[0] == body
    # A poster over several lines keeps the order and the capitals of its texts
    poster = ["A fine art poster of a woman in a garden.", "COLOR PALETTE: ivory, black lacquer, gold.", '"ANIMA" at the top, in large gold letters.', "At the bottom:", '"BY HaDeS"']
    fmt = hades.format_anima_prompt_text("masterpiece, score_7\n" + "\n\n".join(poster), base, style)[0]
    assert fmt == "masterpiece, score_7, " + " ".join(poster), fmt
    fmt = hades.format_anima_prompt_text('neon sign "OPEN", Red_Eyes, 1girl', base, style)[0]
    assert fmt == '1girl, neon sign "OPEN", red eyes', fmt
    fmt = hades.format_anima_prompt_text("A woman sits by a window.\nred_eyes, 1girl", base, style)[0]
    assert fmt == "1girl, red eyes, A woman sits by a window.", fmt
    fmt = hades.format_anima_prompt_text("masterpiece, score_7. 1boy, solo, red_hair", base, style)[0]
    assert fmt == "masterpiece, score_7, 1boy, solo, red hair", fmt
    # Sentences in the negative are kept, in their place
    for neg in ("blurry, text written on the wall in the background, watermark", "a woman with extra fingers on her hands."):
        assert hades.format_anima_prompt_text(neg, base, style, is_negative=True)[0] == neg
    # A tag list stays a tag list, even with a character name or a closing period
    tags_only = hades.format_anima_prompt_text("red_eyes, Kiryu Coco Style, holding a big umbrella, masterpiece, 1girl.", base, style)[0]
    assert tags_only.startswith("masterpiece") and "red eyes" in tags_only, tags_only

    print("[OK] Test 7: Prompt Studio (Canonical Ordering, Multi-Word Slop Scrubbing, NL Grammatical Colons, Character/Artist Sockets, Multi-Artist Weight Syntax, NL Capitalization & T5 Scaling) verified")


def test_8_nag_attention_guidance():
    m = DummyModelPatcher({"blocks.0.weight": torch.ones(8, 8)})
    nag_node = hades.HaDeSAnimaAttentionGuidance()
    m_guided, info = nag_node.apply_nag(
        m, "Turbo / Lightning Negative Enabler", 3.5, 0.45, 2.5, 0.0, 0.70
    )
    assert m_guided.model_options.get("disable_cfg1_optimization") is True
    override_fn = m_guided.model_options["transformer_options"]["optimized_attention_override"]

    def dummy_attn(q, k, v, heads, mask=None, **kwargs):
        return q + v

    # Test ComfyUI's reversed batch order: cond_or_uncond = [1, 0] -> index 0 is uncond, index 1 is cond
    q = torch.ones(2, 16, 64, dtype=torch.float16)
    k = torch.ones(2, 16, 64, dtype=torch.float16)
    v = torch.cat(
        [
            torch.ones(1, 16, 64, dtype=torch.float16) * 0.5,  # uncond at idx 0
            torch.ones(1, 16, 64, dtype=torch.float16) * 2.0,  # cond at idx 1
        ],
        dim=0,
    )

    t_opts = m_guided.run_apply_model_wrappers(0.8, {"cond_or_uncond": [1, 0]})
    assert t_opts["_hades_nag_active"] is True
    base_out = dummy_attn(q, k, v, 8)

    # Self-attention (keys as long as the queries) must never be guided
    out_self = override_fn(dummy_attn, q, q, v, 8, transformer_options=t_opts)
    assert torch.allclose(out_self, dummy_attn(q, q, v, 8))

    # Cross-attention: text keys (8 tokens) against 16 image queries
    k = torch.ones(2, 8, 64, dtype=torch.float16)
    v = torch.cat([torch.ones(1, 8, 64, dtype=torch.float16) * 0.5, torch.ones(1, 8, 64, dtype=torch.float16) * 2.0], dim=0)

    def dummy_attn(q, k, v, heads, mask=None, **kwargs):
        return q + v.mean(dim=1, keepdim=True)

    base_out = dummy_attn(q, k, v, 8)
    out_active = override_fn(dummy_attn, q, k, v, 8, transformer_options=t_opts)
    # Outside the window (wrapper flag off) nothing is guided
    t_off = m_guided.run_apply_model_wrappers(0.05, {"cond_or_uncond": [1, 0]})
    assert t_off["_hades_nag_active"] is False
    assert torch.allclose(override_fn(dummy_attn, q, k, v, 8, transformer_options=t_off), base_out)
    assert out_active.dtype == torch.float16 and out_active.shape == q.shape
    # Uncond branch (index 0) must remain unchanged while cond branch (index 1) is guided
    assert torch.allclose(out_active[0], base_out[0])
    assert not torch.allclose(out_active[1], base_out[1])
    # NAG reference math: positive queries re-attend over the negative keys/values (q_cond + v_uncond here)
    z_pos = base_out[1:].float()
    z_neg = dummy_attn(q[1:], k[:1], v[:1], 8).float()
    z_g = z_pos * 3.5 - z_neg * 2.5
    n_p = z_pos.abs().sum(-1, keepdim=True)
    n_g = z_g.abs().sum(-1, keepdim=True)
    z_n = z_g / n_g * n_p * (n_g / n_p).clamp(max=2.5)
    expected = (0.45 * z_n + 0.55 * z_pos).half()
    assert torch.allclose(out_active[1:], expected, atol=1e-2)

    # Test 4D q, k, v ([B, H, S, D] with skip_reshape=True): without a negative branch there is nothing to guide
    q4 = torch.randn(1, 8, 16, 8, dtype=torch.float16)
    k4 = torch.randn(1, 8, 4, 8, dtype=torch.float16)
    v4 = torch.randn(1, 8, 4, 8, dtype=torch.float16)

    def dummy_attn_4d(q, k, v, heads, mask=None, **kwargs):
        b, h, s, d = q.shape
        return (q + v.mean(dim=2, keepdim=True)).permute(0, 2, 1, 3).reshape(b, s, h * d)

    out_4d = override_fn(
        dummy_attn_4d,
        q4,
        k4,
        v4,
        8,
        skip_reshape=True,
        transformer_options={"_hades_nag_active": True, "cond_or_uncond": [0]},
    )
    assert out_4d.shape == (1, 16, 64) and out_4d.dtype == torch.float16
    assert torch.allclose(out_4d, dummy_attn_4d(q4, k4, v4, 8))

    # When mask is present, must bypass cleanly
    out_masked = override_fn(
        dummy_attn, q, k, v, 8, mask=torch.ones(2, 16, 8), transformer_options=t_opts
    )
    assert torch.allclose(out_masked, dummy_attn(q, k, v, 8))

    # Verify chaining with an existing upstream optimized_attention_override
    m_chain = DummyModelPatcher({"blocks.0.weight": torch.ones(8, 8)})
    upstream_called = {"count": 0}

    def upstream_override(func, *a, **kw):
        upstream_called["count"] += 1
        return func(*a, **kw)

    m_chain.model_options["transformer_options"] = {"optimized_attention_override": upstream_override}
    m_chained, _ = nag_node.apply_nag(m_chain, "Balanced Quality & Anatomy", 2.5, 0.35, 2.5, 0.0, 0.65)
    chained_fn = m_chained.model_options["transformer_options"]["optimized_attention_override"]
    _ = chained_fn(dummy_attn, q, k, v, 8, transformer_options={"_hades_nag_active": True, "cond_or_uncond": [1, 0]})
    # Active NAG calls the upstream attention twice: the full batch, then the positive queries over the negative keys
    assert upstream_called["count"] == 2, "Expected upstream optimized_attention_override to be chained and invoked!"

    # Two NAG nodes in a row: each has its own window, and the second one's negative pass is not split again
    m_two, _ = nag_node.apply_nag(m_chained, "Balanced Quality & Anatomy", 2.5, 0.35, 2.5, 0.0, 0.65)
    options = m_two.run_apply_model_wrappers(0.9, {"cond_or_uncond": [1, 0]})
    assert {"_hades_nag_active", "_hades_nag_active1"} <= set(options), options
    pair = [t.repeat_interleave(2, 0) for t in (q, k, v)]
    two_fn = m_two.model_options["transformer_options"]["optimized_attention_override"]
    active = {"_hades_nag_active": True, "_hades_nag_active1": True, "cond_or_uncond": [1, 0]}
    assert two_fn(dummy_attn, *pair, 8, transformer_options=active).shape == dummy_attn(*pair, 8).shape
    print("[OK] Test 8: NAG Attention Guidance (cond_or_uncond=[1,0], self/cross by key length, sigma window wrapper, override chaining, 4D skip_reshape, L1 norm) verified")


def test_9_latent_pipeline_guard():
    guard = hades.HaDeSAnimaLatentPipelineGuard()
    vae_16 = DummyVAE(16)
    vae_64 = DummyVAE(64)

    # 1. Verify 1280x1280 white-background bias shift -> 1216x1216
    latent_dict, w, h, info, seed = guard.generate_latent(
        "Custom (Auto-Snap to 32px Grid)", 1280, 1280, 1, prevent_29b_white_bg_bias=True, vae=vae_16, seed=1200
    )
    # The shared seed comes out unchanged, last and optional, so older workflows keep their links and still queue
    assert seed == 1200 and hades.parse_info_meta(info)["seed"] == 1200
    assert guard.RETURN_NAMES[-1] == "seed" and "seed" in guard.INPUT_TYPES()["optional"]
    assert (w, h) == (1216, 1216)
    assert tuple(latent_dict["samples"].shape) == (1, 16, 1216 // 8, 1216 // 8)

    # 2. Verify 64-channel Qwen-Image 2.1 VAE trap raises clear ValueError
    raised = False
    try:
        guard.generate_latent("1024x1024 (1:1 Square - 1.05 MP)", 1024, 1024, 1, vae=vae_64)
    except ValueError as e:
        raised = "64" in str(e) and "16-channel" in str(e)
    assert raised, "Expected 64-channel VAE to be blocked by HaDeSAnimaLatentPipelineGuard!"
    print("[OK] Test 9: Latent Pipeline Guard (16ch validation, 64ch VAE block, 1280px 2.9B bias guard) verified")


def test_10_corner_scribble_shield():
    shield = hades.HaDeSAnimaCornerScribbleShield()
    assert shield.RETURN_NAMES == ("image", "mask", "info"), f"Expected RETURN_NAMES ('image', 'mask', 'info'), got {shield.RETURN_NAMES}"
    torch.manual_seed(123)
    # Realistic scene: smooth gradient background [1, 128, 128, 3] with low-contrast
    # thin signature strokes in the bottom-right corner (mimics real Anima watermarks,
    # far weaker than the old binary-noise test pattern).
    base = torch.linspace(0.3, 0.7, 128).view(1, 1, 128, 1).expand(1, 128, 128, 1)
    img = base.repeat(1, 1, 1, 3).clone()
    strokes = torch.full((1, 20, 20, 3), 0.5, dtype=torch.float32)
    for r in range(0, 20, 3):
        strokes[:, r, :] = 0.15          # thin horizontal strokes
        strokes[:, :, r] = 0.25          # thin vertical strokes
    img[:, 108:128, 108:128, :] = strokes

    healed, mask, info = shield.shield_corners(
        img, 0.12, 0.75, "Bottom-Right Only", "Smart Edge-Inward Blend (Auto-Heal)", 6
    )
    assert healed.shape == img.shape and mask.shape == (1, 128, 128)
    # Center of image must remain 100% untouched
    assert torch.equal(healed[:, 32:96, 32:96, :], img[:, 32:96, 32:96, :])
    # Bottom-right corner stroke variance must be reduced after healing
    orig_var = img[:, 108:128, 108:128, :].var().item()
    healed_var = healed[:, 108:128, 108:128, :].var().item()
    assert healed_var < orig_var, f"Expected corner stroke variance to decrease ({healed_var} vs {orig_var})"
    assert (healed[:, 108:128, 108:128, :] - img[:, 108:128, 108:128, :]).abs().mean().item() > 0.01, \
        "Expected Smart Auto-Heal to visibly modify the scribble corner"

    # Aggressive mode: forced fill, bypasses detection entirely; center stays untouched
    aggr, mask_a, info_a = shield.shield_corners(
        img, 0.12, 0.75, "Bottom-Right Only", "Aggressive Corner Fill (Forced)", 6
    )
    assert torch.equal(aggr[:, 32:96, 32:96, :], img[:, 32:96, 32:96, :])
    aggr_diff = (aggr[:, 108:128, 108:128, :] - img[:, 108:128, 108:128, :]).abs().mean().item()
    assert aggr_diff > 0.02, f"Aggressive mode should force a visible corner fill (diff={aggr_diff})"

    # Clean corner (no scribbles) must be left essentially untouched in Smart mode
    clean_img = base.repeat(1, 1, 1, 3).clone()  # [1, 128, 128, 3]
    clean_out, _, _ = shield.shield_corners(
        clean_img, 0.12, 0.75, "All 4 Corners", "Smart Edge-Inward Blend (Auto-Heal)", 6
    )
    clean_diff = (clean_out - clean_img).abs().max().item()
    assert clean_diff < 0.005, f"Smart mode must not alter clean corners (max diff={clean_diff})"
    # Large-logo support: a ~35% corner mark extends far beyond the default
    # base box (0.10); adaptive expansion must detect high-freq content at the
    # inner edge, grow the box, and remove the full mark. Center stays untouched.
    big = base.repeat(1, 1, 1, 3).clone()  # [1, 128, 128, 3]
    torch.manual_seed(7)
    logo = 0.5 + 0.45 * torch.randn(1, 45, 45, 3)  # noisy high-freq block logo
    big[:, 83:128, 83:128, :] = logo
    big_out, big_mask, big_info = shield.shield_corners(
        big, 0.10, 0.75, "Bottom-Right Only", "Aggressive Corner Fill (Forced)", 8
    )
    # (region well inside the untouched image center; box expansion stops at the mark)
    assert torch.equal(big_out[:, 16:56, 16:56, :], big[:, 16:56, 16:56, :]), "Center must remain untouched"
    logo_orig_var = big[:, 83:128, 83:128, :].var().item()
    logo_healed_var = big_out[:, 83:128, 83:128, :].var().item()
    # Feathered fill keeps a soft gradient at the outer ring; require >50% variance reduction
    assert logo_healed_var < 0.5 * logo_orig_var, \
        f"Large logo must be mostly removed via box expansion (var {logo_healed_var} vs {logo_orig_var})"
    assert big_mask[:, 83:128, 83:128].sum().item() > 0.5 * big_mask[:, 83:128, 83:128].numel(), \
        "Expansion mask must cover the bulk of the large logo region"

    # Clean corner must NOT expand (no-op on smooth images)
    clean2, clean_mask, clean_info = shield.shield_corners(
        base.repeat(1, 1, 1, 3).clone(), 0.10, 0.75, "Bottom-Right Only", "Aggressive Corner Fill (Forced)", 8
    )
    assert "Auto-Expanded" not in clean_info, f"Clean corner must not trigger expansion: {clean_info}"

    # Global texture / uniform grain guard: gaussian noise (sigma=0.03) or hatching across the whole image
    # Smart Auto-Heal must NOT mistake uniform texture for corner signatures.
    torch.manual_seed(999)
    grain_img = (base.repeat(1, 1, 1, 3) + torch.randn(1, 128, 128, 3) * 0.03).clamp(0.0, 1.0)
    grain_healed, grain_mask, grain_info = shield.shield_corners(
        grain_img, 0.12, 0.75, "All 4 Corners", "Smart Edge-Inward Blend (Auto-Heal)", 6
    )
    grain_diff = (grain_healed - grain_img).abs().max().item()
    assert grain_diff < 0.005, f"Smart mode must not alter uniform grain/textures (max diff={grain_diff})"
    assert grain_mask.sum().item() == 0, f"Expected zero masked pixels on uniform grain, got {grain_mask.sum().item()}"
    # Error 8 Check: Clean telemetry must not report contradictory Auto-Expanded corners
    assert "Auto-Expanded" not in grain_info, f"Clean/uniform texture must not claim Auto-Expanded in telemetry! Got: {grain_info}"

    # Error 2 Check: A thin 1px stroke in the corner on top of sigma=0.03 grain MUST be detected via peak HF
    grain_stroke_img = grain_img.clone()
    grain_stroke_img[:, 118:122, 118:126, :] = 0.0  # high-contrast dark stroke
    gs_healed, gs_mask, gs_info = shield.shield_corners(
        grain_stroke_img, 0.12, 0.75, "Bottom-Right Only", "Smart Edge-Inward Blend (Auto-Heal)", 6
    )
    assert gs_mask[:, 118:122, 118:126].max().item() > 0.5, (
        f"Thin 1px stroke on top of sigma=0.03 grain must be detected and masked via hf_max! Info: {gs_info}"
    )
    stroke_orig_diff = (grain_stroke_img[:, 118:122, 118:126, :] - base[:, 118:122, 118:126, :].repeat(1, 1, 1, 3)).abs().mean().item()
    stroke_healed_diff = (gs_healed[:, 118:122, 118:126, :] - base[:, 118:122, 118:126, :].repeat(1, 1, 1, 3)).abs().mean().item()
    assert stroke_healed_diff < stroke_orig_diff, f"Expected stroke to be healed towards baseline ({stroke_healed_diff} vs {stroke_orig_diff})"

    # Hard line art in the center must not hide a thin corner signature (the old center-peak guard classed it as texture)
    lined = base.repeat(1, 1, 1, 3).clone()
    lined[:, 40:88, 62:64, :] = 0.0
    lined[:, 62:64, 40:88, :] = 1.0
    signed = lined.clone()
    signed[:, 118:120, 112:124, :] = 0.05
    signed[:, 114:120, 112:114, :] = 0.05
    _, sig_mask, sig_info = shield.shield_corners(signed, 0.12, 0.75, "Bottom-Right Only", "Mask Only (No Pixel Modification)", 6)
    assert "BR (" in sig_info, f"Corner signature next to central line art must be detected: {sig_info}"
    assert sig_mask[:, 118:120, 112:124].min().item() > 0.99, "The whole stroke must be masked, not a feathered ghost"
    _, _, lined_info = shield.shield_corners(lined, 0.12, 0.75, "All 4 Corners", "Mask Only (No Pixel Modification)", 6)
    assert "Clean" in lined_info, f"Central line art alone must not flag any corner: {lined_info}"

    print("[OK] Test 10: Corner Scribble Shield (realistic thin-stroke detection, peak HF vs grain, line art vs corner signature, Aggressive mode, clean-corner safety, large-logo auto-expansion, telemetry sync) verified")


def test_11_anima_single_pass_ksampler_and_schedulers():
    m = DummyModelPatcher({"blocks.0.weight": torch.ones(8, 8)})
    orig_ms = DummyModelSampling(shift=3.0, multiplier=1.0)
    m.add_object_patch("model_sampling", orig_ms)

    # 1. Verify multiplier=1.0 is preserved when patching flow_shift (unlike ModelSamplingSD3's multiplier=1000)
    m_shifted = hades.clone_model_with_anima_shift(m, 3.85)
    ms = m_shifted.get_model_object("model_sampling")
    assert abs(float(ms.shift) - 3.85) < 1e-4
    assert abs(float(ms.multiplier) - 1.0) < 1e-4, f"Expected multiplier=1.0, got {ms.multiplier}"

    # Verify deepcopy buffer isolation: mutating ms.sigmas does NOT affect orig_ms.sigmas
    ms.sigmas[0] = 999.0
    assert float(orig_ms.sigmas[0]) == 10.0, "Cloned model_sampling mutated original model_sampling.sigmas buffer!"

    # 2. Verify anima_lightning_tdm exact 4-step trajectory from distilled_generation_config.json
    #    raw_sigmas: [1.0, 0.75, 0.5, 0.25]
    #    effective (shift=3.0): [1.0, 0.9, 0.75, 0.5, 0.0]
    tdm_sigmas = hades.build_anima_sigmas(m, "anima_lightning_tdm", 4, denoise=1.0, flow_shift=3.0)
    assert len(tdm_sigmas) == 5 and float(tdm_sigmas[-1]) == 0.0
    assert abs(float(tdm_sigmas[0]) - 1.0) < 1e-6
    assert abs(float(tdm_sigmas[1]) - 0.9) < 1e-6
    assert abs(float(tdm_sigmas[2]) - 0.75) < 1e-6
    assert abs(float(tdm_sigmas[3]) - 0.5) < 1e-6

    # 3. Verify anima_beta57 schedule monotonically decreases to 0.0
    b57_sigmas = hades.build_anima_sigmas(m, "anima_beta57", 30, denoise=1.0, flow_shift=2.8)
    assert len(b57_sigmas) >= 20 and float(b57_sigmas[-1]) == 0.0
    for i in range(len(b57_sigmas) - 1):
        assert float(b57_sigmas[i]) >= float(b57_sigmas[i + 1])

    # 3b. Verify DISCARD_PENULTIMATE_SIGMA_SAMPLERS (e.g. uni_pc) still yields (steps + 1) sigmas after dropping penultimate
    unipc_sigmas = hades.build_anima_sigmas(m, "normal", 20, denoise=1.0, flow_shift=3.0, sampler_name="uni_pc")
    euler_sigmas = hades.build_anima_sigmas(m, "normal", 20, denoise=1.0, flow_shift=3.0, sampler_name="euler")
    assert len(unipc_sigmas) == 21 and len(euler_sigmas) == 21
    assert float(unipc_sigmas[-2]) > float(euler_sigmas[-2]), "Expected uni_pc penultimate sigma to be discarded!"

    # 4. Test HaDeSAnimaKSampler node execution with mock comfy.sample.sample
    orig_sample = comfy.sample.sample
    comfy.sample.sample = lambda model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, **kw: latent_image + 0.1
    try:
        ks = hades.HaDeSAnimaKSampler()
        lat_in = {"samples": torch.zeros(1, 16, 128, 128)}
        # Test both concise modern profile name and legacy string compatibility
        out_lat, dec_img, info = ks.sample_anima(
            m, [], [], lat_in,
            "Anima Lightning TDM",
            42, 32, 4.5, "er_sde", "normal", 1.0, 3.0, vae=DummyVAE(16)
        )
        assert tuple(out_lat["samples"].shape) == (1, 16, 128, 128)
        assert tuple(dec_img.shape) == (1, 1024, 1024, 3)
        assert "anima_lightning_tdm" in info and "Steps: 4" in info

        # Verify legacy workflow string
        out_lat2, dec_img2, info2 = ks.sample_anima(
            m, [], [], lat_in,
            "Anima Lightning TDM (euler | 4 steps | CFG 1.0 | anima_lightning_tdm)",
            42, 32, 4.5, "er_sde", "normal", 1.0, 3.0, vae=DummyVAE(16)
        )
        assert "Steps: 4" in info2

        # flow_shift = 0 inherits the upstream shift (e.g. Model Loader 4.2) instead of silently resetting it
        sampled_models = []
        comfy.sample.sample = lambda model, noise, *a, **kw: sampled_models.append(model) or a[6]
        m_loader = hades.clone_model_with_anima_shift(m, 4.2)
        _, _, info_inh = ks.sample_anima(m_loader, [], [], lat_in, "Manual", 42, 8, 4.5, "euler", "normal", 1.0, 0.0)
        assert abs(float(sampled_models[-1].get_model_object("model_sampling").shift) - 4.2) < 1e-4
        assert "Flow Shift (multiplier=1.0): 4.20 (inherited)" in info_inh
        _, _, info_exp = ks.sample_anima(m_loader, [], [], lat_in, "Manual", 42, 8, 4.5, "euler", "normal", 1.0, 2.5)
        assert abs(float(sampled_models[-1].get_model_object("model_sampling").shift) - 2.5) < 1e-4
        assert "Flow Shift (multiplier=1.0): 2.50 |" in info_exp
        # Profiles whose shift is the Anima default inherit as well
        ks.sample_anima(m_loader, [], [], lat_in, "Anima Turbo", 42, 8, 4.5, "euler", "normal", 1.0, 0.0)
        assert abs(float(sampled_models[-1].get_model_object("model_sampling").shift) - 4.2) < 1e-4
    finally:
        comfy.sample.sample = orig_sample
    print("[OK] Test 11: HaDeSAnimaKSampler (multiplier=1.0 shift, anima_beta57, anima_lightning_tdm) verified")


def test_12_anima_dual_pass_ksampler_16ch_upscale():
    torch.manual_seed(77)
    base_lat = {"samples": torch.randn(1, 16, 128, 128) * 1.35 + 0.25}

    # 1. Verify arbitrary scale factor (1.37x on 1024x1024 = 1402.88px) snaps strictly to 32px grid (1408x1408px = 176x176 latent)
    up_lat, (w1, h1), (w2, h2) = hades.upscale_anima_latent_32px(
        base_lat, 1.37, "Latent 16ch Variance-Preserving Bicubic"
    )
    assert (w1, h1) == (1024, 1024)
    assert (w2, h2) == (1408, 1408) and w2 % 32 == 0 and h2 % 32 == 0
    assert tuple(up_lat["samples"].shape) == (1, 16, 1408 // 8, 1408 // 8)

    # Verify per-channel variance preservation vs naive bicubic damping
    naive_up = torch.nn.functional.interpolate(base_lat["samples"], size=(176, 176), mode="bicubic", align_corners=False)
    orig_std = base_lat["samples"].std().item()
    naive_std = naive_up.std().item()
    preserved_std = up_lat["samples"].std().item()
    assert abs(preserved_std - orig_std) < abs(naive_std - orig_std), (
        f"Expected variance-preserving upscale std ({preserved_std:.3f}) to be closer to orig ({orig_std:.3f}) than naive ({naive_std:.3f})"
    )

    # 2. Test HaDeSAnimaDualPassKSampler execution
    orig_sample = comfy.sample.sample
    comfy.sample.sample = lambda model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, **kw: latent_image
    try:
        m1 = DummyModelPatcher({"blocks.0.weight": torch.ones(8, 8)})
        m2 = DummyModelPatcher({"blocks.0.weight": torch.ones(8, 8) * 2.0})
        dual = hades.HaDeSAnimaDualPassKSampler()
        assert dual.RETURN_NAMES == ("final_latent", "pass1_latent", "decoded_image", "info")
        final_lat, p1_lat, dec_img, info = dual.sample_dual_pass(
            m1, [], [], base_lat,
            "HiRes Standard 1.5x (er_sde 30s -> er_sde + beta57 16s @ 0.42 denoise)",
            100,
            30, 4.5, "er_sde", "normal", 1.0, 3.0,
            "Latent 16ch Variance-Preserving Bicubic", 1.50,
            16, 4.0, "er_sde", "anima_beta57", 0.42, 3.6,
            model_pass2=m2, vae=DummyVAE(16),
        )
        assert tuple(p1_lat["samples"].shape) == (1, 16, 128, 128)
        assert tuple(final_lat["samples"].shape) == (1, 16, 192, 192)
        assert tuple(dec_img.shape) == (1, 1536, 1536, 3)
        assert "HybridModel=Yes" in info and "1536x1536px" in info
        # The preset wins over the latent bridge passed in; every preset that upscales goes through pixels, as in the UI
        pixel = "Pixel-Space VAE Round-Trip (Lanczos 32px)"
        assert f"Bridge: {pixel} (1.50x" in info
        assert dual.INPUT_TYPES()["required"]["upscale_method"][1]["default"] == pixel
        bridges = [(p[6], p[7]) for p in dual.DUAL_PRESETS.values() if p] + [(p[0], p[7]) for p in hades.HaDeSAnimaTriplePassKSampler.TRIPLE_PRESETS.values() if p]
        assert all(b == pixel for b, scale in bridges if scale > 1.0), bridges
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "hades_ksampler_ui.js"), encoding="utf-8") as f:
            ui = f.read()
        assert ui.count(f'"{pixel}"') >= 8 and "Latent 16ch Variance-Preserving Bicubic" not in ui

        # Without a VAE it falls back to the latent and says so; at 1.0x there is nothing to warn about
        warned = []
        ks = hades.anima_ksampler_nodes
        orig_warning = ks.logger.warning
        ks.logger.warning = lambda msg, *a: warned.append(msg)
        try:
            hades.upscale_anima_latent_32px(base_lat, 1.0, pixel)
            assert not warned
            hades.upscale_anima_latent_32px(base_lat, 1.5, pixel)
            assert len(warned) == 1 and "VAE" in warned[0]
        finally:
            ks.logger.warning = orig_warning
    finally:
        comfy.sample.sample = orig_sample
    print("[OK] Test 12: HaDeSAnimaDualPassKSampler (32px grid snap, 16ch variance restoration & hybrid model handoff) verified")


def test_13_anima_triple_pass_progressive_ksampler():
    orig_sample = comfy.sample.sample
    comfy.sample.sample = lambda model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, **kw: latent_image
    try:
        m = DummyModelPatcher({"blocks.0.weight": torch.ones(8, 8)})
        triple = hades.HaDeSAnimaTriplePassKSampler()
        assert triple.RETURN_NAMES == ("final_latent", "pass1_latent", "pass2_latent", "decoded_image", "info")
        base_lat = {"samples": torch.randn(1, 16, 128, 128)}
        final_lat, s1_lat, s2_lat, dec_img, info = triple.sample_triple_pass(
            m, [], [], base_lat,
            "Progressive Staircase 1.0x -> 1.35x -> 1.75x (Ultra-Res Poster Pipeline)",
            777, "Latent 16ch Variance-Preserving Bicubic",
            28, 4.5, "er_sde", "normal", 1.0, 3.0,
            1.35, 16, 4.0, "er_sde", "beta", 0.48, 3.5,
            1.75, 12, 3.4, "euler", "anima_beta57", 0.26, 4.0,
            vae=DummyVAE(16),
        )
        # 1024 * 1.35 = 1382.4 -> snaps to 1376px (172 latent)
        # 1024 * 1.75 = 1792px (224 latent)
        assert tuple(s1_lat["samples"].shape) == (1, 16, 128, 128)
        assert tuple(s2_lat["samples"].shape) == (1, 16, 1376 // 8, 1376 // 8)
        assert tuple(final_lat["samples"].shape) == (1, 16, 1792 // 8, 1792 // 8)
        assert tuple(dec_img.shape) == (1, 1792, 1792, 3)

        # Background-Safe preset overrides the widget values passed in
        _, _, _, _, info_safe = triple.sample_triple_pass(
            m, [], [], base_lat,
            "Background-Safe 1.0x -> 1.35x -> 1.75x (Pixel Bridge, Low-Noise Refine)",
            777, "Latent 16ch Variance-Preserving Bicubic",
            28, 4.5, "er_sde", "normal", 1.0, 3.0,
            1.35, 16, 4.0, "er_sde", "beta", 0.48, 3.5,
            1.75, 12, 3.4, "euler", "anima_beta57", 0.26, 4.0,
            vae=DummyVAE(16),
        )
        assert "Bridge: Pixel-Space VAE Round-Trip" in info_safe
        assert "euler/anima_beta57, 16s, CFG 4.0, Denoise 0.38, Shift 3.00" in info_safe
        assert "euler/anima_beta57, 12s, CFG 3.2, Denoise 0.20, Shift 3.00" in info_safe

        # Verify zero cumulative 32px rounding drift on 1152x896 with scale_stage2=1.35, scale_stage3=2.00
        # Stage 1: 1152x896 -> Stage 2: 1568x1216 -> Stage 3 must be exact 2.0x of Stage 1 (2304x1792, NOT 2336x1792)
        lat_1152x896 = {"samples": torch.randn(1, 16, 896 // 8, 1152 // 8)}
        final_2x, _, s2_135, _, info_2x = triple.sample_triple_pass(
            m, [], [], lat_1152x896,
            "Manual (Use Widget Settings)",
            777, "Pixel-Space VAE Round-Trip (Lanczos 32px)",
            28, 4.5, "er_sde", "normal", 1.0, 3.0,
            1.35, 16, 4.0, "er_sde", "beta", 0.48, 3.5,
            2.00, 12, 3.4, "euler", "anima_beta57", 0.26, 4.0,
            vae=None,
        )
        assert tuple(s2_135["samples"].shape) == (1, 16, 1216 // 8, 1568 // 8)
        assert tuple(final_2x["samples"].shape) == (1, 16, 1792 // 8, 2304 // 8), (
            f"Expected exact 2304x1792px (288x224 latent), got {final_2x['samples'].shape}"
        )
        assert "Auto-Fallback: No VAE" in info_2x

        # Verify 64-channel VAE trap raises ValueError
        blocked = False
        try:
            triple.sample_triple_pass(
                m, [], [], base_lat,
                "Progressive Staircase 1.0x -> 1.35x -> 1.75x (Ultra-Res Poster Pipeline)",
                777, "Latent 16ch Variance-Preserving Bicubic",
                28, 4.5, "er_sde", "normal", 1.0, 3.0,
                1.35, 16, 4.0, "er_sde", "beta", 0.48, 3.5,
                1.75, 12, 3.4, "euler", "anima_beta57", 0.26, 4.0,
                vae=DummyVAE(64),
            )
        except ValueError as e:
            blocked = "64" in str(e) and "16-channel" in str(e)
        assert blocked, "Expected 64-channel VAE to be blocked by HaDeSAnimaTriplePassKSampler!"
    finally:
        comfy.sample.sample = orig_sample
    print("[OK] Test 13: HaDeSAnimaTriplePassKSampler (3-stage staircase 1024->1376->1792px & 64ch VAE block) verified")


def test_14_anima_model_loader_diffusers_and_external_adapter():
    diff_sd = {
        "transformer.transformer_blocks.0.attn1.to_q.weight": torch.ones(16, 16),
        "transformer.transformer_blocks.0.attn1.to_out.0.weight": torch.ones(16, 16),
        "transformer.transformer_blocks.0.attn2.norm_q.weight": torch.ones(16),
        "transformer.transformer_blocks.0.ff.net.0.proj.weight": torch.ones(32, 16),
        "transformer.transformer_blocks.0.norm1.linear_1.weight": torch.ones(16, 16),
        "transformer.time_embed.t_embedder.linear_1.weight": torch.ones(16, 16),
        "transformer.time_embed.emb.timestep_embedder.linear_2.weight": torch.ones(16, 16),
        "transformer.time_embed.norm.weight": torch.ones(16),
        "transformer.patch_embed.proj.weight": torch.ones(16, 68),
        "transformer.norm_out.linear_1.weight": torch.ones(16, 16),
        "transformer.proj_out.weight": torch.ones(64, 16),
    }
    ext_adapter_sd = {
        "blocks.0.cross_attn.q_proj.weight": torch.ones(16, 16),
        "blocks.0.self_attn.o_proj.weight": torch.ones(16, 16),
        "embed.weight": torch.ones(32, 16),
        "out_proj.weight": torch.ones(16, 16),
        "norm.weight": torch.ones(16),
    }

    remapped_sd, count_remap = hades.remap_anima_diffusers_model_sd(diff_sd)
    assert count_remap == len(diff_sd)
    assert "blocks.0.self_attn.q_proj.weight" in remapped_sd
    assert "blocks.0.self_attn.output_proj.weight" in remapped_sd
    assert "blocks.0.cross_attn.q_norm.weight" in remapped_sd
    assert "blocks.0.mlp.layer1.weight" in remapped_sd
    assert "blocks.0.adaln_modulation_self_attn.1.weight" in remapped_sd
    assert "t_embedder.1.linear_1.weight" in remapped_sd
    assert "t_embedder.1.linear_2.weight" in remapped_sd
    assert "t_embedding_norm.weight" in remapped_sd
    assert "x_embedder.proj.1.weight" in remapped_sd
    assert "final_layer.adaln_modulation.1.weight" in remapped_sd
    assert "final_layer.linear.weight" in remapped_sd

    merged_sd, count_inj = hades.inject_external_llm_adapter_sd(remapped_sd, ext_adapter_sd)
    assert count_inj == 5
    assert "llm_adapter.blocks.0.cross_attn.q_proj.weight" in merged_sd
    assert "llm_adapter.blocks.0.self_attn.o_proj.weight" in merged_sd
    assert "llm_adapter.embed.weight" in merged_sd
    assert hades.HaDeSAnimaModelLoader.RETURN_NAMES == ("model", "info")

    # Quantized layers are named in the metadata with the keys of the file: they follow the rename
    if hasattr(comfy.utils, "convert_old_quants"):
        import json
        meta = {"_quantization_metadata": json.dumps({"layers": {"model.diffusion_model.blocks.0.self_attn.q_proj": {"format": "int8_tensorwise"}}}), "title": "x"}
        got = {}
        old = comfy.sd.load_diffusion_model_state_dict
        comfy.sd.load_diffusion_model_state_dict = lambda sd, model_options, metadata: got.update(sd=sd, metadata=metadata)
        try:
            hades.HaDeSAnimaModelLoader().build({"model.diffusion_model.blocks.0.self_attn.q_proj.weight": torch.ones(2, 2)}, meta, "x", "x", "default", True)
        except RuntimeError:
            pass
        finally:
            comfy.sd.load_diffusion_model_state_dict = old
        assert set(got["sd"]) == {"blocks.0.self_attn.q_proj.weight", "blocks.0.self_attn.q_proj.comfy_quant"} and got["metadata"] == {"title": "x"}, got
    print("[OK] Test 14: HaDeSAnimaModelLoader (24-rule Diffusers checkpoint remap & external llm_adapter injection) verified")


def test_15_anima_clip_loader_qwen3_validation():
    # 1. Valid Qwen3-0.6B (1024-dim + q_norm)
    qwen3_sd = {
        "model.layers.0.post_attention_layernorm.weight": torch.ones(1024),
        "model.layers.0.input_layernorm.weight": torch.ones(1024),
        "model.layers.0.self_attn.q_norm.weight": torch.ones(64),
    }
    arch, dim, layers = hades.validate_anima_te_state_dict(qwen3_sd, "qwen_3_06b_base.safetensors")
    assert dim == 1024 and "Qwen3-0.6B" in arch

    # 2. Block T5-XXL encoder
    t5_sd = {"encoder.block.0.layer.1.DenseReluDense.wi_1.weight": torch.ones(10240, 4096)}
    t5_blocked = False
    try:
        hades.validate_anima_te_state_dict(t5_sd, "t5xxl_fp16.safetensors")
    except ValueError as e:
        t5_blocked = "T5" in str(e) and "qwen_3_06b_base" in str(e)
    assert t5_blocked, "Expected T5 text encoder to be blocked by HaDeSAnimaCLIPLoader!"

    # 3. Block 3584-dim Qwen2.5-7B encoder
    qwen7b_sd = {
        "model.layers.0.post_attention_layernorm.weight": torch.ones(3584),
        "model.layers.0.input_layernorm.weight": torch.ones(3584),
    }
    q7b_blocked = False
    try:
        hades.validate_anima_te_state_dict(qwen7b_sd, "qwen_2.5_vl_7b.safetensors")
    except ValueError as e:
        q7b_blocked = "3584" in str(e)
    assert q7b_blocked, "Expected 3584-dim Qwen2.5-7B encoder to be blocked by HaDeSAnimaCLIPLoader!"

    # 4. Block Qwen3.5-0.8B (1024d, loaded by ComfyUI as Qwen3.5) and Qwen3-4B (2560d, loaded as the Z-Image encoder)
    for name, sd in (
        ("qwen3.5_0.8b.safetensors", {
            "model.language_model.layers.0.input_layernorm.weight": torch.ones(1024),
            "model.language_model.layers.0.linear_attn.A_log": torch.ones(16),
        }),
        ("qwen_3_4b.safetensors", {
            "model.layers.0.post_attention_layernorm.weight": torch.ones(2560),
            "model.layers.0.input_layernorm.weight": torch.ones(2560),
            "model.layers.0.self_attn.q_norm.weight": torch.ones(128),
        }),
    ):
        try:
            hades.validate_anima_te_state_dict(sd, name)
            raise AssertionError(f"Expected '{name}' to be blocked by HaDeSAnimaCLIPLoader!")
        except ValueError as e:
            assert "qwen_3_06b_base" in str(e)
    assert hades.HaDeSAnimaCLIPLoader.RETURN_NAMES == ("clip", "info")
    print("[OK] Test 15: HaDeSAnimaCLIPLoader (Qwen3-0.6B 1024d validation & T5/Qwen2.5-7B block) verified")


def test_16_anima_vae_loader_64ch_pre_load_block():
    # 1. Valid 16-channel Wan 2.1 AutoencoderKLQwenImage state_dict
    wan21_16ch_sd = {
        "decoder.middle.0.residual.0.gamma": torch.ones(384, 1, 1, 1),
        "decoder.head.0.gamma": torch.ones(96, 1, 1, 1),
        "decoder.head.2.weight": torch.ones(3, 96, 3, 3, 3),
    }
    diag = hades._inspect_and_validate_anima_vae_sd(wan21_16ch_sd, "qwen_image_vae.safetensors")
    assert diag["latent_channels"] == 16 and diag["spatial_compression"] == 8

    # 2. Invalid 64-channel Qwen-Image 2.1 (Wan 2.2 layout + temporal_kernel=1)
    qwen21_64ch_sd = {
        "decoder.middle.0.residual.0.gamma": torch.ones(384, 1, 1, 1),
        "decoder.upsamples.0.upsamples.0.residual.2.weight": torch.ones(384, 384, 1, 3, 3),
        "decoder.head.2.weight": torch.ones(4, 96, 1, 3, 3),
    }
    trap_blocked = False
    try:
        hades._inspect_and_validate_anima_vae_sd(qwen21_64ch_sd, "qwen_image_vae_21.safetensors")
    except ValueError as e:
        trap_blocked = "64-channel" in str(e) and "CRITICAL TRAP BLOCKED" in str(e)
    assert trap_blocked, "Expected 64-channel Qwen-Image 2.1 VAE state_dict to be blocked pre-instantiation!"
    assert hades.HaDeSAnimaVAELoader.RETURN_NAMES == ("vae", "info")
    print("[OK] Test 16: HaDeSAnimaVAELoader (Pre-instantiation 16ch Wan21 validation & 64ch Qwen-Image 2.1 trap block) verified")


def test_17_anima_smart_vae_decode_and_scribble_shield():
    dec_node = hades.HaDeSAnimaVAEDecode()
    vae_16 = DummyVAE(16, noisy_corner=True)

    # 1. At 1024x1024 (1.05 MP <= 1.35 MP threshold), Auto Smart-Tile uses fast direct decode
    lat_1mp = {"samples": torch.zeros(1, 16, 128, 128)}
    img_1mp, info_1mp = dec_node.decode_anima(
        lat_1mp, vae_16, decode_mode="Auto Smart-Tile (VRAM & HiRes Aware)",
        tile_size_px=512, tile_overlap_px=64, auto_tile_mp_threshold=1.35
    )
    assert vae_16.last_decode_method == "direct"
    assert tuple(img_1mp.shape) == (1, 1024, 1024, 3)

    # 2. At 1536x1536 (2.36 MP > 1.35 MP threshold), Auto Smart-Tile proactively switches to tiled decode
    lat_hires = {"samples": torch.zeros(1, 16, 192, 192)}
    img_hi, info_hi = dec_node.decode_anima(
        lat_hires, vae_16, decode_mode="Auto Smart-Tile (VRAM & HiRes Aware)",
        tile_size_px=512, tile_overlap_px=64, auto_tile_mp_threshold=1.35
    )
    assert vae_16.last_decode_method == "tiled"
    assert tuple(img_hi.shape) == (1, 1536, 1536, 3)
    assert "Auto-Tile (2.36 MP > 1.35 MP threshold)" in info_hi

    # 3. Verify 3D WanVAE (latent_dim=3, 5D [B, T, H, W, 3] output) with 4D input & batch_size=2 round-trip upscale
    wan3d_vae = DummyWan3DVAE(16, noisy_corner=True)
    img_3d, _ = dec_node.decode_anima(
        {"samples": torch.zeros(2, 16, 64, 64)},  # 4D [B=2, 16, 64, 64] fed to 3D WanVAE
        wan3d_vae,
        decode_mode="Direct Full Decode (Max Speed)",
    )
    assert tuple(img_3d.shape) == (2, 512, 512, 3)

    rt_lat, (w0, h0), (w1, h1) = hades.upscale_anima_latent_32px(
        {"samples": torch.zeros(2, 16, 1, 64, 64), "noise_mask": torch.ones(2, 64, 64)},
        1.5,
        "Pixel-Space VAE Round-Trip (Lanczos 32px)",
        vae=wan3d_vae,
    )
    assert (w0, h0) == (512, 512) and (w1, h1) == (768, 768)
    assert tuple(rt_lat["samples"].shape) == (2, 16, 1, 768 // 8, 768 // 8), (
        f"Expected batch_size=2 to be preserved on 3D WanVAE round-trip, got {rt_lat['samples'].shape}"
    )
    assert tuple(rt_lat["noise_mask"].shape[-2:]) == (96, 96), "The pixel bridge must keep an inpainting mask, resized like the latent"
    print("[OK] Test 17: HaDeSAnimaVAEDecode (Proactive HiRes Auto-Tile, 3D WanVAE 4D/5D & batch=2 round-trip) verified")


def test_18_nag_only_anima_gate():
    nag_node = hades.HaDeSAnimaAttentionGuidance()

    # 1. Non-Anima model + only_anima=True (default) -> safe bypass, no override installed
    m_sd = {"blocks.0.weight": torch.ones(8, 8)}
    m_non_anima = DummyModelPatcher(m_sd, image_model="stable_diffusion_3")
    m_out, info = nag_node.apply_nag(
        m_non_anima, "Turbo / Lightning Negative Enabler", 3.5, 0.45, 2.5, 0.0, 0.70
    )
    assert "Bypassed" in info and "not an Anima model" in info, f"Expected only_anima bypass info, got: {info}"
    assert "optimized_attention_override" not in m_out.model_options.get("transformer_options", {}), (
        "Expected no attention override installed for a non-Anima model!"
    )

    # 2. Non-Anima model + only_anima=False -> override IS installed (experimental force-apply)
    m_forced = DummyModelPatcher(m_sd, image_model="stable_diffusion_3")
    m_out2, info2 = nag_node.apply_nag(
        m_forced, "Turbo / Lightning Negative Enabler", 3.5, 0.45, 2.5, 0.0, 0.70, only_anima=False
    )
    assert "optimized_attention_override" in m_out2.model_options.get("transformer_options", {}), (
        f"Expected override installed with only_anima=False, info: {info2}"
    )

    # 3. Anima model + only_anima=True -> override installed (regression guard)
    m_anima = DummyModelPatcher(m_sd, image_model="anima")
    m_out3, info3 = nag_node.apply_nag(
        m_anima, "Turbo / Lightning Negative Enabler", 3.5, 0.45, 2.5, 0.0, 0.70
    )
    assert "optimized_attention_override" in m_out3.model_options.get("transformer_options", {}), (
        f"Expected override installed for Anima model, info: {info3}"
    )
    print("[OK] Test 18: NAG only_anima gate (default True, non-Anima bypass, force-apply escape hatch) verified")


def test_19_prompt_header_canonical_and_dual_legacy():
    body_prompt = "1girl, soft sunset light, watercolor background"

    # 1. Canonical 3-line header: L1 = single trigger, L2 = title, L3 = body
    canon = hades.format_anima_prompt_text(
        body_prompt, "Anima Aesthetic (Strip score_* & Slop Guard)",
        "Flat Vector / Graphic (Non-Anime Dataset Header)",
        header_mode="Canonical (1 Trigger + Title)",
        header_trigger="ye-pop",
        artwork_title="Sunset Study",
    )
    lines = canon[0].split("\n")
    assert lines[0] == "ye-pop", f"Expected L1='ye-pop', got: {lines[:3]}"
    assert lines[1] == "Sunset Study", f"Expected L2='Sunset Study', got: {lines[:3]}"
    assert "1girl" in lines[2], f"Expected body on L3, got: {lines[:3]}"

    # 2. Canonical header with empty title: L2 omitted, body promoted to L2
    canon_notitle = hades.format_anima_prompt_text(
        body_prompt, "Anima Aesthetic (Strip score_* & Slop Guard)",
        "Flat Vector / Graphic (Non-Anime Dataset Header)",
        header_trigger="deviantart",
        artwork_title="",
    )
    lines_nt = canon_notitle[0].split("\n")
    assert lines_nt[0] == "deviantart" and "1girl" in lines_nt[1], f"Expected [deviantart, body], got: {lines_nt[:3]}"
    assert len(lines_nt) == 2, f"Expected 2-line header without title, got {len(lines_nt)} lines"

    # 3. Dual Legacy mode: ye-pop + deviantart on lines 1-2, body on line 3
    dual = hades.format_anima_prompt_text(
        body_prompt, "Anima Aesthetic (Strip score_* & Slop Guard)",
        "Flat Vector / Graphic (Non-Anime Dataset Header)",
        header_mode="Dual Legacy (ye-pop + deviantart)",
    )
    lines_dl = dual[0].split("\n")
    assert lines_dl[0] == "ye-pop" and lines_dl[1] == "deviantart" and "1girl" in lines_dl[2], (
        f"Expected dual-legacy [ye-pop, deviantart, body], got: {lines_dl[:3]}"
    )

    # 4. Dedup: body already starting with a dataset trigger must NOT be double-injected
    dedup = hades.format_anima_prompt_text(
        "ye-pop, 1girl, soft sunset light",
        "Anima Aesthetic (Strip score_* & Slop Guard)",
        "Flat Vector / Graphic (Non-Anime Dataset Header)",
        header_mode="Canonical (1 Trigger + Title)",
        header_trigger="ye-pop",
        artwork_title="Sunset Study",
    )
    dedup_lines = dedup[0].split("\n")
    assert dedup_lines.count("ye-pop") == 1, f"Expected no double 'ye-pop' injection, got: {dedup_lines[:4]}"

    # 5. Non-header style mode: body untouched (no header lines)
    plain = hades.format_anima_prompt_text(
        body_prompt, "Anima Aesthetic (Strip score_* & Slop Guard)",
        "Cinematic / Detailed Shading",
    )[0]
    assert "\n" not in plain.split(", ")[0] and plain.splitlines()[0].startswith("1girl"), (
        f"Expected header-less single line, got: {plain!r}"
    )

    # 6. Manual 3-line input preservation (case, punctuation, NL sentence untouched)
    manual_input = (
        "ye-pop\n"
        "Sunrise Over Neo-Tokyo (2025 Edition)!\n"
        "A breathtaking view of the futuristic cityscape at dawn, with neon reflections in the rain puddles."
    )
    manual_res = hades.format_anima_prompt_text(
        manual_input,
        "Anima Aesthetic (Strip score_* & Slop Guard)",
        "Standard Anime / Illustration",
        header_mode="Canonical (1 Trigger + Title)",
    )
    manual_lines = manual_res[0].split("\n")
    assert manual_lines[0] == "ye-pop", f"Expected L1='ye-pop', got: {manual_lines[0]}"
    assert manual_lines[1] == "Sunrise Over Neo-Tokyo (2025 Edition)!", (
        f"Expected exact title preservation on L2, got: {manual_lines[1]}"
    )
    assert "A breathtaking view of the futuristic cityscape at dawn, with neon reflections in the rain puddles." in manual_lines[2], (
        f"Expected intact NL sentence on L3, got: {manual_lines[2]}"
    )

    # 7. Error 7 Check: Embedded triggers (e.g. deviantart) in the middle of tag list
    # must be extracted into Line 1 header and stripped from body without injecting duplicate ye-pop
    mid_prompt = "1girl, deviantart, silver hair"
    mid_res = hades.format_anima_prompt_text(
        mid_prompt,
        "Anima Aesthetic (Strip score_* & Slop Guard)",
        "Flat Vector / Graphic (Non-Anime Dataset Header)",
        header_mode="Canonical (1 Trigger + Title)",
        header_trigger="ye-pop",  # default selector, but deviantart is already in the tags!
        artwork_title="",
    )
    mid_lines = mid_res[0].split("\n")
    assert mid_lines[0] == "deviantart", f"Expected detected embedded trigger 'deviantart' on L1, got: {mid_lines[0]}"
    assert "ye-pop" not in mid_res[0], f"Expected redundant 'ye-pop' not to be injected when 'deviantart' was embedded! Got: {mid_res[0]}"
    assert "deviantart" not in mid_lines[-1], f"Expected 'deviantart' stripped from body line, got: {mid_lines[-1]}"
    assert "1girl" in mid_lines[-1] and "silver hair" in mid_lines[-1]

    print("[OK] Test 19: Prompt header (canonical 3-line, title omit, dual legacy, dedup, non-header passthrough, manual 3-line preservation, embedded trigger extraction) verified")


def test_20_corner_shield_batch_isolation():
    shield = hades.HaDeSAnimaCornerScribbleShield()
    # Batch with 2 images: Image 0 is clean; Image 1 has high-frequency watermark in top-left
    img0 = torch.full((1, 128, 128, 3), 0.5, dtype=torch.float32)
    img1 = torch.full((1, 128, 128, 3), 0.5, dtype=torch.float32)
    # Add high-frequency stroke to img1
    img1[0, 2:8, 2:8, :] = 0.0

    batch = torch.cat([img0, img1], dim=0)
    out_img, mask_out, info = shield.shield_corners(
        batch,
        corner_box_percent=0.10,
        detection_sensitivity=0.75,
        active_corners="All 4 Corners",
        heal_mode="Smart Edge-Inward Blend (Auto-Heal)",
        feather_radius=12,
    )

    # Batch isolation: Image 0 must be 100% untouched
    clean_diff = torch.max(torch.abs(out_img[0] - img0[0])).item()
    clean_mask_max = mask_out[0].max().item()
    assert clean_diff == 0.0, f"Expected 0.0 difference on clean batch item, got {clean_diff}"
    assert clean_mask_max == 0.0, f"Expected 0.0 mask on clean batch item, got {clean_mask_max}"

    # Image 1 should be healed
    dirty_mask_max = mask_out[1].max().item()
    assert dirty_mask_max > 0.0, f"Expected non-zero mask on dirty batch item, got {dirty_mask_max}"
    print("[OK] Test 20: Corner Scribble Shield batch independence & zero cross-talk verified")


def test_21_nag_dynamic_shift_propagation():
    nag_node = hades.HaDeSAnimaAttentionGuidance()
    m = DummyModelPatcher({"blocks.0.weight": torch.ones(8, 8)})
    m.add_object_patch("model_sampling", DummyModelSampling(shift=3.0, multiplier=1.0))

    # Apply NAG with 3.0 initial shift
    m_nag, info = nag_node.apply_nag(
        m,
        guidance_preset="Custom",
        nag_scale=3.0,
        nag_alpha=0.35,
        nag_tau=2.5,
        start_percent=0.0,
        end_percent=0.65,
        only_anima=False,
    )
    sigma_end_30 = DummyModelSampling(shift=3.0).percent_to_sigma(0.65)
    sigma_end_45 = DummyModelSampling(shift=4.5).percent_to_sigma(0.65)
    assert sigma_end_45 > sigma_end_30

    # Clone model with shifted flow (4.5) as done in KSampler: the window must follow the new shift
    m_shifted = hades.clone_model_with_anima_shift(m_nag, 4.5)
    between = (sigma_end_30 + sigma_end_45) / 2
    assert m_nag.run_apply_model_wrappers(between, {})["_hades_nag_active"] is True
    assert m_shifted.run_apply_model_wrappers(between, {})["_hades_nag_active"] is False
    assert m_shifted.run_apply_model_wrappers(sigma_end_45 + 0.05, {})["_hades_nag_active"] is True
    print("[OK] Test 21: NAG dynamic sigma shift propagation across cloned patchers verified")


def test_22_anima_suite_telemetry():
    telemetry_node = hades.HaDeSAnimaSuiteTelemetry()
    assert telemetry_node.RETURN_NAMES == ("report", "json_telemetry", "diagnostics"), \
        f"Expected RETURN_NAMES ('report', 'json_telemetry', 'diagnostics'), got {telemetry_node.RETURN_NAMES}"
    assert getattr(hades.HaDeSAnimaSuiteTelemetry, "OUTPUT_NODE", False) is True, \
        "Expected HaDeSAnimaSuiteTelemetry to declare OUTPUT_NODE = True for autonomous execution"

    def _exec_telemetry(*args, **kwargs):
        res = telemetry_node.audit_telemetry(*args, **kwargs)
        assert isinstance(res, dict) and "ui" in res and "result" in res, \
            "Expected audit_telemetry to return {'ui': ..., 'result': ...} for ComfyUI execution dispatch"
        assert "report" in res["ui"] and "json_telemetry" in res["ui"] and "diagnostics" in res["ui"]
        return res["result"]

    # 1. Idle state check
    rep_idle, json_idle, diag_idle = _exec_telemetry(
        "Full Audit Report (Markdown)", "Idle Report"
    )
    import json
    data_idle = json.loads(json_idle)
    assert data_idle["health_score"] == 100
    assert "STANDBY" in data_idle["status"]
    assert "STANDBY" in diag_idle

    # 2. Complete nominal pipeline telemetry
    t_model = "HaDeS Anima Model Loader | Model: Anima HaDeS v2.0 | Dtype: default | Precision: auto | Flow Shift: 3.00 | Remap: 24-Rule Active"
    t_clip = "HaDeS Anima CLIP Loader | CLIP: qwen3508b | Device: default (GPU Dynamic) | Precision: auto | Qwen3-0.6B: 1024d Guard Locked"
    t_vae = "HaDeS Anima VAE Loader | VAE: Wan2_1_VAE_bf16 | Precision: bfloat16 | Latent Channels: 16 (Wan2.1)"
    t_lora = "=== HADES ANIMA UNIVERSAL LORA REMAPPER ===\nSource LoRA: test_style.safetensors\nStrengths: Model +1.00 | CLIP +0.50\nProtect Adapter: True | Dirty llm_adapter Keys Stripped: 6 | Outliers Clamped: 0"
    t_ksamp = "HaDeS Anima KSampler | Profile: Anima Lightning TDM | Resolution: 1024x1024px | Sampler: euler | Scheduler: anima_lightning_tdm | Steps: 4 | CFG: 1.00 | Denoise: 1.00 | Flow Shift (multiplier=1.0): 3.00"
    t_nag = "HaDeS Anima Attention Guidance | Preset: Turbo | Scale: 3.50 | Alpha: 0.45 | Tau: 2.50 | Window: 0.00 -> 0.70 (Active: True)"
    t_shield = "HaDeS Corner Scribble Shield | Box: 102x102px (10% base) | Mode: Smart Edge-Inward Blend (Auto-Heal) | Active: All 4 Corners | Detected: Clean (Low HF Energy)"
    t_decode = "HaDeS Anima VAE Decode | Output: 1024x1024px (1.05 MP) | Strategy: Direct Full Pass (Tile 512px / Overlap 64px)"

    rep_full, json_full, diag_full = _exec_telemetry(
        report_format="Full Audit Report (Markdown)",
        report_title="HaDeS Flight Test Nominal",
        user_notes="High quality anime render test",
        info_1=t_model,
        info_2=t_clip,
        info_3=t_vae,
        info_4=t_lora,
        info_5=t_ksamp,
        info_6=t_nag,
        info_7=t_shield,
        info_8=t_decode,
    )

    data_full = json.loads(json_full)
    assert data_full["health_score"] == 100, f"Expected 100 health score on nominal test, got {data_full['health_score']}"
    assert data_full["status"] == "100% NOMINAL"
    assert len(data_full["diagnostics"]["passed_checks"]) >= 5
    assert len(data_full["diagnostics"]["issues"]) == 0
    assert "Flow Shift Synchronized: 3.00" in rep_full
    assert "1024x1024px" in rep_full
    assert "Wan2.1 native 16-channel" in rep_full
    assert "text conditioner bridge protected" in rep_full
    assert "High quality anime render test" in rep_full

    # 3. Test divergence / warning detection (Mismatch shift + resolution off the 16px grid)
    t_model_div = "HaDeS Anima Model Loader | Model: Anima HaDeS v2.0 | Flow Shift: 3.00"
    t_ksamp_div = "HaDeS Anima KSampler | Resolution: 1000x1000px | Steps: 20 | CFG: 4.50 | Flow Shift (multiplier=1.0): 1.00"
    rep_div, json_div, diag_div = _exec_telemetry(
        report_format="Compact Flight Summary",
        report_title="HaDeS Flight Test Warning",
        info_1=t_model_div,
        info_2=t_ksamp_div,
    )
    data_div = json.loads(json_div)
    assert data_div["health_score"] < 100, f"Expected degraded score on mismatch test, got {data_div['health_score']}"
    assert any("Flow Shift Divergence" in iss["message"] for iss in data_div["diagnostics"]["issues"])
    assert any("not on Anima's 16px grid" in iss["message"] for iss in data_div["diagnostics"]["issues"])
    assert "Flow Shift Divergence" in diag_div or "warnings" in diag_div

    # 3b. Regression: "Stripped" wording in Prompt Studio / remapper streams must not fake adapter protection,
    # and the Latent node stream must feed the resolution grid check.
    t_studio_strip = hades.HaDeSAnimaPromptStudio().process_prompt(
        "Anima Base 2B (Keep Quality Tags)", "Standard Anime / Illustration", True, 1.0, "", "", "1girl", "bad"
    )[4]
    t_lora_unprotected = t_lora.replace("Protect Adapter: True", "Protect Adapter: False")
    t_latent = hades.anima_pipeline_nodes.HaDeSAnimaLatentPipelineGuard().generate_latent(
        "1024x1024 (1:1 Square - 1.05 MP)", 1024, 1024, 1
    )[3]
    _, json_adp, _ = _exec_telemetry(
        report_format="JSON Raw Data",
        report_title="Adapter Flag Regression",
        info_1=t_studio_strip,
        info_2=t_lora_unprotected,
        info_3=t_latent,
    )
    data_adp = json.loads(json_adp)
    assert data_adp["extracted_telemetry"]["llm_adapter_safe"] is False
    assert any("strip_llm_adapter" in iss["message"] for iss in data_adp["diagnostics"]["issues"])
    assert data_adp["extracted_telemetry"]["resolution"] == "1024x1024px"
    assert hades.anima_pipeline_nodes.strip_info_meta(t_latent) in data_adp["streams_by_category"]["SAMPLING"]

    # 4. Regression Test for Audit B2 & B4: Shield + Prompt Studio (No false grid warning, no false LoRA warning)
    t_studio = "=== HADES ANIMA PROMPT STUDIO ===\nModel Variant: Anima Aesthetic\nEmphasis Scale: 1.50x"
    t_shield_only = "HaDeS Corner Scribble Shield | Box: 153x153px (15% base) | Mode: Smart Edge-Inward Blend (Auto-Heal) | Detected: Clean (Low HF Energy)"
    rep_reg, json_reg, diag_reg = _exec_telemetry(
        report_format="Full Audit Report (Markdown)",
        report_title="Shield & Studio Regression",
        info_1=t_studio,
        info_2=t_shield_only,
    )
    data_reg = json.loads(json_reg)
    assert not any("16px grid" in iss["message"] for iss in data_reg["diagnostics"]["issues"]), \
        "Shield inspection box must NOT trigger false canvas grid warnings"
    assert not any("External LoRAs detected" in iss["message"] for iss in data_reg["diagnostics"]["issues"]), \
        "Prompt Studio alone must NOT trigger false External LoRAs warnings"
    assert data_reg["health_score"] == 100, f"Expected 100 health score on clean studio+shield, got {data_reg['health_score']}"

    # 5. Test format variations
    rep_diag, _, _ = _exec_telemetry("Diagnostics Only", "Diag Mode", info_1=t_model)
    assert "Passed Validations" in rep_diag

    rep_raw_json, _, _ = _exec_telemetry("JSON Raw Data", "JSON Mode", info_1=t_model)
    data_raw = json.loads(rep_raw_json)
    assert data_raw["report_title"] == "JSON Mode"

    # 6. Regression Test for Audit A2: Real NAG string detection (Active vs Bypassed)
    t_nag_real_active = "HaDeS Anima NAG Active | Preset: Turbo / Lightning Negative Enabler | Scale: 3.50 | Alpha: 0.45 | Tau: 2.50 | Window: 0%-70%"
    t_ksamp_cfg1 = "HaDeS Anima KSampler | Profile: Anima Lightning TDM | Resolution: 1024x1024px | Sampler: euler | Scheduler: anima_lightning_tdm | Steps: 4 | CFG: 1.00 | Denoise: 1.00 | Flow Shift (multiplier=1.0): 3.00"
    _, json_nag_act, _ = _exec_telemetry(
        "Full Audit Report (Markdown)",
        "NAG Real Active Test",
        info_1=t_ksamp_cfg1,
        info_2=t_nag_real_active,
    )
    data_nag_act = json.loads(json_nag_act)
    assert data_nag_act["extracted_telemetry"]["nag_active"] is True, "Expected real NAG Active string to be recognized as active"
    assert data_nag_act["extracted_telemetry"]["nag_scale"] == 3.5, f"Expected nag_scale 3.5, got {data_nag_act['extracted_telemetry']['nag_scale']}"
    assert data_nag_act["extracted_telemetry"]["nag_tau"] == 2.5, f"Expected nag_tau 2.5, got {data_nag_act['extracted_telemetry']['nag_tau']}"
    assert not any("without Anima Attention Guidance" in iss["message"] for iss in data_nag_act["diagnostics"]["issues"]), \
        "CFG 1.0 paired with active real NAG string must NOT raise Low CFG warning"

    t_nag_real_bypassed = "HaDeS NAG: Bypassed (not an Anima model; only_anima=True)."
    _, json_nag_byp, _ = _exec_telemetry(
        "Full Audit Report (Markdown)",
        "NAG Real Bypassed Test",
        info_1=t_ksamp_cfg1,
        info_2=t_nag_real_bypassed,
    )
    data_nag_byp = json.loads(json_nag_byp)
    assert data_nag_byp["extracted_telemetry"]["nag_active"] is False, "Expected real NAG Bypassed string to be recognized as inactive"
    assert any("without Anima Attention Guidance" in iss["message"] for iss in data_nag_byp["diagnostics"]["issues"]), \
        "CFG 1.0 paired with bypassed NAG must raise Low CFG warning"

    print("[OK] Test 22: HaDeS Anima Suite Telemetry (Multi-Stream Aggregation, Diagnostics & Health Scoring, JSON & Formats) verified")


def test_23_anima_model_saver():
    from safetensors import safe_open

    saver = hades.HaDeSAnimaModelSaver()

    # Create synthetic Anima ModelPatcher
    sd = {
        "diffusion_model.blocks.0.cross_attn.q_proj.weight": torch.randn(64, 64, dtype=torch.float32),
        "diffusion_model.blocks.0.self_attn.q_proj.weight": torch.randn(64, 64, dtype=torch.float32),
        "diffusion_model.llm_adapter.blocks.0.cross_attn.q_proj.weight": torch.randn(32, 32, dtype=torch.float32),
    }
    dummy_model = DummyModelPatcher(sd)
    # A merge patch that only exists on the patcher (dynamic VRAM never writes it into the raw weights)
    merged_w = torch.full((64, 64), 0.25)
    dummy_model.add_patches({"diffusion_model.blocks.0.self_attn.q_proj.weight": ("set", (merged_w,))})

    test_prefix_base = f"hades_test_saver_{int(time.time()*1000)}"
    created_files = []
    # The dummy patcher is not loadable by the real model manager; weight baking is emulated by model_state_dict_for_saving
    orig_load_models_gpu = comfy.model_management.load_models_gpu
    comfy.model_management.load_models_gpu = lambda models, **kw: None

    def _exec_saver(*args, **kwargs):
        res = saver.save_anima_model(*args, **kwargs)
        if isinstance(res, dict) and "result" in res:
            return res["result"]
        return res

    try:
        # Case 1: Native ComfyUI (MiniTrainDIT) + bfloat16 + metadata=True
        prefix_1 = f"{test_prefix_base}_c1"
        out_m, out_path, out_info = _exec_saver(
            model=dummy_model,
            filename_prefix=prefix_1,
            save_format="Native ComfyUI (MiniTrainDIT)",
            precision="bfloat16 (Original Master)",
            llm_adapter_mode="Embed in Checkpoint (Full)",
            include_metadata=True,
            custom_model_title="Anima Test Master",
            custom_author="HaDeS Architect",
        )
        created_files.append(out_path)
        assert out_m is dummy_model, "ModelSaver must return input model as pass-through"
        assert os.path.exists(out_path), f"Saved checkpoint missing: {out_path}"
        assert "Native ComfyUI" in out_info
        assert "bfloat16" in out_info

        # Verify saved safetensors keys and metadata
        with safe_open(out_path, framework="pt") as f:
            c1_keys = f.keys()
            meta = f.metadata() or {}
            # Native layout must be prefix-free so the stock UNETLoader detects it
            assert "blocks.0.cross_attn.q_proj.weight" in c1_keys
            assert "llm_adapter.blocks.0.cross_attn.q_proj.weight" in c1_keys
            assert not any(k.startswith("diffusion_model.") for k in c1_keys)
            assert meta.get("modelspec.architecture") == "anima/mini_train_dit"
            assert meta.get("modelspec.title") == "Anima Test Master"
            assert meta.get("modelspec.author") == "HaDeS Architect"
            t_sample = f.get_tensor("blocks.0.cross_attn.q_proj.weight")
            assert t_sample.dtype == torch.bfloat16
            baked = f.get_tensor("blocks.0.self_attn.q_proj.weight")
            assert torch.allclose(baked.float(), merged_w), "Saver must bake merge/LoRA patches into the saved weights"

        # Case 2: Diffusers (HuggingFace / Trainer) + float32 + include_metadata=False
        prefix_2 = f"{test_prefix_base}_c2"
        _, out_path2, out_info2 = _exec_saver(
            model=dummy_model,
            filename_prefix=prefix_2,
            save_format="Diffusers (HuggingFace / Trainer)",
            precision="float32",
            llm_adapter_mode="Embed in Checkpoint (Full)",
            include_metadata=False,
        )
        created_files.append(out_path2)
        assert os.path.exists(out_path2)
        assert "Diffusers" in out_info2
        with safe_open(out_path2, framework="pt") as f:
            c2_keys = f.keys()
            meta2 = f.metadata() or {}
            assert len(meta2) == 0, f"Expected empty metadata when include_metadata=False, got {meta2}"
            assert "transformer_blocks.0.attn2.to_q.weight" in c2_keys
            assert "text_conditioner.blocks.0.cross_attn.q_proj.weight" in c2_keys
            t2_sample = f.get_tensor("transformer_blocks.0.attn2.to_q.weight")
            assert t2_sample.dtype == torch.float32

        # Case 3: FP8 E4M3FN casts linear weights only
        prefix_3 = f"{test_prefix_base}_c3"
        _, out_path3, out_info3 = _exec_saver(
            model=dummy_model,
            filename_prefix=prefix_3,
            save_format="Native ComfyUI (MiniTrainDIT)",
            precision="fp8_e4m3fn (ComfyUI Native FP8)",
            llm_adapter_mode="Embed in Checkpoint (Full)",
            include_metadata=True,
        )
        created_files.append(out_path3)
        with safe_open(out_path3, framework="pt") as f:
            assert f.get_tensor("blocks.0.cross_attn.q_proj.weight").dtype == torch.float8_e4m3fn
            assert not any(k.endswith(".scale") for k in f.keys())
            stored = f.get_tensor("blocks.0.cross_attn.q_proj.weight")
        # and a model that is already fp8 is saved again as it is
        fp8_model = DummyModelPatcher({"diffusion_model.blocks.0.cross_attn.q_proj.weight": stored})
        fp8_model.model_state_dict_for_saving = lambda *a: {"blocks.0.cross_attn.q_proj.weight": stored}
        _, path, _ = _exec_saver(model=fp8_model, filename_prefix=f"{test_prefix_base}_c4", precision="fp8_e4m3fn (ComfyUI Native FP8)")
        created_files.append(path)
        with safe_open(path, framework="pt") as f:
            assert torch.equal(f.get_tensor("blocks.0.cross_attn.q_proj.weight").float(), stored.float())

        # Case 5: Strip LLM Adapter
        prefix_5 = f"{test_prefix_base}_c5"
        _, out_path5, _ = _exec_saver(
            model=dummy_model,
            filename_prefix=prefix_5,
            save_format="Native ComfyUI (MiniTrainDIT)",
            precision="bfloat16 (Original Master)",
            llm_adapter_mode="Strip (Pure DiT)",
            include_metadata=True,
        )
        created_files.append(out_path5)
        with safe_open(out_path5, framework="pt") as f:
            c5_keys = list(f.keys())
            assert not any("llm_adapter" in k for k in c5_keys), "Strip mode must remove all llm_adapter keys"

        # Case 6: Export Adapter Separately
        prefix_6 = f"{test_prefix_base}_c6"
        _, out_path6, out_info6 = _exec_saver(
            model=dummy_model,
            filename_prefix=prefix_6,
            save_format="Native ComfyUI (MiniTrainDIT)",
            precision="bfloat16 (Original Master)",
            llm_adapter_mode="Export Adapter Separately",
            include_metadata=True,
        )
        created_files.append(out_path6)
        adapter_path = out_path6.replace(".safetensors", "_adapter.safetensors")
        created_files.append(adapter_path)
        assert os.path.exists(adapter_path), f"Companion adapter file missing: {adapter_path}"
        with safe_open(adapter_path, framework="pt") as f:
            ad_keys = list(f.keys())
            assert "blocks.0.cross_attn.q_proj.weight" in ad_keys
            assert not any(k.startswith("llm_adapter.") for k in ad_keys)
        for precision, dtype in (("float32", torch.float32), ("fp8_e4m3fn", torch.float8_e4m3fn)):
            choice = next(p for p in hades.HaDeSAnimaModelSaver.INPUT_TYPES()["required"]["precision"][0] if precision in p)
            _, path, _ = _exec_saver(model=dummy_model, filename_prefix=f"{test_prefix_base}_c7_{precision}", precision=choice, llm_adapter_mode="Export Adapter Separately")
            created_files += [path, path.replace(".safetensors", "_adapter.safetensors")]
            with safe_open(created_files[-1], framework="pt") as f:
                assert f.get_tensor("blocks.0.cross_attn.q_proj.weight").dtype == dtype, precision

    finally:
        comfy.model_management.load_models_gpu = orig_load_models_gpu
        for p in created_files:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass

    print("[OK] Test 23: HaDeS Anima Model Saver (Patch baking, prefix-free Native, Diffusers, FP8, Metadata ON/OFF, Adapter Separation) verified")


def test_24_silent_bug_regressions():
    ks_mod = hades.anima_ksampler_nodes

    # Multi-pass seeds must stay inside torch.manual_seed's uint64 range at the max seed
    max_seed = 0xffffffffffffffff
    assert ks_mod._pass_seed(max_seed, 1) == 0 and ks_mod._pass_seed(max_seed, 2) == 1
    torch.manual_seed(ks_mod._pass_seed(max_seed, 2))
    assert ks_mod._pass_seed(41, 1) == 42

    # clamp_outliers scrubs NaN/Inf AND still clamps the remaining >10 sigma outliers of the same tensor
    t = torch.linspace(-1.0, 1.0, 4096)
    t[0] = float("nan")
    t[40] = 1000.0
    out, stats = hades.canonicalize_anima_lora_sd({"lora_unet_blocks_0_mlp_layer1.lora_up.weight": t}, clamp_outliers=True)
    v = next(iter(out.values()))
    assert torch.isfinite(v).all() and float(v.abs().max()) < 1000.0 and stats["clamped_tensors"] == 1

    # JSON recipes without known keys fail with a JSON-specific message instead of the CSV count error
    try:
        hades.parse_recipe_override('{"foo": 1}', hades.HaDeSAnimaModelBlockMerger.GROUP_MAP)
        raise AssertionError("Expected ValueError")
    except ValueError as e:
        assert "predicted_ratios_34" in str(e)

    print("[OK] Test 24: Silent bug regressions (seed wrap, NaN+outlier clamp, recipe JSON error) verified")


def test_25_info_meta_contract():
    import ast
    import json

    # 1. Static contract: every node (except Telemetry itself) emits HADES_META through format_info,
    #    with a known node id and exactly the schema keys.
    schema = hades.HADES_META_SCHEMA
    node_classes = {cls.__name__ for cls in hades.NODE_CLASS_MAPPINGS.values()}
    covered = set()
    seen_ids = set()
    for fname in ("__init__.py", "anima_pipeline_nodes.py", "anima_ksampler_nodes.py", "anima_loader_nodes.py", "anima_multi_lora_nodes.py"):
        tree = ast.parse(open(os.path.join(PKG_DIR, fname), encoding="utf-8").read())
        for cls in (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in node_classes):
            for call in (n for n in ast.walk(cls) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "format_info"):
                node_id = call.args[1].value
                keys = {kw.arg for kw in call.keywords}
                assert node_id in schema, f"{cls.name}: unknown HADES_META node id {node_id!r}"
                assert keys == set(schema[node_id]), f"{cls.name}/{node_id}: keys {sorted(keys)} != schema {sorted(schema[node_id])}"
                covered.add(cls.name)
                seen_ids.add(node_id)
    missing = node_classes - covered - {"HaDeSAnimaSuiteTelemetry", "HaDeSAnimaSamplerMetadata", "HaDeSAnimaPromptBoard", "HaDeSAnimaPromptInterpreter", "HaDeSAnimaPromptPreview", "HaDeSAnimaImageSaver", "HaDeSAnimaImageStart", "HaDeSAnimaDetailer", "HaDeSAnimaImageCompare"}
    assert not missing, f"Nodes without a HADES_META trailer: {sorted(missing)}"
    assert seen_ids == set(schema), f"Schema ids never emitted: {sorted(set(schema) - seen_ids)}"

    # 2. Round trip: the trailer is the last line, valid JSON, and invisible in the human text
    info = hades.format_info("Human readable | Flow Shift: 9.99", "model_loader", flow_shift=2.0, n_dit=28, n_adapter=6, has_adapter=True)
    meta = hades.parse_info_meta(info)
    assert meta == {"node": "model_loader", "flow_shift": 2.0, "n_dit": 28, "n_adapter": 6, "has_adapter": True}
    assert hades.anima_pipeline_nodes.strip_info_meta(info) == "Human readable | Flow Shift: 9.99"
    assert hades.parse_info_meta("legacy text without trailer") is None
    assert hades.parse_info_meta("x\nHADES_META {broken") is None

    # 3. Telemetry reads values from the trailer, not from the prose: the text above says 9.99,
    #    the trailers say 2.0 vs 4.5, and the divergence must be reported with the trailer values.
    ks = hades.format_info("free text without keywords", "ksampler", width=1000, height=1024, steps=20, cfg=1.0,
                           flow_shift=4.5, sampler="euler", scheduler="normal")
    nag = hades.format_info("free text", "nag", active=True, scale=3.0, alpha=0.35, tau=2.5, start=0.0, end=0.65)
    lora = hades.format_info("Protect Adapter: True (prose says protected)", "lora_remapper",
                             protect_adapter=False, remapped_keys=0, stripped_adapter_keys=0)
    shield = hades.format_info("free text", "corner_shield", mode="Mask Only (No Pixel Modification)", detected=["BR (HF=0.050)"])
    res = hades.HaDeSAnimaSuiteTelemetry().audit_telemetry(
        "JSON Raw Data", "contract", info_1=info, info_2=ks, info_3=nag, info_4=lora, info_5=shield
    )["result"]
    data = json.loads(res[1])
    t = data["extracted_telemetry"]
    assert t["model_shift"] == 2.0 and t["sampler_shift"] == 4.5 and t["sampler_cfg"] == 1.0
    assert t["nag_active"] is True and t["nag_scale"] == 3.0
    assert t["resolution"] == "1000x1024px" and t["llm_adapter_safe"] is False
    assert t["corner_status"] == "BR (HF=0.050)"
    messages = [i["message"] for i in data["diagnostics"]["issues"]]
    assert any("Model Loader configured Shift=2.00" in m and "Shift=4.50" in m for m in messages)
    assert any("not on Anima's 16px grid" in m for m in messages)
    assert not any("HADES_META" in item for items in data["streams_by_category"].values() for item in items)

    # A loader left at Anima's own 3 is no choice to compare: a turbo LoRA's shift in the KSampler must not warn
    default_loader = hades.format_info("x", "model_loader", flow_shift=3.0, n_dit=28, n_adapter=6, has_adapter=True)
    data_turbo = json.loads(hades.HaDeSAnimaSuiteTelemetry().audit_telemetry("JSON Raw Data", "turbo", info_1=default_loader, info_2=ks)["result"][1])
    assert not any("Flow Shift Divergence" in i["message"] for i in data_turbo["diagnostics"]["issues"])

    # 16px is Anima's real grid (8x VAE x 2x2 patches): 1008 is 16- but not 32-aligned and must not warn
    ks16 = hades.format_info("free text", "ksampler", width=1008, height=1008, steps=20, cfg=4.5,
                             flow_shift=3.0, sampler="euler", scheduler="normal")
    data16 = json.loads(hades.HaDeSAnimaSuiteTelemetry().audit_telemetry("JSON Raw Data", "grid", info_1=ks16)["result"][1])
    assert not any("16px grid" in i["message"] for i in data16["diagnostics"]["issues"])
    print("[OK] Test 25: HADES_META info contract (all nodes, schema keys, round trip, Telemetry reads trailers not prose) verified")


def test_26_lora_extractor():
    import tempfile
    from safetensors import safe_open

    torch.manual_seed(0)
    base_sd = {
        "diffusion_model.blocks.0.self_attn.q_proj.weight": torch.randn(64, 48),
        "diffusion_model.blocks.0.mlp.layer1.weight": torch.randn(96, 64),
        "diffusion_model.blocks.0.self_attn.q_norm.weight": torch.ones(16),
        "diffusion_model.final_layer.linear.bias": torch.zeros(32),
        "diffusion_model.llm_adapter.blocks.0.self_attn.q_proj.weight": torch.randn(32, 32),
    }
    delta = torch.randn(64, 4) @ torch.randn(4, 48)  # exact rank 4
    tuned_sd = {k: v.clone() for k, v in base_sd.items()}
    tuned_sd["diffusion_model.blocks.0.self_attn.q_proj.weight"] += delta
    tuned_sd["diffusion_model.blocks.0.self_attn.q_norm.weight"] += 0.1
    tuned_sd["diffusion_model.final_layer.linear.bias"] += 0.5
    tuned_sd["diffusion_model.llm_adapter.blocks.0.self_attn.q_proj.weight"] += 1.0
    base, tuned = DummyModelPatcher(base_sd), DummyModelPatcher(tuned_sd)

    orig_load_models_gpu = comfy.model_management.load_models_gpu
    comfy.model_management.load_models_gpu = lambda models, **kw: None
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            ex = hades.HaDeSAnimaLoraExtractor()
            ex.output_dir = tmpdir
            path, info = ex.extract_lora(tuned, base, 8, "../escape/extracted")
            assert os.path.dirname(path) == os.path.abspath(tmpdir), "export name must stay inside the LoRA folder"
            meta = hades.parse_info_meta(info)
            assert meta["node"] == "lora_extractor" and meta["layers"] == 1 and meta["energy_kept"] > 0.999
            with safe_open(path, framework="pt") as f:
                keys = set(f.keys())
                pfx = "diffusion_model.blocks.0.self_attn.q_proj"
                up, down = f.get_tensor(f"{pfx}.lora_up.weight").float(), f.get_tensor(f"{pfx}.lora_down.weight").float()
                alpha = float(f.get_tensor(f"{pfx}.alpha"))
                assert up.shape == (64, 8) and down.shape == (8, 48)
                assert torch.allclose(up @ down * (alpha / up.shape[1]), delta, atol=0.05), "LoRA must reproduce tuned - base"
                assert torch.allclose(f.get_tensor("diffusion_model.blocks.0.self_attn.q_norm.diff").float(), torch.full((16,), 0.1), atol=1e-2)
                assert torch.allclose(f.get_tensor("diffusion_model.final_layer.linear.diff_b").float(), torch.full((32,), 0.5), atol=1e-2)
            assert not any("mlp.layer1" in k for k in keys), "identical layers must be skipped"
            assert not any("llm_adapter" in k for k in keys), "llm_adapter is kept from base by default"

            path2, _ = ex.extract_lora(tuned, base, 8, "extracted", include_llm_adapter=True)
            assert path2 != path
            with safe_open(path2, framework="pt") as f:
                assert "diffusion_model.llm_adapter.blocks.0.self_attn.q_proj.lora_up.weight" in f.keys()

            try:
                ex.extract_lora(base, base, 8, "same")
                raise AssertionError("identical models must raise")
            except ValueError as e:
                assert "identical" in str(e)
    finally:
        comfy.model_management.load_models_gpu = orig_load_models_gpu
    print("[OK] Test 26: HaDeSAnimaLoraExtractor (SVD reconstruction, 1D / bias diffs, adapter toggle, path containment) verified")


def test_27_lora_block_weight():
    sd = {f"diffusion_model.blocks.{i}.self_attn.q_proj.weight": torch.zeros(8, 8) for i in range(28)}
    sd["diffusion_model.final_layer.linear.weight"] = torch.zeros(8, 8)
    m = DummyModelPatcher(sd)
    c = DummyCLIP({"transformer.model.layers.0.self_attn.q_proj.weight": torch.zeros(4, 4)})
    fake = {k: ("diff", (torch.ones(8, 8),)) for k in ("diffusion_model.blocks.2.self_attn.q_proj.weight",
                                                       "diffusion_model.blocks.12.self_attn.q_proj.weight",
                                                       "diffusion_model.blocks.25.self_attn.q_proj.weight",
                                                       "diffusion_model.final_layer.linear.weight")}
    fake["transformer.model.layers.0.self_attn.q_proj.weight"] = ("diff", (torch.ones(4, 4),))

    orig_loader = hades.load_anima_lora_patches
    hades.load_anima_lora_patches = lambda name, model, clip, protect_llm_adapter=True: (fake, "")
    try:
        node = hades.HaDeSAnimaLoraBlockWeight()
        new_m, new_c, info = node.apply_block_weight(m, "x.safetensors", 0.8, 1.0, 1.0, 0.5, 1.0, 1.0, 0.0, 2.0, clip=c, strength_clip=0.6)
    finally:
        hades.load_anima_lora_patches = orig_loader

    strength = lambda k: [p[0] for p in new_m.patches.get(k, [])]
    assert strength("diffusion_model.blocks.2.self_attn.q_proj.weight") == [0.8]
    assert strength("diffusion_model.blocks.12.self_attn.q_proj.weight") == [0.4], "blocks 10-14 weight 0.5 x strength 0.8"
    assert strength("diffusion_model.blocks.25.self_attn.q_proj.weight") == [], "weight 0 must not add a patch"
    assert strength("diffusion_model.final_layer.linear.weight") == [1.6], "non-block layers use other_layers"
    assert not m.patches, "input model must stay unpatched"
    assert [p[0] for p in new_c.patcher.patches["transformer.model.layers.0.self_attn.q_proj.weight"]] == [0.6]
    meta = hades.parse_info_meta(info)
    assert meta["node"] == "lora_block_weight" and meta["weights"] == [1.0, 1.0, 0.5, 1.0, 1.0, 0.0]
    print("[OK] Test 27: HaDeSAnimaLoraBlockWeight (per-group strength, zero groups skipped, other layers, CLIP strength) verified")


def test_28_lora_resize():
    from safetensors import safe_open

    torch.manual_seed(0)
    # rank-16 LoRA whose delta has an exact rank-4 core, plus a diff key and a LoHa-style key that must pass through
    pfx = "diffusion_model.blocks.0.self_attn.q_proj"
    core_u, core_d = torch.randn(64, 4), torch.randn(4, 48)
    mix = torch.randn(4, 16)
    up = core_u @ mix
    down = torch.linalg.pinv(mix) @ core_d
    lora = {
        f"{pfx}.lora_up.weight": up, f"{pfx}.lora_down.weight": down, f"{pfx}.alpha": torch.tensor(8.0),
        "diffusion_model.blocks.0.self_attn.q_norm.diff": torch.ones(16),
        "diffusion_model.blocks.1.mlp.layer1.hada_w1_a": torch.ones(4, 4),
    }
    delta = up @ down * (8.0 / 16)

    with tempfile.TemporaryDirectory() as tmpdir:
        safetensors.torch.save_file(lora, os.path.join(tmpdir, "src.safetensors"))
        orig_get_full_path = folder_paths.get_full_path_or_raise
        folder_paths.get_full_path_or_raise = lambda folder, name: os.path.join(tmpdir, name)
        try:
            node = hades.HaDeSAnimaLoraResize()
            node.output_dir = tmpdir
            path, info = node.resize_lora("src.safetensors", 4, "src")
            assert os.path.basename(path) == "src_001.safetensors", "must never overwrite the source LoRA"
            meta = hades.parse_info_meta(info)
            assert meta["node"] == "lora_resize" and meta["layers"] == 1 and meta["energy_kept"] > 0.999
            with safe_open(path, framework="pt") as f:
                new_up, new_down = f.get_tensor(f"{pfx}.lora_up.weight"), f.get_tensor(f"{pfx}.lora_down.weight")
                alpha = float(f.get_tensor(f"{pfx}.alpha"))
                assert new_up.shape == (64, 4) and new_down.shape == (4, 48)
                assert torch.allclose(new_up @ new_down * (alpha / 4), delta, atol=1e-3), "resized LoRA must keep the same delta"
                assert "diffusion_model.blocks.0.self_attn.q_norm.diff" in f.keys()
                assert "diffusion_model.blocks.1.mlp.layer1.hada_w1_a" in f.keys(), "unsupported formats pass through"

            # dynamic: a 0.5 energy target picks fewer than 4 components for this layer
            path2, info2 = node.resize_lora("src.safetensors", 16, "dyn", dynamic_energy=0.5)
            with safe_open(path2, framework="pt") as f:
                assert f.get_tensor(f"{pfx}.lora_down.weight").shape[0] < 4
            assert hades.parse_info_meta(info2)["energy_kept"] >= 0.5
        finally:
            folder_paths.get_full_path_or_raise = orig_get_full_path
    print("[OK] Test 28: HaDeSAnimaLoraResize (exact rank reduction, dynamic energy, pass-through keys, source protection) verified")


def test_29_artist_character_picker():
    import json

    pipe = hades.anima_pipeline_nodes
    node = pipe.HaDeSAnimaArtistCharacterPicker()

    artist, character, info = node.pick("hammer_(sunset_beach):1.2, dairi, qp:flapper", "firefly_(honkai:_star_rail)", "honkai:_star_rail", 0, 200, 0)["result"]
    assert artist == r"(@hammer \(sunset beach\):1.2), @dairi, @qp:flapper", artist
    assert character == r"firefly \(honkai: star rail\), honkai: star rail", character
    meta = hades.parse_info_meta(info)
    assert meta["node"] == "artist_picker" and meta["random_artists"] == 0

    # Prompt Studio keeps picker output unchanged, and now escapes raw artist parentheses too
    assert [pipe._normalize_artist_entry(a) for a in artist.split(", ")] == artist.split(", ")
    assert pipe._normalize_character_entry(character) == character.split(", ")
    assert pipe._normalize_artist_entry("hammer_(sunset_beach)") == r"@hammer \(sunset beach\)"

    # Weighted character / series: (tag:w) survives Prompt Studio instead of being escaped into literal text
    _, wchar, _ = node.pick("", "firefly_(honkai:_star_rail):1.3", "honkai:_star_rail:0.8", 0, 200, 0)["result"]
    assert wchar == r"(firefly \(honkai: star rail\):1.3), (honkai: star rail:0.8)", wchar
    assert pipe._normalize_character_entry(wchar) == wchar.split(", ")
    assert pipe._normalize_character_entry("(hakurei_reimu:1.2)") == ["(hakurei reimu:1.2)"]

    # Catalog tags ending in ':digits' are names, not weights ('reverse:1999' must not become weight 1999)
    a, c, _ = node.pick("7:08, re:1:1.2", "", "reverse:1999", 0, 200, 0)["result"]
    assert a == "@7:08, (@re:1:1.2)" and c == "reverse:1999", (a, c)
    _, c, _ = node.pick("", "", "reverse:1999:0.8", 0, 200, 0)["result"]
    assert c == "(reverse:1999:0.8)", c

    # Random artists: deterministic per seed, above the post threshold, never repeating a chosen one
    with open(os.path.join(pipe._CATALOG_DIR, "anima_artists.json"), encoding="utf-8") as f:
        catalog = json.load(f)
    counts = dict(zip(catalog["tags"], catalog["counts"]))
    a1, _, i1 = node.pick("dairi", "", "", 3, 2000, 42)["result"]
    a2, _, _ = node.pick("dairi", "", "", 3, 2000, 42)["result"]
    a3, _, _ = node.pick("dairi", "", "", 3, 2000, 43)["result"]
    drawn = hades.parse_info_meta(i1)["artists"][1:]
    assert a1 == a2 and a1 != a3 and len(drawn) == 3
    assert all(counts[t] >= 2000 and t != "dairi" for t in drawn)
    assert len(catalog["tags"]) > 80000 and catalog["counts"] == sorted(catalog["counts"], reverse=True)
    print("[OK] Test 29: HaDeSAnimaArtistCharacterPicker (escaping, weights, Prompt Studio round trip, seeded random) verified")


def test_30_audit_regressions():
    import json
    from safetensors import safe_open

    # 1. Mergers refuse quantized (int8 / ConvRot) weights instead of silently leaving them out of the merge
    sd_f = {"diffusion_model.blocks.0.self_attn.q_proj.weight": torch.randn(8, 8)}
    sd_q = {"diffusion_model.blocks.0.self_attn.q_proj.weight": torch.randint(-127, 127, (8, 8), dtype=torch.int8)}
    for call in (lambda: hades.apply_model_block_merge(DummyModelPatcher(sd_q), DummyModelPatcher(sd_f), [0.5] * 34, 0.5),
                 lambda: hades.HaDeSAnimaPredictiveModelMerger().predictive_merge(DummyModelPatcher(sd_f), DummyModelPatcher(sd_q), "Balanced Geometric Fusion", 0.5, 1.0)):
        try:
            call()
            raise AssertionError("quantized weights must raise")
        except ValueError as e:
            assert "quantized" in str(e)
    # also when only the model that gives the structure is quantized
    q, f = DummyModelPatcher(sd_q), DummyModelPatcher(sd_f)
    clip = lambda patcher: types.SimpleNamespace(patcher=patcher, clone=lambda: clip(patcher))
    for call in (lambda: hades.HaDeSAnimaMultiModelMerger().merge_models(f, f, "TIES", 0.5, 1.0, 0, 1.0, 1.0, base_model=q),
                 lambda: hades.HaDeSAnimaCLIPBlockMerger().merge_clips(clip(q), clip(f), 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)):
        try:
            call()
            raise AssertionError("a quantized anchor must raise")
        except ValueError as e:
            assert "quantized" in str(e), e

    # 2. Picker seed defaults to fixed (randomize re-ran the whole downstream graph every queue); listed artists are never redrawn
    seed_opts = hades.anima_pipeline_nodes.HaDeSAnimaArtistCharacterPicker.INPUT_TYPES()["required"]["seed"][1]
    assert seed_opts.get("control_after_generate") == "fixed"
    with open(os.path.join(hades.anima_pipeline_nodes._CATALOG_DIR, "anima_artists.json"), encoding="utf-8") as f:
        top = json.load(f)["tags"][:3]
    listed = ", ".join(["@" + top[0].replace("_", " "), top[1].replace("_", " ") + ":1.1", top[2]])
    for seed in range(20):
        _, _, info = hades.anima_pipeline_nodes.HaDeSAnimaArtistCharacterPicker().pick(listed, "", "", 4, 100000, seed)["result"]
        drawn = hades.parse_info_meta(info)["artists"][3:]
        assert not set(drawn) & set(top), f"seed {seed} redrew a listed artist: {drawn}"

    # 3. Telemetry: LoRA Block Weight counts for adapter protection; no LoRA at all is null, not unsafe
    tel = hades.HaDeSAnimaSuiteTelemetry()
    bw = hades.format_info("x", "lora_block_weight", lora="a.safetensors", strength_model=1.0, weights=[1.0] * 6, other_layers=1.0, protect_adapter=False)
    data = json.loads(tel.audit_telemetry("JSON Raw Data", "bw", info_1=bw)["result"][1])
    assert data["extracted_telemetry"]["llm_adapter_safe"] is False
    assert any("strip_llm_adapter" in i["message"] for i in data["diagnostics"]["issues"])
    ks = hades.format_info("x", "ksampler", width=1024, height=1024, steps=20, cfg=4.5, flow_shift=3.0, sampler="euler", scheduler="normal")
    data = json.loads(tel.audit_telemetry("JSON Raw Data", "none", info_1=ks)["result"][1])
    assert data["extracted_telemetry"]["llm_adapter_safe"] is None

    # 4. LoRA Resize passes DoRA layers through unchanged
    pfx = "diffusion_model.blocks.0.self_attn.q_proj"
    lora = {f"{pfx}.lora_up.weight": torch.randn(16, 8), f"{pfx}.lora_down.weight": torch.randn(8, 12), f"{pfx}.dora_scale": torch.ones(16, 1),
            "diffusion_model.blocks.1.mlp.layer1.lora_up.weight": torch.randn(16, 8), "diffusion_model.blocks.1.mlp.layer1.lora_down.weight": torch.randn(8, 12)}
    with tempfile.TemporaryDirectory() as tmpdir:
        safetensors.torch.save_file(lora, os.path.join(tmpdir, "dora.safetensors"))
        orig_get_full_path = folder_paths.get_full_path_or_raise
        folder_paths.get_full_path_or_raise = lambda folder, name: os.path.join(tmpdir, name)
        try:
            node = hades.HaDeSAnimaLoraResize()
            node.output_dir = tmpdir
            path, _ = node.resize_lora("dora.safetensors", 4, "dora_out")
            with safe_open(path, framework="pt") as f:
                assert f.get_tensor(f"{pfx}.lora_down.weight").shape[0] == 8, "DoRA layer must not be resized"
                assert f.get_tensor("diffusion_model.blocks.1.mlp.layer1.lora_down.weight").shape[0] == 4
        finally:
            folder_paths.get_full_path_or_raise = orig_get_full_path

    # 5. Flow shift clone: single path keeps the model's own sampling object type / multiplier and leaves the original untouched
    m = DummyModelPatcher({"blocks.0.weight": torch.ones(2, 2)})
    m.add_object_patch("model_sampling", DummyModelSampling(shift=3.0, multiplier=1000.0))
    ms = hades.clone_model_with_anima_shift(m, 4.0).get_model_object("model_sampling")
    assert isinstance(ms, DummyModelSampling) and ms.shift == 4.0 and ms.multiplier == 1000.0
    assert m.get_model_object("model_sampling").shift == 3.0
    print("[OK] Test 30: audit regressions (quantized merge guard, picker seed / dedupe, Telemetry adapter flags, Resize DoRA, shift clone) verified")


def test_31_sampler_metadata():
    m = DummyModelPatcher({"blocks.0.weight": torch.ones(8, 8)})
    m.add_object_patch("model_sampling", DummyModelSampling(shift=3.0, multiplier=1.0))
    reader = hades.HaDeSAnimaSamplerMetadata()
    lat_in = {"samples": torch.zeros(1, 16, 64, 64)}
    orig_sample = comfy.sample.sample
    comfy.sample.sample = lambda model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, **kw: latent_image
    try:
        # 1. A profile overrides the widgets: metadata reports what was sampled, not what the widgets say
        _, _, info = hades.HaDeSAnimaKSampler().sample_anima(m, [], [], lat_in, "Anima Turbo", 1234, 32, 4.5, "er_sde", "beta", 0.8, 0.0)
        out = reader.read_metadata(info)
        assert out["result"] == (1234, 10, 1.0, "euler", "normal", 1.0)
        assert out["ui"]["settings"] == [list(out["result"])]

        _, _, info = hades.HaDeSAnimaKSampler().sample_anima(m, [], [], lat_in, "Manual", 7, 20, 4.2, "er_sde", "anima_beta57", 0.65, 0.0)
        assert reader.read_metadata(info)["result"] == (7, 20, 4.2, "er_sde", "anima_beta57", 0.65)

        # 2. Dual-Pass reports pass 1 (the pass that generates the image)
        _, _, _, info = hades.HaDeSAnimaDualPassKSampler().sample_dual_pass(
            m, [], [], lat_in, "Manual (Use Widget Settings)", 99,
            28, 4.5, "er_sde", "normal", 1.0, 0.0,
            "Latent 16ch Variance-Preserving Bicubic", 1.5,
            16, 4.0, "euler", "anima_beta57", 0.42, 0.0,
        )
        assert reader.read_metadata(info)["result"] == (99, 28, 4.5, "er_sde", "normal", 1.0)
    finally:
        comfy.sample.sample = orig_sample

    # 3. Any other info string fails clearly instead of saving made-up metadata
    lat_info = hades.format_info("x", "latent", width=1024, height=1024, batch=1)
    for bad in ("plain text", lat_info):
        try:
            reader.read_metadata(bad)
            raise AssertionError("non-KSampler info must raise")
        except ValueError as e:
            assert "KSampler" in str(e)
    print("[OK] Test 31: Sampler Metadata (profile-applied values, Dual-Pass pass 1, foreign info rejected) verified")


def test_32_multi_model_merger():
    mm = hades.multi_merge_tensor
    zero = torch.zeros(4)

    # TIES by hand: density 0.5 keeps the 2 largest entries of each task vector (ties at the cut keep the first),
    # the sign is elected from the sum, only agreeing entries are averaged
    t1 = torch.tensor([3.0, -1.0, 0.5, 2.0])
    t2 = torch.tensor([-2.0, -1.0, 0.1, 1.0])
    assert torch.equal(mm("TIES", zero, [t1, t2], (1.0, 1.0), 0.5, 1.0), torch.tensor([3.0, -1.0, 0.0, 2.0]))
    # density 1.0: plain sign consensus (entry 0: +3 vs -2 -> +, only 3 agrees)
    assert torch.allclose(mm("TIES", zero, [t1, t2], (1.0, 1.0), 1.0, 1.0), torch.tensor([3.0, -1.0, 0.3, 1.5]))

    # Task Arithmetic: base + scale * weighted average of the task vectors
    base = torch.tensor([1.0, 1.0, 1.0, 1.0])
    out = mm("Task Arithmetic", base, [base + t1, base + t2], (1.0, 3.0), 1.0, 2.0)
    assert torch.allclose(out, base + 2.0 * (t1 + 3.0 * t2) / 4.0)

    # DARE: density 1.0 drops nothing (= Task Arithmetic); same seed -> same mask; expectation preserved
    gens = lambda seed: [torch.Generator().manual_seed(seed + i) for i in range(2)]
    big1, big2 = torch.randn(20000), torch.randn(20000)
    assert torch.allclose(mm("DARE", zero.new_zeros(20000), [big1, big2], (1.0, 1.0), 1.0, 1.0, gens(1)), (big1 + big2) / 2)
    d_a = mm("DARE", zero.new_zeros(20000), [big1, big2], (1.0, 1.0), 0.3, 1.0, gens(5))
    assert torch.equal(d_a, mm("DARE", zero.new_zeros(20000), [big1, big2], (1.0, 1.0), 0.3, 1.0, gens(5)))
    assert not torch.equal(d_a, mm("DARE", zero.new_zeros(20000), [big1, big2], (1.0, 1.0), 0.3, 1.0, gens(6)))
    kept = (mm("DARE", zero.new_zeros(20000), [big1, big1], (1.0, 1.0), 0.3, 1.0, gens(9)) != 0).float().mean().item()
    assert 0.45 < kept < 0.55, kept  # each of 2 masks keeps 30%: 1 - 0.7^2 = 51% of entries survive in at least one
    assert abs(d_a.mean().item() - ((big1 + big2) / 2).mean().item()) < 0.05

    # Model Stock: orthogonal task vectors -> stays at base; identical ones -> base + task vector
    e1, e2 = torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0, 0.0])
    assert torch.allclose(mm("Model Stock", base, [base + e1, base + e2], (1.0, 1.0), 0.5, 1.0), base)
    assert torch.allclose(mm("Model Stock", base, [base + e1, base + e1], (1.0, 1.0), 0.5, 1.0), base + e1)

    # SLERP: t = w2 / (w1 + w2); orthogonal unit vectors meet at 45 degrees, parallel ones blend linearly
    assert torch.allclose(mm("SLERP", None, [e1, e2], (1.0, 1.0), 0.5, 1.0), (e1 + e2) / 2 ** 0.5, atol=1e-6)
    assert torch.allclose(mm("SLERP", None, [e1, 3 * e1], (1.0, 3.0), 0.5, 1.0), e1 + (3 * e1 - e1) * 0.75)

    # The node: lazy adapters that reference the stored tensors, bake to multi_merge_tensor, keep the adapter from base
    torch.manual_seed(3)
    keys = ["blocks.0.mlp.weight", "blocks.5.self_attn.q_proj.weight", "llm_adapter.blocks.0.self_attn.q_proj.weight"]
    sd0 = {k: torch.randn(16, 16) for k in keys}
    sds = [{k: v + torch.randn(16, 16) * 0.1 for k, v in sd0.items()} for _ in range(3)]
    base_m, m1, m2, m3 = DummyModelPatcher(sd0), DummyModelPatcher(sds[0]), DummyModelPatcher(sds[1]), DummyModelPatcher(sds[2])
    node = hades.HaDeSAnimaMultiModelMerger()
    out_m, info = node.merge_models(m1, m2, "TIES", 0.5, 1.0, 7, 1.0, 1.0, base_model=base_m, model_3=m3, weight_3=0.5)
    meta = hades.parse_info_meta(info)
    assert meta["method"] == "TIES" and meta["models"] == 3 and meta["modified_tensors"] == 2, meta
    assert not any("llm_adapter" in k for k in out_m.patches), "llm_adapter must stay from base"
    pk = "diffusion_model.blocks.0.mlp.weight"
    adapter = out_m.patches[pk][0][1]
    assert isinstance(adapter, hades.AnimaMultiMergeAdapter)
    assert adapter.weights[1][2][0][0] is m3.model.state_dict()["blocks.0.mlp.weight"], "patch must reference model_3's tensor"
    baked = out_m.calculate_weight(out_m.patches[pk], sd0["blocks.0.mlp.weight"], pk)
    expected = mm("TIES", sd0["blocks.0.mlp.weight"], [sd["blocks.0.mlp.weight"] for sd in sds], (1.0, 1.0, 0.5), 0.5, 1.0)
    assert torch.equal(baked, expected)

    # DARE through the node is reproducible for a fixed seed
    dare_m, _ = node.merge_models(m1, m2, "DARE-TIES", 0.4, 1.0, 11, 1.0, 1.0, base_model=base_m)
    bake = lambda mdl: mdl.calculate_weight(mdl.patches[pk], sd0["blocks.0.mlp.weight"], pk)
    assert torch.equal(bake(dare_m), bake(node.merge_models(m1, m2, "DARE-TIES", 0.4, 1.0, 11, 1.0, 1.0, base_model=base_m)[0]))

    # Clear errors: SLERP takes exactly two models, the other methods need base_model
    for call, needle in (
        (lambda: node.merge_models(m1, m2, "SLERP", 0.5, 1.0, 0, 1.0, 1.0, model_3=m3), "exactly model_1 and model_2"),
        (lambda: node.merge_models(m1, m2, "TIES", 0.5, 1.0, 0, 1.0, 1.0), "needs base_model"),
    ):
        try:
            call()
            raise AssertionError(f"expected an error containing {needle!r}")
        except ValueError as e:
            assert needle in str(e), e
    slerp_m, _ = node.merge_models(m1, m2, "SLERP", 0.5, 1.0, 0, 1.0, 1.0)
    assert slerp_m.patches[pk][0][1].weights[0] is None
    print("[OK] Test 32: Multi-Model Merger (TIES / DARE / Task Arithmetic / Model Stock / SLERP math, lazy adapters, adapter lock, errors) verified")


def test_33_cross_depth_28_40_52():
    stem = [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 20, 22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37, 38, 39]
    key = "diffusion_model.blocks.{}.mlp.layer1.weight".format
    assert [hades.align_block_key(key(i), 28, 40) for i in range(28)] == [key(i) for i in stem]
    assert [hades.align_block_key(key(i), 40, 28) for i in stem] == [key(i) for i in range(28)]
    assert hades.align_block_key(key(2), 40, 28) is None
    assert hades.align_block_key("llm_adapter.blocks.3.mlp.0.weight", 28, 40) == "llm_adapter.blocks.3.mlp.0.weight"
    # sliders: an original block keeps its 28-block index, an inserted one takes that of the block it was copied from
    band = [hades.map_to_canonical_34("dit", i, n_dit=40) for i in range(40)]
    assert [band[i] for i in stem] == list(range(28)) and band[2] == 1 and band[21] == 14 and band[36] == 24

    def toy(n, value):
        sd = {f"diffusion_model.blocks.{i}.mlp.layer1.weight": torch.full((4, 4), value(i)) for i in range(n)}
        sd.update({f"diffusion_model.llm_adapter.blocks.{i}.mlp.0.weight": torch.full((4, 4), 7.0) for i in range(6)})
        return DummyModelPatcher(sd)

    def baked(m):
        sd = m.model_state_dict_for_saving(None, "diffusion_model.")
        return [sd[f"blocks.{i}.mlp.layer1.weight"][0, 0].item() for i in range(100) if f"blocks.{i}.mlp.layer1.weight" in sd]

    m28 = toy(28, lambda i: 100.0 + i)
    m40 = toy(40, lambda i: float(stem.index(i)) if i in stem else -1.0)
    want_40 = [100.0 + stem.index(i) if i in stem else -1.0 for i in range(40)]
    merged, n, topo = hades.apply_model_block_merge(m40, m28, [1.0] * 34, 1.0)
    assert (n, topo) == (28, (40, 6)) and baked(merged) == want_40
    assert baked(hades.apply_model_block_merge(m28, m40, [1.0] * 34, 1.0)[0]) == [float(i) for i in range(28)]
    _, info = hades.HaDeSAnimaModelBlockMerger().merge_models(m40, m28, 0.5)
    assert "12 inserted blocks are kept" in info

    # multi-merger: model_2 at full weight over a 40-block base takes the 28 aligned blocks
    multi, _ = hades.HaDeSAnimaMultiModelMerger().merge_models(m40, m28, "Task Arithmetic", 1.0, 1.0, 0, 0.0, 1.0, base_model=m40)
    assert baked(multi) == want_40

    for call in (lambda m60: hades.apply_model_block_merge(m28, m60, [0.5] * 34, 0.5),
                 lambda m60: hades.HaDeSAnimaMultiModelMerger().merge_models(m28, m60, "SLERP", 1.0, 1.0, 0, 1.0, 1.0)):
        try:
            call(toy(60, float))
            raise AssertionError("28 + 60 must be refused")
        except ValueError as e:
            assert "cannot be combined" in str(e), e

    # LoRAs: 28 -> 40 leaves the inserted blocks alone, 40 -> 28 drops them, unknown depths are reported, others pass
    lora = {f"diffusion_model.blocks.{i}.mlp.layer1.lora_up.weight": i for i in range(28)}
    up, note = hades.align_lora_depth(lora, 40)
    assert up == {f"diffusion_model.blocks.{stem[i]}.mlp.layer1.lora_up.weight": i for i in range(28)} and "aligned" in note
    lora40 = {**up, "diffusion_model.blocks.2.mlp.layer1.lora_up.weight": -1, "text_encoders.x": 5}
    assert hades.align_lora_depth(lora40, 28)[0] == {**lora, "text_encoders.x": 5}
    assert hades.align_lora_depth(lora, 28) == (lora, "") and hades.align_lora_depth(lora40, 40) == (lora40, "")
    same, warning = hades.align_lora_depth(lora, 60)
    assert same == lora and warning.startswith("Warning")

    # Anima-3.8B: 2.9B with 12 more blocks. Expected positions written out from the weights comparison
    from_40 = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41, 42, 44, 45, 46, 48, 49, 50, 51]
    from_28 = [from_40[i] for i in stem]
    assert [hades.align_block_key(key(i), 40, 52) for i in range(40)] == [key(i) for i in from_40]
    assert [hades.align_block_key(key(i), 28, 52) for i in range(28)] == [key(i) for i in from_28]
    assert [hades.align_block_key(key(i), 52, 40) for i in from_40] == [key(i) for i in range(40)]
    assert [hades.align_block_key(key(i), 52, 28) for i in from_28] == [key(i) for i in range(28)]
    assert hades.align_block_key(key(3), 52, 40) is None and hades.align_block_key(key(2), 52, 28) is None
    band = [hades.map_to_canonical_34("dit", i, n_dit=52) for i in range(52)]
    assert [band[i] for i in from_28] == list(range(28)) and band[2] == band[3] == 1 and band[47] == band[48] == 24

    assert hades.parse_anima_block_key("diffusion_model.anima_v2_connector.semantic_resampler.blocks.1.mlp_in.weight") == (None, None)

    m52 = toy(52, lambda i: -float(i) - 1)
    merged, n, topo = hades.apply_model_block_merge(m52, m28, [1.0] * 34, 1.0)
    assert (n, topo) == (28, (52, 6))
    assert baked(merged) == [100.0 + from_28.index(i) if i in from_28 else -float(i) - 1 for i in range(52)]
    assert baked(hades.apply_model_block_merge(m40, m52, [1.0] * 34, 1.0)[0]) == [-float(i) - 1 for i in from_40]
    _, info = hades.HaDeSAnimaModelBlockMerger().merge_models(m52, m28, 0.5)
    assert "24 inserted blocks are kept" in info
    _, info = hades.HaDeSAnimaModelBlockMerger().merge_models(m40, m52, 0.5)
    assert "12 inserted blocks are left out" in info
    up, note = hades.align_lora_depth(lora, 52)
    assert up == {f"diffusion_model.blocks.{from_28[i]}.mlp.layer1.lora_up.weight": i for i in range(28)} and "aligned" in note
    assert hades.align_lora_depth(up, 28)[0] == lora
    print("[OK] Test 33: 28 / 40 / 52 block alignment (mergers, multi-merger, LoRAs, sliders, unknown depths) verified")


def test_38_turbo_lora():
    """The Turbo LoRA node reads the settings from the file, and the KSampler samples with them instead of its own."""
    import json
    import struct
    import folder_paths

    ks = hades.anima_ksampler_nodes
    faithful = {"steps": 8, "cfg": 3.5, "shift": 9.0, "sampler": "euler", "scheduler": "simple", "source": "file metadata"}
    assert hades.turbo_recipe("8 steps, euler / simple, CFG 3.5, shift 9, strength 1.0", "x.safetensors") == faithful
    assert hades.turbo_recipe("4 steps, CFG 1", "x.safetensors")["shift"] is None
    assert hades.turbo_recipe("30 steps, CFG 4", "style.safetensors") is None, "an ordinary recipe is not a few-step LoRA"
    assert hades.turbo_recipe("", "folder_4steps/style.safetensors") is None, "only the file's own name counts"
    named = hades.turbo_recipe("", "Lightning-4step.safetensors")
    assert (named["steps"], named["cfg"], named["source"]) == (4, 1.0, "file name")

    anima_key = "diffusion_model.blocks.16.cross_attn.k_proj.lora_down.weight"
    files = {
        "style.safetensors": ([anima_key], None),
        "sdxl_4step.safetensors": (["lora_unet_down_blocks_0_attentions_0_to_k.alpha"], None),
        "my_turbo.safetensors": ([anima_key], "8 steps, euler / simple, CFG 3.5, shift 9, strength 1.0"),
        "turbo_without_settings.safetensors": ([anima_key], None),
    }

    def read_header(path, max_size=0):
        with open(path, "rb") as f:
            return f.read(struct.unpack("<Q", f.read(8))[0])

    owners = [(folder_paths, "get_filename_list"), (folder_paths, "get_full_path"), (ks.comfy.utils, "safetensors_header"),
              (ks, "load_anima_lora_patches"), (ks, "run_anima_ksampler_pass"), (ks, "upscale_anima_latent_32px")]
    originals = [(owner, name, getattr(owner, name, None)) for owner, name in owners]
    with tempfile.TemporaryDirectory() as tmp:
        for name, (keys, settings) in files.items():
            header = {k: {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]} for k in keys}
            if settings:
                header["__metadata__"] = {"settings": settings}
            data = json.dumps(header).encode()
            with open(os.path.join(tmp, name), "wb") as f:
                f.write(struct.pack("<Q", len(data)) + data)
        folder_paths.get_filename_list = lambda folder: list(files)
        folder_paths.get_full_path = lambda _, name: os.path.join(tmp, name)
        ks.comfy.utils.safetensors_header = read_header
        try:
            names, options = hades.HaDeSAnimaTurbo.INPUT_TYPES()["required"]["lora_name"]
            assert names[0] == "my_turbo.safetensors" and sorted(names) == sorted(files), names
            assert options["recipes"] == {"my_turbo.safetensors": faithful}

            auto = {"strength": 1.0, "enabled": True, "steps": 0, "cfg": 0.0, "flow_shift": 0.0, "sampler_name": ks.AUTO, "scheduler": ks.AUTO}
            pick = hades.HaDeSAnimaTurbo().pick
            turbo, _ = pick("my_turbo.safetensors", **auto)
            assert (turbo["steps"], turbo["cfg"], turbo["flow_shift"], turbo["sampler"], turbo["scheduler"]) == (8, 3.5, 9.0, "euler", "simple")
            own, _ = pick("my_turbo.safetensors", **{**auto, "steps": 6, "cfg": 2.0, "sampler_name": "er_sde"})
            assert (own["steps"], own["cfg"], own["flow_shift"], own["sampler"]) == (6, 2.0, 9.0, "er_sde"), "a value set on the node wins"
            try:
                pick("turbo_without_settings.safetensors", **auto)
                raise AssertionError("a file that names no steps needs them set")
            except ValueError as e:
                assert "Set steps and cfg" in str(e)
            assert pick("turbo_without_settings.safetensors", **{**auto, "enabled": False})[0]["enabled"] is False
            assert pick("my_turbo.safetensors", **{**auto, "strength": 0.0})[0]["enabled"] is False

            ran = []
            ks.run_anima_ksampler_pass = lambda **kw: (ran.append(kw), ({"samples": torch.zeros(1, 16, 8, 8)}, torch.tensor([1.0, 0.0])))[1]
            ks.load_anima_lora_patches = lambda name, model, clip, protect_llm_adapter: ({"diffusion_model.w": ("diff", (torch.ones(2, 2),))}, "")

            def sample(turbo):
                model = DummyModelPatcher({"diffusion_model.w": torch.zeros(2, 2)})
                info = hades.HaDeSAnimaKSampler().sample_anima(model, [], [], {}, "Anima Aesthetic Painterly", 1, 30, 4.5, "er_sde", "normal", 0.6, 1.5, turbo=turbo)[2]
                return ran.pop(), hades.parse_info_meta(info), model

            used, meta, model = sample(turbo)
            assert (used["steps"], used["cfg"], used["sampler_name"], used["scheduler"], used["flow_shift"]) == (8, 3.5, "euler", "simple", 9.0)
            assert used["denoise"] == 0.6 and used["model"] is not model, "denoise stays the KSampler's, the input model stays clean"
            assert meta["turbo"] == "my_turbo.safetensors" and meta["turbo_strength"] == 1.0
            for off in (None, {**turbo, "enabled": False}):
                used, meta, model = sample(off)
                assert used["steps"] == 35 and used["model"] is model and meta["turbo"] == "", "without a turbo the KSampler's profile rules"

            # Dual / Triple-Pass: each turbo changes its own pass; a refining pass keeps its denoise and shift, and never inherits pass 1's LoRA
            ks.upscale_anima_latent_32px = lambda latent, *args, **kwargs: (latent, (512, 512), (768, 768))
            model, latent = DummyModelPatcher({"diffusion_model.w": torch.zeros(2, 2)}), {"samples": torch.zeros(1, 16, 8, 8)}
            safe = next(k for k in hades.HaDeSAnimaTriplePassKSampler.TRIPLE_PRESETS if k.startswith("Background-Safe"))

            def passes(node, method, preset_name, **turbos):
                inputs = node.INPUT_TYPES()["required"]
                values = {k: v[1]["default"] for k, v in inputs.items() if len(v) > 1 and "default" in v[1]}
                info = getattr(node(), method)(**{**values, "model": model, "positive": [], "negative": [], "latent_image": latent, **preset_name}, **turbos)[-1]
                used, ran[:] = list(ran), []
                return [(u["steps"], u["cfg"], u["sampler_name"], u["denoise"], u["flow_shift"], u["model"] is not model) for u in used], hades.parse_info_meta(info)["turbos"]

            dual, triple = (hades.HaDeSAnimaDualPassKSampler, "sample_dual_pass", {}), (hades.HaDeSAnimaTriplePassKSampler, "sample_triple_pass", {"triple_preset": safe})
            plain = [(30, 4.5, "er_sde", 1.0, 0.0, False), (16, 4.0, "er_sde", 0.42, 3.6, False)]
            assert passes(*dual) == (plain, {}) and passes(*dual, turbo_pass2={**turbo, "enabled": False}) == (plain, {})
            assert passes(*dual, turbo_pass1=turbo) == ([(8, 3.5, "euler", 1.0, 9.0, True), plain[1]], {"my_turbo.safetensors": 1.0})
            assert passes(*dual, turbo_pass2=turbo)[0] == [plain[0], (8, 3.5, "euler", 0.42, 3.6, True)]
            by_hand, _ = pick("my_turbo.safetensors", **{**auto, "flow_shift": 5.0})
            assert passes(*dual, turbo_pass2=by_hand)[0][1][4] == 5.0, "a shift set on the turbo node wins in a refining pass too"
            assert passes(*dual, turbo_pass2={**by_hand, "enabled": False})[0] == plain
            stages = [(28, 4.5, "er_sde", 1.0, 0.0, False), (16, 4.0, "euler", 0.38, 3.0, False), (12, 3.2, "euler", 0.20, 3.0, False)]
            assert passes(*triple)[0] == stages
            assert passes(*triple, turbo_pass2=turbo)[0] == [stages[0], (8, 3.5, "euler", 0.38, 3.0, True), stages[2]]
            assert [p[4] for p in passes(*triple, turbo_pass2=by_hand, turbo_pass3=turbo)[0]] == [0.0, 5.0, 3.0]
            assert passes(*triple, turbo_pass3=turbo)[0] == [*stages[:2], (8, 3.5, "euler", 0.20, 3.0, True)]

            ks.load_anima_lora_patches = lambda *args, **kwargs: ({}, "")
            try:
                sample(turbo)
                raise AssertionError("a LoRA that patches nothing must stop the KSampler")
            except ValueError as e:
                assert "Select an Anima LoRA" in str(e)
        finally:
            for owner, name, value in originals:
                if value is None:
                    delattr(owner, name)
                else:
                    setattr(owner, name, value)
    print("[OK] Test 38: Anima Turbo LoRA reads each file's settings, and the KSampler and each Dual / Triple-Pass pass use them unless it is off")


def test_37_all_in_one_saver():
    """A connected text encoder / VAE is written inside the file, with the keys the Anima Loader and ComfyUI read."""
    from safetensors import safe_open

    dummy = DummyModelPatcher({
        "diffusion_model.blocks.0.self_attn.q_proj.weight": torch.randn(64, 64),
        "diffusion_model.llm_adapter.blocks.0.mlp.0.weight": torch.randn(32, 32),
    })

    def state_dict_for_saving(unet_sd, clip_sd=None, vae_sd=None):  # as comfy.model_base.BaseModel does for Anima
        parts = (("model.diffusion_model.", unet_sd), ("cond_stage_model.", clip_sd), ("first_stage_model.", vae_sd))
        return {prefix + k: v for prefix, sd in parts for k, v in (sd or {}).items()}

    dummy.model.state_dict_for_saving = state_dict_for_saving
    clip_key = "qwen3_06b.transformer.model.layers.0.input_layernorm.weight"
    clip = types.SimpleNamespace(load_model=lambda: None, tokenizer_metadata={}, state_dict_for_saving=lambda: {clip_key: torch.ones(8)})
    vae = types.SimpleNamespace(get_sd=lambda: {"decoder.middle.0.residual.0.gamma": torch.ones(4, 1, 1, 1), "decoder.head.0.gamma": torch.ones(4, 1, 1, 1)})

    orig_load, orig_path = comfy.model_management.load_models_gpu, hades.folder_paths.get_save_image_path
    prefixes = []
    with tempfile.TemporaryDirectory() as tmp:
        comfy.model_management.load_models_gpu = lambda models, **kw: None
        hades.folder_paths.get_save_image_path = lambda prefix, _: (prefixes.append(prefix), (tmp, f"m{len(prefixes)}", 1, "", prefix))[1]
        try:
            save = hades.HaDeSAnimaModelSaver().save_anima_model
            _, path, info = save(dummy, "diffusion_models/x", save_format="Diffusers (HuggingFace / Trainer)", clip=clip, vae=vae)["result"]
            with safe_open(path, framework="pt") as f:
                model_sd, clip_sd, vae_sd = hades.split_anima_checkpoint({k: f.get_tensor(k) for k in f.keys()})
                assert f.metadata()["hades/included"] == "clip, vae"
            assert "model.diffusion_model.blocks.0.self_attn.q_proj.weight" in model_sd, list(model_sd)
            assert list(clip_sd) == ["model.layers.0.input_layernorm.weight"] and len(vae_sd) == 2
            assert clip_sd["model.layers.0.input_layernorm.weight"].dtype == torch.bfloat16
            assert hades.parse_info_meta(info)["included"] == ["clip", "vae"]
            _, path, info = save(dummy, "diffusion_models/x")["result"]
            with safe_open(path, framework="pt") as f:
                assert "blocks.0.self_attn.q_proj.weight" in f.keys(), "a model alone keeps its bare keys"
            assert prefixes == ["checkpoints/x", "diffusion_models/x"], prefixes
            clip.state_dict_for_saving = lambda: {"clip_l.transformer.x.weight": torch.ones(8)}
            try:
                save(dummy, "x", clip=clip)
                raise AssertionError("a text encoder that is not Anima's must be rejected")
            except ValueError as e:
                assert "not Anima's" in str(e)
        finally:
            comfy.model_management.load_models_gpu, hades.folder_paths.get_save_image_path = orig_load, orig_path
    print("[OK] Test 37: Anima Model Saver writes all-in-one files (keys, folder, dtype, metadata) and rejects other text encoders")


def test_36_all_in_one_loader():
    """The Anima Loader reads what a file holds from its header, and splits an all-in-one file into its three parts."""
    import json
    import struct
    import folder_paths

    loaders = hades.anima_loader_nodes
    model = ["blocks.0.self_attn.q_proj.weight", "t_embedding_norm.weight", "llm_adapter.blocks.0.mlp.0.weight"]
    clip, vae = "qwen3_06b.transformer.model.layers.0.input_layernorm.weight", "decoder.conv1.weight"
    files = {
        "plain.safetensors": (["net." + k for k in model], []),
        "saved_by_comfyui.safetensors": (["model.diffusion_model." + k for k in model] + ["cond_stage_model." + clip, "cond_stage_model.qwen3_06b.logit_scale", "first_stage_model." + vae], ["clip", "vae"]),
        "new_prefixes.safetensors": (model + ["text_encoders." + clip, "vae." + vae], ["clip", "vae"]),
        "no_vae.safetensors": (model + ["text_encoders." + clip], ["clip"]),
        "sdxl.safetensors": (["model.diffusion_model.input_blocks.0.0.weight", "first_stage_model." + vae], None),
        "adapter.safetensors": (["llm_adapter.blocks.0.mlp.0.weight"], None),
    }

    def read_header(path, max_size=0):
        with open(path, "rb") as f:
            return f.read(struct.unpack("<Q", f.read(8))[0])

    originals = [(folder_paths, n, getattr(folder_paths, n, None)) for n in ("get_filename_list", "get_full_path")]
    originals.append((loaders.comfy.utils, "safetensors_header", getattr(loaders.comfy.utils, "safetensors_header", None)))
    with tempfile.TemporaryDirectory() as tmp:
        for name, (keys, _) in files.items():
            header = json.dumps({k: {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]} for k in keys}).encode()
            with open(os.path.join(tmp, name), "wb") as f:
                f.write(struct.pack("<Q", len(header)) + header)
        with open(os.path.join(tmp, "broken.safetensors"), "wb") as f:
            f.write(b"123")
        folder_paths.get_filename_list = lambda folder: [*files, "broken.safetensors", "old.ckpt"] if folder == "checkpoints" else ["plain.safetensors"]
        folder_paths.get_full_path = lambda _, name: os.path.join(tmp, name) if os.path.exists(os.path.join(tmp, name)) else None
        loaders.comfy.utils.safetensors_header = read_header
        try:
            found = loaders.list_anima_models()
            expected = {"plain.safetensors": [], **{"checkpoints/" + n: parts for n, (_, parts) in files.items() if parts is not None}}
            assert found == expected, found
            choices, options = hades.HaDeSAnimaLoader.INPUT_TYPES()["required"]["model_name"]
            assert choices == list(expected) and set(options["included"]) == {n for n, parts in expected.items() if parts}
            try:
                hades.HaDeSAnimaLoader._check_file("vae", "gone.safetensors", "VAE", "qwen_image_vae.safetensors")
                raise AssertionError("a missing VAE file must stop the loader")
            except ValueError as e:
                assert "qwen_image_vae" in str(e)
        finally:
            for owner, name, value in originals:
                if value is None:
                    delattr(owner, name)
                else:
                    setattr(owner, name, value)

    for name in ("saved_by_comfyui.safetensors", "new_prefixes.safetensors"):
        model_sd, clip_sd, vae_sd = hades.split_anima_checkpoint(dict.fromkeys(files[name][0], 0))
        assert len(model_sd) == 3 and list(clip_sd) == ["model.layers.0.input_layernorm.weight"] and list(vae_sd) == [vae], name
    assert hades.HaDeSAnimaLoader.VALIDATE_INPUTS(clip_name="gone", vae_name="gone") is True
    print("[OK] Test 36: Anima Loader lists only Anima files, finds what each includes and splits all-in-one files")


def test_35_prompt_board():
    """The board's four texts give the same prompt as the Studio's own fields, and replace them when linked."""
    pipe = hades.anima_pipeline_nodes
    studio = pipe.HaDeSAnimaPromptStudio()
    fixed = ("Anima Base 2B (Keep Quality Tags)", "Standard Anime / Illustration", True, 1.0)
    own = studio.process_prompt(*fixed, "frieren, sousou no frieren", "wlop, dairi", "1girl, solo", "blurry")
    collect = pipe.HaDeSAnimaPromptBoard().collect
    board, *texts = collect("1girl, solo", "blurry", "frieren,\n\nsousou no frieren\n", "wlop\ndairi,", quality="masterpiece,\nscore_7,")
    assert texts == ["masterpiece, score_7", "1girl, solo", "blurry", "frieren, sousou no frieren", "wlop, dairi"]
    # The quality tags go first, once, also when the 9B Interpreter wrote them; a text with its own cable keeps it
    cables = {"5": {"inputs": {"board": ["1", 0], "positive_prompt": ["2", 0], "negative_prompt": "typed"}}}
    by_9b = studio.process_prompt(*fixed, "", "", "Masterpiece, score_7, A red cat sleeps.", "typed", artist="@other", board=board, workflow=cables, node_id="5")
    assert by_9b[2].lower().count("masterpiece") == 1 and "A red cat sleeps." in by_9b[2] and "solo" not in by_9b[2] and by_9b[3] == "blurry"
    assert "@other" in by_9b[2] and "wlop" not in by_9b[2] and "frieren" in by_9b[2], by_9b[2]
    assert studio.process_prompt(*fixed, "", "", "ignored", "ignored", board=board)[2].startswith("masterpiece, score_7")
    board = collect("1girl, solo", "blurry", "frieren,\n\nsousou no frieren\n", "wlop\ndairi,")[0]
    linked = studio.process_prompt(*fixed, "miku", "ignored", "1boy", "ugly", board=board)
    assert linked[2:4] == own[2:4], (linked[2:4], own[2:4])
    empty = collect("1girl", "", "", "")[0]
    assert "miku" not in studio.process_prompt(*fixed, "miku", "ignored", "1boy", "ugly", board=empty)[2]
    print("[OK] Test 35: Prompt Board texts, one per line or comma-separated, replace the Prompt Studio's own")


def test_34_merge_math_and_atomic_saves():
    # ties at the cut keep exactly k entries; a model at weight 0 changes nothing; opposite tensors stay finite and non-zero
    assert int((hades._ties_trim(torch.ones(4, 4), 0.5) != 0).sum()) == 8
    base, a, b = torch.zeros(4, 4), torch.full((4, 4), 1.0), torch.full((4, 4), 5.0)
    for method in ("TIES", "DARE-TIES"):
        gens = [torch.Generator().manual_seed(i) for i in (0, 1)]
        assert torch.equal(hades.multi_merge_tensor(method, base, [a, b], (1.0, 0.0), 1.0, 1.0, gens), a)
    x = torch.randn(4, 4)
    assert torch.allclose(hades._slerp(x, -x, 0.3), x * 0.4, atol=1e-6)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.safetensors")
        def interrupted(tmp):
            open(tmp, "wb").close()
            raise KeyboardInterrupt
        try:
            hades.write_atomic(path, interrupted)
        except KeyboardInterrupt:
            pass
        assert os.listdir(d) == [], "an interrupted save must leave nothing"
        hades.write_atomic(path, lambda tmp: open(tmp, "wb").close())
        assert os.listdir(d) == ["m.safetensors"]

    # model1 still loaded with an earlier 100% merge: its live weight equals model2's, its stored one does not
    k = "diffusion_model.blocks.0.mlp.layer1.weight"
    loaded, other = DummyModelPatcher({k: b}), DummyModelPatcher({k: b})
    loaded.backup[k] = types.SimpleNamespace(weight=a)
    assert hades.apply_model_block_merge(loaded, other, [0.5] * 34, 0.5)[1] == 1
    multi, _ = hades.HaDeSAnimaMultiModelMerger().merge_models(loaded, other, "SLERP", 1.0, 1.0, 0, 1.0, 1.0)
    assert k in multi.patches
    print("[OK] Test 34: TIES ties, zero weights, opposite SLERP, atomic saves and repeated merges verified")


def test_40_multi_lora():
    import json
    mod = hades.anima_multi_lora_nodes
    keys = ["diffusion_model.blocks.2.attn.weight", "diffusion_model.blocks.22.mlp.weight", "diffusion_model.final_layer.linear.weight"]
    model = DummyModelPatcher({**{f"diffusion_model.blocks.{i}.attn.weight": torch.zeros(4, 4) for i in range(28)}, **{k: torch.zeros(4, 4) for k in keys}})
    clip = DummyCLIP({"te.weight": torch.zeros(4, 4)})
    files = {"a.safetensors": {k: "a" for k in [*keys, "te.weight"]}, "b.safetensors": {keys[0]: "b"}, "other.safetensors": {}}
    calls = []
    for target in (model, clip.patcher):
        target.clone = lambda target=target: target
        target.add_patches = lambda patches, strength_patch=1.0, strength_model=1.0: calls.extend((k, v, strength_patch) for k, v in patches.items())
    clip.clone = lambda: clip
    old = mod.load_anima_lora_patches, mod.read_turbo_lora
    mod.load_anima_lora_patches = lambda name, *args, **kwargs: (files[name], "")
    mod.read_turbo_lora = lambda name: (True, {"steps": 8, "cfg": 3.5} if name == "b.safetensors" else None)
    try:
        run = hades.HaDeSAnimaMultiLora().apply_loras
        rows = [
            {"name": "a.safetensors", "strength": 0.5, "groups": {"blocks_00_04": 2.0, "blocks_20_23": 0.0, "other_layers": 0.5}},
            {"name": "b.safetensors", "on": True, "strength": 1.0},
            {"name": "a.safetensors", "on": False}, {"name": "a.safetensors", "strength": 0}, {"name": ""}, {"name": "other.safetensors"},
        ]
        info = run(model, True, json.dumps(rows), clip=clip)[2]
        assert sorted(calls) == sorted([(keys[0], "a", 1.0), (keys[2], "a", 0.25), ("te.weight", "a", 0.5), (keys[0], "b", 1.0)]), calls
        assert "8 steps, CFG 3.5" in info and "not an Anima LoRA?" in info and hades.parse_info_meta(info)["active_loras"] == 3
        calls.clear()
        assert run(model, False, json.dumps(rows))[:2] == (model, None) and run(model, True, "[]", clip=clip)[:2] == (model, clip) and not calls
        try:
            run(model, True, "[{")
            raise AssertionError("a broken list must stop the node")
        except ValueError as e:
            assert "not valid JSON" in str(e)
    finally:
        mod.load_anima_lora_patches, mod.read_turbo_lora = old
    assert hades.HaDeSAnimaPredictiveMultiLoraLoader.DEPRECATED and hades.HaDeSAnimaLoraBlockWeight.DEPRECATED
    print("[OK] Test 40: Multi-LoRA rows, block weights, switches and list errors verified")


def test_41_second_audit_regressions():
    # fp8 against another dtype: torch.equal refuses the pair
    ones, fp8 = torch.ones(4), torch.float8_e4m3fn
    stored = lambda t: [(t, lambda w, inplace=False: w)]
    assert hades._same_weight(stored(ones.bfloat16()), stored(ones.to(fp8)))
    assert not hades._same_weight(stored(ones.bfloat16()), stored((ones * 2).to(fp8)))

    # LoRA Resize: a rank above the layer's size is cut to that size without loss
    pfx = "diffusion_model.blocks.0.x"
    up, down = torch.randn(64, 128), torch.randn(128, 32)
    with tempfile.TemporaryDirectory() as tmpdir:
        safetensors.torch.save_file({f"{pfx}.lora_up.weight": up, f"{pfx}.lora_down.weight": down}, os.path.join(tmpdir, "src.safetensors"))
        orig_get_full_path = folder_paths.get_full_path_or_raise
        folder_paths.get_full_path_or_raise = lambda folder, name: os.path.join(tmpdir, name)
        try:
            node = hades.HaDeSAnimaLoraResize()
            node.output_dir = tmpdir
            for target in (64, 128):
                out = safetensors.torch.load_file(node.resize_lora("src.safetensors", target, f"r{target}")[0])
                new_up, new_down = out[f"{pfx}.lora_up.weight"], out[f"{pfx}.lora_down.weight"]
                assert new_down.shape == (32, 32) and float(out[f"{pfx}.alpha"]) == 32
                assert torch.allclose(new_up @ new_down, up @ down, atol=1e-2)
        finally:
            folder_paths.get_full_path_or_raise = orig_get_full_path

    # External adapter: under the model's own prefix, and from a whole model only its adapter
    inject = hades.inject_external_llm_adapter_sd
    base = {"net.blocks.0.a": 1, "net.llm_adapter.blocks.0.a": 1}
    for adapter in ({"blocks.0.a": 2}, {"llm_adapter.blocks.0.a": 2}, {"net.blocks.0.a": 3, "net.llm_adapter.blocks.0.a": 2}):
        assert inject(base, adapter) == ({"net.blocks.0.a": 1, "net.llm_adapter.blocks.0.a": 2}, 1), adapter

    # Corner Shield: a flat image keeps its brightness up to the last pixel, with a mark or without
    shield = hades.HaDeSAnimaCornerScribbleShield().shield_corners
    marked = torch.full((1, 512, 512, 3), 0.8)
    marked[:, -20:-6, -60:-6] = (torch.rand(1, 14, 54, 1) > 0.5).float()
    for mode in ("Smart Edge-Inward Blend (Auto-Heal)", "Aggressive Corner Fill (Forced)"):
        healed = shield(marked, 0.1, 0.75, "Bottom-Right Only", mode, 12)[0]
        assert (healed[0, -5:, -5:] - 0.8).abs().max() < 0.01, (mode, healed[0, -5:, -5:, 0])
        assert (healed - 0.8).abs().max() < (marked - 0.8).abs().max() * 0.5, mode
    flat = torch.full((1, 512, 512, 3), 0.8)
    for mode in ("Smart Edge-Inward Blend (Auto-Heal)", "Soft Corner Blur", "Aggressive Corner Fill (Forced)"):
        assert torch.allclose(shield(flat, 0.1, 0.75, "All 4 Corners", mode, 12)[0], flat, atol=1e-4), mode

    # Prompt Studio: Raw keeps the text as typed, with the artist and character in front
    raw = "Red_Hair, masterpiece, 1girl, score_7"
    fmt = lambda text, **tags: hades.anima_pipeline_nodes.format_anima_prompt_text(
        text, "Anima Aesthetic (Strip score_* & Slop Guard)", "Raw Pass-Through", **{"artist_tag": "", "character_tag": "", **tags})[0]
    assert fmt(raw) == raw
    assert fmt(raw, artist_tag="some_artist", character_tag="hatsune_miku") == f"hatsune miku, @some artist, {raw}"
    assert fmt("", artist_tag="some_artist") == "@some artist"

    # Image Saver: the negative behind a node with both conditionings, and LoRAs without hashes
    saver = hades.anima_image_saver_nodes
    graph = {
        "1": {"class_type": "HaDeSAnimaPromptStudio", "inputs": {}},
        "2": {"class_type": "ControlNetApplyAdvanced", "inputs": {"positive": ["1", 0], "negative": ["1", 1], "control_net": ["9", 0]}},
        "3": {"class_type": "ControlNetApplyAdvanced", "inputs": {"positive": ["2", 0], "negative": ["2", 1]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "typed positive"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "typed negative"}},
        "6": {"class_type": "InpaintModelConditioning", "inputs": {"positive": ["4", 0], "negative": ["5", 0]}},
    }
    record = lambda nid: [None, None, "pos", "neg"]
    assert [saver.read_text(graph, ["3", i], record) for i in (0, 1)] == ["pos", "neg"]
    assert [saver.read_text(graph, ["6", i], record) for i in (0, 1)] == ["typed positive", "typed negative"]
    gen = {"steps": 4, "sampler": "euler", "scheduler": "simple", "cfg": 1.0, "seed": 1, "width": 8, "height": 8, "models": [], "denoise": 1.0, "flow_shift": 3.0,
           "loras": {"a/style.safetensors": 0.75, "b/style.safetensors": -0.5, "linked.safetensors": None}, "positive": "a cat", "negative": ""}
    assert saver.format_parameters(gen, False).split("\n")[0] == "a cat <lora:style:0.75> <lora:b/style:-0.5> <lora:linked>"
    print("[OK] Test 41: second audit (mixed fp8 merges, LoRA Resize rank, external adapter prefix, Corner Shield edges, Raw, Image Saver) verified")


def test_42_audit_minor_fixes():
    import json
    pipe, ks, multi = hades.anima_pipeline_nodes, hades.anima_ksampler_nodes, hades.anima_multi_lora_nodes
    saver, loader = hades.anima_image_saver_nodes, hades.anima_loader_nodes

    # Emphasis without a weight, and groups of artists
    fmt = lambda text, **tags: pipe.format_anima_prompt_text(text, "Anima Base 2B (Keep Quality Tags)", "Standard Anime / Illustration", **tags)[0]
    assert fmt("1girl, (silver_hair), ((red eyes)), (hat, scarf), saber (fate)") == r"1girl, (silver hair), ((red eyes)), (hat, scarf), saber \(fate\)"
    assert fmt("1girl, (masterpiece)") == "(masterpiece), 1girl"
    # Weights inside a phrase stay weights; names, hours and ratios are still escaped
    assert fmt("1girl, wearing a (blue_coat:1.4), (silver hair:1.2) and (blue eyes:1.3)") == "1girl, wearing a (blue coat:1.4), (silver hair:1.2) and (blue eyes:1.3)"
    assert fmt("1girl, saber (fate) (red armor:1.2), clock (3:45)") == r"1girl, saber \(fate\) (red armor:1.2), clock \(3:45\)"
    assert fmt("1girl", artist_tag="(@a_b, c:1.2), (@d), e") == "1girl, (@a b:1.2), (@c:1.2), (@d), @e"
    assert pipe._emphasis_inner("(a) and (b)") is None and pipe._emphasis_inner(r"\(a\)") is None

    # Multi-LoRA list: empty values count as the default, anything that is not a list of rows says so
    assert multi.active_lora_rows("null") == [] == multi.active_lora_rows("{}")
    assert multi.active_lora_rows('[{"name": "a", "strength": null, "groups": {"other_layers": null}}]') == [("a", 1.0, {"other_layers": 1.0})]
    for bad in ("[1]", '{"name": "a"}'):
        try:
            multi.active_lora_rows(bad)
            raise AssertionError(bad)
        except ValueError as e:
            assert "must look like" in str(e)

    # Masks of any shape follow an upscaled latent
    for shape in ((64, 64), (1, 64, 64), (1, 1, 64, 64), (1, 1, 1, 64, 64)):
        latent = {"samples": torch.zeros(1, 16, 1, 64, 64), "noise_mask": torch.ones(shape)}
        assert ks.upscale_anima_latent_32px(latent, 1.5, "Latent 16ch Variance-Preserving Bicubic")[0]["noise_mask"].shape == (1, 1, 96, 96)

    # Corner Shield on images smaller than its boxes
    for h, w in ((4, 4), (8, 8), (10, 200), (24, 24)):
        for mode in ("Smart Edge-Inward Blend (Auto-Heal)", "Aggressive Corner Fill (Forced)"):
            assert hades.HaDeSAnimaCornerScribbleShield().shield_corners(torch.rand(1, h, w, 3), 0.5, 0.75, "All 4 Corners", mode, 12)[0].shape == (1, h, w, 3)

    # Image Saver: no model file found, and a strength that comes through a cable
    gen = {"seed": 7, "models": [], "steps": 1, "cfg": 1.0, "sampler": "euler"}
    assert saver.expand_filename("Anima/%model%_%seed%", gen) == "Anima/image_7"
    graph = {"1": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "a", "strength_model": ["12", 0]}}}
    assert saver.read_loras(graph, ["1"]) == {"a": None}

    # fp8 LoRAs can be clamped and keep their dtype
    fp8 = torch.float8_e4m3fn
    spiky = torch.full((8, 8), 0.01)
    spiky[0, 0], spiky[1, 1] = 100.0, -0.02
    out, stats = hades.canonicalize_anima_lora_sd({"diffusion_model.blocks.0.x.lora_up.weight": spiky.to(fp8)}, clamp_outliers=True)
    assert next(iter(out.values())).dtype == fp8
    recipe = ks.turbo_recipe("8 steps, cfg 1.5", "n.safetensors")
    assert recipe["cfg"] == 1.5 and recipe["source"] == "file metadata"
    assert "None" not in loader.HaDeSAnimaModelLoader.INPUT_TYPES()["required"]["external_llm_adapter"][0][1:2] or folder_paths.get_filename_list("diffusion_models")

    # LoRA Merger: the .diff keys of the extractor are merged too
    pfx = "diffusion_model.blocks.0.self_attn.q_proj"
    norm = "diffusion_model.blocks.0.self_attn.q_norm.diff"
    lora = lambda v: {f"{pfx}.lora_up.weight": torch.randn(16, 4), f"{pfx}.lora_down.weight": torch.randn(4, 16), norm: torch.full((8,), v)}
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, v in (("a", 1.0), ("b", 2.0)):
            safetensors.torch.save_file(lora(v), os.path.join(tmpdir, f"{name}.safetensors"))
        orig_get_full_path = folder_paths.get_full_path_or_raise
        folder_paths.get_full_path_or_raise = lambda folder, name: os.path.join(tmpdir, name)
        try:
            node = hades.HaDeSAnimaStandaloneLoraMerger()
            node.output_dir = tmpdir
            preset = node.INPUT_TYPES()["required"]["preset"][0][0]
            path, _ = node.merge_and_save("a.safetensors", "b.safetensors", preset, 0.5, 0.0, 8, "m")
            merged = safetensors.torch.load_file(path)
        finally:
            folder_paths.get_full_path_or_raise = orig_get_full_path
        assert 1.0 < float(merged[norm][0]) <= 3.0, merged[norm]
        # a donor written with other capitals is still the donor
        if os.path.normcase("A") == "a":
            assert os.path.basename(hades.lora_output_path(tmpdir, "A", "x", donor_paths=(os.path.join(tmpdir, "a.safetensors"),), overwrite_existing=True)) == "A_001.safetensors"
    print("[OK] Test 42: audit minor fixes (emphasis, artist groups, list errors, masks, tiny images, fp8 LoRAs, .diff merge) verified")


def test_39_image_saver():
    import copy
    import hashlib
    import json
    import numpy as np
    from PIL import Image
    saver = hades.anima_image_saver_nodes
    fp = saver.folder_paths
    old = {name: getattr(fp, name, None) for name in ("get_full_path", "get_output_directory", "get_save_image_path")}
    old_no_metadata = saver.args.disable_metadata
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("base.safetensors", "other.safetensors", "style.safetensors", "turbo.safetensors", "off.safetensors"):
            with open(os.path.join(tmp, name), "w") as f:
                f.write(name)
        fp.get_full_path = lambda folder, name: os.path.join(tmp, name) if folder != "checkpoints" and os.path.exists(os.path.join(tmp, name)) else None
        fp.get_output_directory = lambda: tmp
        fp.get_save_image_path = lambda prefix, out, w, h: (tmp, os.path.basename(prefix), 1, os.path.dirname(prefix), prefix)
        saver.args.disable_metadata = False
        try:
            def node(cls, **inputs):
                return {"class_type": cls, "inputs": inputs}

            prompt = {
                "1": node("HaDeSAnimaLoader", model_name="base.safetensors", clip_name="te.safetensors", vae_name="vae.safetensors"),
                "2": node("HaDeSAnimaPredictiveMultiLoraLoader", model=["1", 0], clip=["1", 1], enable_all=True, lora_1="style.safetensors", on_1=True,
                          strength_1=0.8, lora_2="off.safetensors", on_2=False, strength_2=1.0, lora_3="None", on_3=True, strength_3=1.0),
                "3": node("HaDeSAnimaPromptStudio", clip=["2", 1], positive_prompt="as typed"),
                "4": node("HaDeSAnimaTurbo", lora_name="turbo.safetensors", strength=1.0, enabled=True),
                "5": node("HaDeSAnimaKSampler", model=["2", 0], positive=["3", 0], negative=["3", 1], steps=32, cfg=4.5, turbo=["4", 0]),
                "6": node("HaDeSAnimaCornerScribbleShield", image=["5", 1]),
                "9": node("HaDeSAnimaImageSaver", images=["6", 0]),
            }

            # The recording wrapper: same results, two hidden inputs, and only when ComfyUI passes the workflow
            class Studio:
                FUNCTION = "run"

                @classmethod
                def INPUT_TYPES(cls):
                    return {"required": {"clip": ("CLIP",)}}

                def run(self, clip):
                    return ("cond", "cond", "as sampled", "bad hands", "info")

            saver.record_outputs(Studio)
            assert Studio.INPUT_TYPES() == {"required": {"clip": ("CLIP",)}, "hidden": {"hades_prompt": "PROMPT", "hades_node_id": "UNIQUE_ID"}}
            assert Studio().recorded_run("clip")[2] == "as sampled" and not saver._RECORDS
            assert Studio().recorded_run(clip="clip", hades_prompt=prompt, hades_node_id="3")[2] == "as sampled" and len(saver._RECORDS) == 1

            def sampled(nid, graph, **meta):
                values = {"width": 832, "height": 1216, "steps": 4, "cfg": 1.0, "flow_shift": 3.0, "sampler": "euler", "scheduler": "simple",
                          "seed": 7, "denoise": 1.0, "turbo": "turbo.safetensors", "turbo_strength": 1.0, **meta}
                saver._RECORDS[saver.node_signature(graph, nid, {})] = [None, None, hades.format_info("x", "ksampler", **values)]

            sampled("5", prompt)
            save = hades.HaDeSAnimaImageSaver().save_images
            image = torch.linspace(0, 1, 2 * 8 * 6 * 3).reshape(2, 8, 6, 3)
            workflow = {"workflow": {"nodes": []}}
            result = save(image, "Anima/%model%_%seed%", True, True, True, prompt=prompt, extra_pnginfo=workflow, unique_id="9")
            files = [i["filename"] for i in result["ui"]["images"]]
            assert files == ["base_7_00001_.png", "base_7_00002_.png"] and result["ui"]["images"][0]["subfolder"] == "Anima"
            with Image.open(os.path.join(tmp, files[1])) as png:
                assert set(png.info) == {"parameters", "hades_anima", "prompt", "workflow"} and png.size == (6, 8)
                text = png.info["parameters"]
                assert (torch.from_numpy(np.array(png)) == (image[1] * 255).to(torch.uint8)).all()
            assert text == result["result"][0]
            sha = {n: hashlib.sha256(f"{n}.safetensors".encode()).hexdigest()[:10] for n in ("base", "style", "turbo")}
            assert text.split("\n")[:2] == ["as sampled <lora:style:0.8> <lora:turbo:1>", "Negative prompt: bad hands"], text
            for part in ("Steps: 4, Sampler: euler, Schedule type: simple, CFG scale: 1, Seed: 7, Size: 832x1216", f"Model hash: {sha['base']}, Model: base", "Shift: 3",
                         f'Lora hashes: "style: {sha["style"]}, turbo: {sha["turbo"]}"', f'"lora:style": "{sha["style"]}"'):
                assert part in text, (part, text)
            assert "off" not in text and "Denoising" not in text

            # Dual / Triple-Pass name the turbo of every pass
            values = {"width": 832, "height": 1216, "steps": 30, "cfg": 4.5, "flow_shift": 3.0, "sampler": "er_sde", "scheduler": "normal", "seed": 7, "denoise": 1.0}
            saver._RECORDS[saver.node_signature(prompt, "5", {})] = [None, None, hades.format_info("x", "ksampler_dual", **values, turbos={"turbo.safetensors": 0.9})]
            assert saver.read_generation(prompt, "9")["loras"] == {"style.safetensors": 0.8, "turbo.safetensors": 0.9}
            sampled("5", prompt)

            # What each switch leaves out, and a workflow changed since the run is not answered with old settings
            save(image[:1], "plain", False, False, True, prompt=prompt, extra_pnginfo=workflow, unique_id="9")
            with Image.open(os.path.join(tmp, "plain_00001_.png")) as png:
                assert not png.info
            edited = copy.deepcopy(prompt)
            edited["3"]["inputs"]["positive_prompt"] = "edited"
            assert saver.read_generation(edited, "9") is None

            # The Multi-LoRA's list: only the rows switched on, none with the node off
            listed = copy.deepcopy(prompt)
            rows = [{"name": "style.safetensors", "strength": 0.6}, {"name": "off.safetensors", "on": False}]
            listed["2"] = node("HaDeSAnimaMultiLora", model=["1", 0], enabled=True, loras=json.dumps(rows))
            assert saver.read_loras(listed, ["2"]) == {"style.safetensors": 0.6}
            listed["2"]["inputs"]["enabled"] = False
            assert saver.read_loras(listed, ["2"]) == {}

            # A LoRA that only reaches the 9B Interpreter is not in the image, until the KSampler takes it too
            aside = copy.deepcopy(prompt)
            aside["2"] = node("HaDeSAnimaMultiLora", model=["1", 0], clip=["1", 1], enabled=True, loras=json.dumps(rows))
            aside["12"] = node("HaDeSAnimaPromptInterpreter", model=["2", 0], clip=["2", 1], prompt="x")
            aside["3"]["inputs"].update(clip=["12", 1], positive_prompt=["12", 0])
            for source, loras in ((["1", 0], {}), (["2", 0], {"style.safetensors": 0.6})):
                aside["5"]["inputs"]["model"] = source
                sampled("5", aside, turbo="", turbo_strength=0.0)
                assert saver.read_generation(aside, "9")["loras"] == loras, source

            # A model merged in the workflow has no file to hash; text from core nodes; no sampler at all
            merged = copy.deepcopy(prompt)
            merged["7"] = node("UNETLoader", unet_name="other.safetensors")
            merged["8"] = node("HaDeSAnimaModelBlockMerger", model1=["1", 0], model2=["7", 0])
            merged["10"] = node("CLIPTextEncode", text="an apple", clip=["1", 1])
            merged["11"] = node("ConditioningZeroOut", conditioning=["10", 0])
            merged["2"]["inputs"]["model"] = ["8", 0]
            merged["5"]["inputs"].update(positive=["10", 0], negative=["11", 0])
            sampled("5", merged, denoise=0.4, turbo="", turbo_strength=0.0)
            text = saver.format_parameters(saver.read_generation(merged, "9"), True)
            assert text.startswith("an apple <lora:style:0.8>\nSteps: 4") and "Model: merge: base + other" in text and "Model hash" not in text and "Denoising strength: 0.4" in text, text
            result = save(image[:1], "%model%_%seed%", True, True, True, prompt={"9": node("HaDeSAnimaImageSaver", images=["1", 0]), "1": node("LoadImage", image="x.png")}, unique_id="9")
            assert result["result"] == ("",) and result["ui"]["generation"] == [None] and result["ui"]["images"][0]["filename"] == "image_00001_.png"

            now = time.strptime("2026-12-23 09:05:07", "%Y-%m-%d %H:%M:%S")
            assert saver.expand_filename("%date:yyyy-MM-dd%/%date:hh:mm:ss%_a", None, now) == "2026-12-23/09-05-07_a"
        finally:
            for name, value in old.items():
                setattr(fp, name, value)
            saver.args.disable_metadata = old_no_metadata
            saver._RECORDS.clear()
    print("[OK] Test 39: Anima Image Saver writes the settings really sampled, prompts, model and LoRAs, and what each switch leaves out")


def test_45_image_start():
    import json
    import tempfile
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    mod = sys.modules[hades.HaDeSAnimaImageStart.__module__]

    assert mod.auto_size(3000, 4000, 1.77) == (1152, 1536) and mod.auto_size(600, 800, 2.41) == (1344, 1792) and mod.auto_size(500, 500, 1.05) == (1024, 1024)
    for size in ((4032, 3024), (333, 1999), (64, 64)):
        assert all(side % 32 == 0 and side >= 256 for side in mod.auto_size(*size, 1.05)), size

    old_upscale = getattr(mod.comfy.utils, "common_upscale", None)

    def upscale(samples, width, height, method, crop):
        if crop == "center":
            scale = min(samples.shape[3] / width, samples.shape[2] / height)
            w, h = round(width * scale), round(height * scale)
            left, top = (samples.shape[3] - w) // 2, (samples.shape[2] - h) // 2
            samples = samples[:, :, top:top + h, left:left + w]
        return torch.nn.functional.interpolate(samples, (height, width))

    mod.comfy.utils.common_upscale = upscale
    try:
        # A wide picture, left half black and right half white, in a square
        picture = torch.zeros(1, 100, 200, 3)
        picture[:, :, 100:] = 1
        cropped, whole = mod.fit_image(picture, 64, 64, mod.CROP), mod.fit_image(picture, 64, 64, mod.WHOLE)
        assert cropped.shape == whole.shape == (1, 64, 64, 3)
        for out in (cropped, whole):
            assert out[0, :, 0].max() == 0 and out[0, :, -1].min() == 1, "both halves are there, up to the borders"

        with tempfile.TemporaryDirectory() as folder:
            def save(**chunks):
                info = PngInfo()
                for name, text in chunks.items():
                    info.add_text(name, text)
                path = os.path.join(folder, "x.png")
                Image.new("RGB", (8, 8)).save(path, pnginfo=info)
                return path

            assert mod.read_prompt(save()) == ""
            assert mod.read_prompt(save(parameters="a cat,\nby the sea\nNegative prompt: dog\nSteps: 20, Seed: 1")) == "a cat,\nby the sea"
            assert mod.read_prompt(save(parameters="a cat\nSteps: 20")) == "a cat"
            assert mod.read_prompt(save(prompt="not json")) == ""
            graph = {"1": {"class_type": "KSampler", "inputs": {"positive": ["2", 0], "negative": ["3", 0]}},
                     "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a red fox"}}, "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry"}}}
            path = save(prompt=json.dumps(graph))
            assert mod.read_prompt(path) == "a red fox"
            assert mod.drop_quality("masterpiece, (best quality:1.2), score_9, highly detailed, 1boy, anime screencap, (red, blue:1.1)") == "1boy, anime screencap, (red, blue:1.1)"
            assert mod.drop_quality("A masterpiece hangs on a wall, highly detailed frame.") == "A masterpiece hangs on a wall, highly detailed frame."

            class Load:
                def load_image(self, image):
                    return torch.rand(3, 80, 60, 3), None

            class Encode:
                def encode(self, vae, pixels):
                    return ({"samples": pixels},)

            old = {name: getattr(mod.nodes, name, None) for name in ("LoadImage", "VAEEncode")}
            old_path = getattr(mod.folder_paths, "get_annotated_filepath", None)
            mod.nodes.LoadImage, mod.nodes.VAEEncode, mod.folder_paths.get_annotated_filepath = Load, Encode, lambda name: path
            try:
                image, latent, w, h, prompt = hades.HaDeSAnimaImageStart().start("x.png", mod.AUTO_SIZE, 1.77, mod.CROP)["result"]
                assert image.shape == (1, 1536, 1152, 3) and (w, h, prompt) == (1152, 1536, "a red fox")
                assert type(latent).__name__ == "ExecutionBlocker", "the latent needs the vae"
                vae = types.SimpleNamespace(latent_channels=16)
                size = "1216x832 (19:13 Landscape - 1.01 MP)"
                assert hades.HaDeSAnimaImageStart().start("x.png", size, 1.77, mod.WHOLE, vae)["result"][1]["samples"].shape == (1, 832, 1216, 3)
                try:
                    hades.HaDeSAnimaImageStart().start("x.png", size, 1.77, mod.WHOLE, types.SimpleNamespace(latent_channels=64))
                    raise AssertionError("a 64-channel VAE must be refused")
                except ValueError as e:
                    assert "16-channel" in str(e), e
            finally:
                for name, value in old.items():
                    setattr(mod.nodes, name, value)
                mod.folder_paths.get_annotated_filepath = old_path
    finally:
        mod.comfy.utils.common_upscale = old_upscale
    print("[OK] Test 45: Image Start sizes, fits and reads the prompt inside an image")


def test_44_prompt_preview():
    mod = sys.modules[hades.HaDeSAnimaPromptPreview.__module__]

    def marked(original, text):
        parts, added, removed = mod.compare(original, text)
        assert "".join(t for kind, t in parts if kind != "removed") == text
        return [t.strip(" ,.") for kind, t in parts if kind == "added"], [t.strip() for kind, t in parts if kind == "removed"], added, removed

    assert marked("long_hair, 1girl, Red Dress", "long hair, 1girl, red dress") == ([], [], 0, 0)
    assert marked("a red cat (sleeping:1.2)", "a blue cat (sleeping:1.3), on a sofa") == (["blue", "1.3), on a sofa"], ["red", "1.2"], 5, 2)
    assert mod.compare("red shirt, no glasses", "red shirt")[0] == [["same", "red shirt"], ["removed", " no glasses "]]
    # A lone "a" between two changes is not a match
    assert marked("clockmaker holding a watch in his workshop", "clockmaker repairs a clock in his workshop")[:2] == (["repairs a clock"], ["holding a watch"])
    assert mod.compare("un gato naranja duerme sobre el sofá", "an orange cat sleeps on the sofa")[0] is None
    assert mod.compare("猫が寝ている", "a sleeping cat")[0] is None

    def node(cls, **inputs):
        return {"class_type": cls, "inputs": inputs}

    prompt = {
        "1": node("HaDeSAnimaPromptInterpreter", prompt="un gato"),
        "2": node("HaDeSAnimaPromptBoard", positive=["1", 0], negative="blurry"),
        "3": node("HaDeSAnimaPromptStudio", board=["2", 0], positive_prompt="unused", negative_prompt="unused"),
        "4": node("HaDeSAnimaPromptStudio", positive_prompt="as typed", negative_prompt="bad hands"),
        "5": node("SomeCaptioner", image=["9", 0]),
        "6": node("PrimitiveStringMultiline", value="from a primitive"),
        "7": node("HaDeSAnimaPromptInterpreter", prompt=["6", 0]),
        "8": node("HaDeSAnimaPromptPreview", text=["3", 2]),
        "11": node("HaDeSAnimaPromptBoard", quality="best quality", positive="first board", negative="", character="", artist=""),
        "12": node("HaDeSAnimaPromptInterpreter", prompt=["11", 2], fixed_words=["11", 1]),
        "13": node("HaDeSAnimaPromptBoard", positive=["12", 0], negative="blurry"),
        "14": node("HaDeSAnimaPromptStudio", board=["13", 0], positive_prompt="unused"),
        "15": node("HaDeSAnimaPromptStudio", board=["11", 0], positive_prompt=["12", 0]),
    }
    for link, typed in ((["11", 1], "best quality"), (["12", 0], "first board"), (["14", 2], "first board"), (["15", 2], "first board")):
        assert mod.read_original(prompt, link) == typed, link
    for link, typed in ((["1", 0], "un gato"), (["3", 2], "un gato"), (["3", 3], "blurry"), (["4", 2], "as typed"), (["4", 3], "bad hands"),
                        (["4", 4], None), (["5", 0], None), (["7", 0], "from a primitive"), (["8", 0], "un gato")):
        assert mod.read_original(prompt, link) == typed, link

    old, mod.count_pieces = mod.count_pieces, lambda text: len(text.split())
    try:
        out = hades.HaDeSAnimaPromptPreview().preview("a cat", hades_prompt=prompt, hades_node_id="8")
        assert out["result"] == ("a cat",) and out["ui"]["original"] == ["un gato"] and out["ui"]["parts"] == [None]
        assert hades.HaDeSAnimaPromptPreview().preview("a cat", original="a cat", hades_prompt=prompt, hades_node_id="8")["ui"]["words"] == [0, 0]
    finally:
        mod.count_pieces = old

    # The Image Saver writes what the 9B wrote, not the request
    images = hades.anima_image_saver_nodes
    prompt["10"] = node("CLIPTextEncode", text=["7", 0])
    assert images.read_text(prompt, ["10", 0], {"7": ["a red cat", None]}.get) == "a red cat"
    prompt["17"] = node("HaDeSAnimaPromptPreview", original=["6", 0], text=["7", 0])
    for inputs in (dict(text=["7", 0], clip=["7", 1]), dict(clip=["7", 1], text=["7", 0]), dict(clip=["7", 1], text=["17", 0])):
        prompt["18"] = node("CLIPTextEncode", **inputs)
        assert images.read_text(prompt, ["18", 0], {"7": ["a red cat", None]}.get) == "a red cat", inputs
    prompt["16"] = node("CLIPTextEncode", text=["11", 2])
    assert images.read_text(prompt, ["16", 0], {"11": [None, "best quality", "first board"]}.get) == "first board"

    print("[OK] Test 44: Prompt Preview finds the typed prompt and marks what changed")


def test_46_detailer():
    mod = sys.modules[hades.HaDeSAnimaDetailer.__module__]

    answer = 'json [{"bbox_2d": [100, 200, 300, 400]}, {"bbox_2d": [101, 200, 300, 401]}, [900, 900, 800, 1000], [5, 5, 5, 5]]'
    assert mod.read_boxes(answer, 1000, 500) == [(100, 100, 300, 200), (800, 450, 900, 500)], "a box read twice counts once, and an empty one does not"
    assert mod.grow((90, 90, 100, 100), 2, 100, 100) == (85, 85, 100, 100), "the surroundings stay inside the image"

    mask = torch.zeros(1, 128, 128)
    mask[0, 10:20, 10:20] = mask[0, 60:100, 60:100] = 1
    assert [box for box, _ in mod.painted_parts(mask[0], 256, 256)] == [(119, 119, 201, 201), (19, 19, 41, 41)], "each spot is a part, at the size of the image"

    # A stand-in Anima that paints each version in its own grey, and a 9B that likes one of them
    drawn = []

    def sample(model, seed, steps, cfg, sampler, scheduler, positive, negative, latent, denoise, shift):
        drawn.append((seed, positive))
        return {"samples": torch.full_like(latent["samples"], 0.1 * len(drawn))}, None

    class Vae:
        latent_channels = 16

        def encode(self, image):
            return torch.zeros(1, 16, image.shape[1] // 8, image.shape[2] // 8)

        def decode(self, samples):
            return torch.full((1, samples.shape[2] * 8, samples.shape[3] * 8, 3), float(samples.flatten()[0]))

    liked, present, described = [0.2], ["YES"], ["a hand on a rope"]

    def ask(writer, text, length, image=None):
        if text.startswith("Find"):
            return "[250, 250, 375, 375]"
        if text.startswith("This is a close-up"):
            return described[0]
        if text.startswith("This is a piece"):
            return present[0]

    def left_over_right(writer, question, image):
        half = (image.shape[2] - 20) // 2
        middle = image.shape[1] // 2
        left, right = float(image[0, middle, half // 2, 0]), float(image[0, middle, half + 20 + half // 2, 0])
        # Like the real one, it leans to the left
        return 1 + (abs(left - liked[0]) < 0.01) - (abs(right - liked[0]) < 0.01)

    original = mod.run_anima_ksampler_pass, mod._ask, mod.left_over_right, mod.load_writer, mod.check_vision
    mod.run_anima_ksampler_pass, mod._ask, mod.left_over_right, mod.load_writer, mod.check_vision = sample, ask, left_over_right, lambda name: "9b", lambda *a: None
    try:
        clip = types.SimpleNamespace(tokenize=lambda text: text, encode_from_tokens_scheduled=lambda text: text)
        args = dict(model=None, clip=clip, vae=Vae(), negative=[], fix="hands", fixed_words="best quality, @wlop,", writer="9b", denoise=0.4, tries=3, only_if_better=True, seed=7, steps=20, cfg=4.5,
                    sampler_name="euler", scheduler="simple", surroundings=1.6, crop_size=512, feather=0, max_parts=8)
        image = torch.ones(1, 256, 256, 3)
        run = lambda **kw: (drawn.clear(), hades.HaDeSAnimaDetailer().detail(**{"image": image, **args, **kw}))[1]
        out = run()
        fixed, changed, boxes, info = out["result"]
        assert out["ui"]["parts"] == [[1, 1]] and "version 2 of 3" in info, info
        assert drawn == [(seed, "best quality, @wlop, a hand on a rope") for seed in (7, 8, 9)], drawn
        assert abs(float(fixed[0, 80, 80, 0]) - 0.2) < 0.01 and torch.equal(fixed[0, 200:], image[0, 200:]) and changed[0, 80, 80] == 1 and changed[0, 200].sum() == 0
        for described[0] in ("", "I'm sorry, I can't help with that."):
            run()
            assert drawn[0][1] == "best quality, @wlop, hands", "with no description from the 9B, the part is drawn from its name"
        liked[0] = 9
        fixed, changed, _, info = run()["result"]
        assert torch.equal(fixed, image) and not changed.any() and "the original was better" in info, info
        assert abs(float(run(only_if_better=False)["result"][0][0, 80, 80, 0]) - 0.1) < 0.01, "always: the first version when no other is preferred"
        present[0] = "NO"
        assert run()["ui"]["parts"] == [[0, 0]] and not drawn, "a box of something that is not there is dropped"
        # Without the 9B: the painted spot, once, and always changed
        painted = torch.zeros(1, 256, 256)
        painted[0, 100:120, 100:120] = 1
        fixed, changed, _, _ = run(writer=mod.MASK_ONLY, mask=painted, fix="a hand, open")["result"]
        assert drawn == [(7, "best quality, @wlop, a hand, open")] and torch.equal(changed, painted) and abs(float(fixed[0, 110, 110, 0]) - 0.1) < 0.01 and fixed[0, 90, 90, 0] == 1
        # Two spots side by side: the soft edge of one does not bring the original back in the other
        painted[0, 100:120, 125:130] = 1
        fixed = run(writer=mod.MASK_ONLY, mask=painted, feather=8)["result"][0]
        assert len(drawn) == 2 and float(fixed[0, 110, 110, 0]) < 0.2 and float(fixed[0, 110, 117, 0]) < 0.35, fixed[0, 110, 100:132, 0]
        for bad, words in ((dict(writer=mod.MASK_ONLY), "paint what to redraw"), (dict(writer=mod.MASK_ONLY, mask=torch.zeros(1, 64, 64)), "paint what to redraw"), (dict(fix=" , "), "write in fix")):
            try:
                run(**bad)
                raise AssertionError(f"{bad} must say what is missing")
            except ValueError as e:
                assert words in str(e), e
    finally:
        mod.run_anima_ksampler_pass, mod._ask, mod.left_over_right, mod.load_writer, mod.check_vision = original
    print("[OK] Test 46: Detailer finds or takes painted parts, keeps the best version and the original when none is better")


def test_43_prompt_interpreter():
    mod = sys.modules[hades.HaDeSAnimaPromptInterpreter.__module__]
    pipe = sys.modules[hades.HaDeSAnimaPromptStudio.__module__]

    assert mod.split_request("@hayao miyazaki, a cat, by the sea") == (["@miyazaki hayao"], "a cat, by the sea")

    class Writer:
        """Answers with the request it was given; counts how often it is asked."""
        def __init__(self):
            self.asked = []

        def tokenize(self, text, **kw):
            return text

        def generate(self, text, **kw):
            self.asked.append(text)
            return text.split("Request: ")[-1].split("<|im_end|>")[0].replace("\nWrite between 90 and 130 words, one paragraph.\nDescription:", ".")

        def decode(self, text):
            return text

    node = hades.HaDeSAnimaPromptInterpreter()
    node.writer, node.writer_name = Writer(), "9b"
    args = dict(fixed_words="best quality", writer="9b", seed=1, adapter="off", adapter_amount=0.7, negative_from_anima=True)
    text, clip = node.interpret('@wlop, a gate with "NO ENTRY" on it', "caption", thinking=0, **args)["result"]
    assert text == 'best quality, @wlop, a gate with "NO ENTRY" on it', text
    assert '"TEXT1"' in node.writer.asked[0] and "NO ENTRY" not in node.writer.asked[0].split("Request: ")[-1], "sign texts do not reach the 9B"
    assert type(clip).__name__ == "ExecutionBlocker", "the clip output needs the clip input"
    asked = len(node.writer.asked)
    node.interpret('@wlop, a gate with "NO ENTRY" on it', "caption", thinking=0, **{**args, "seed": 2})
    assert len(node.writer.asked) == asked, "the same settings keep their text, and caption has no seed"
    node.interpret("a gate", "caption", thinking=100, **args)
    assert len(node.writer.asked) == asked + 2, "thinking, then writing"
    node.interpret("a gate. Wait, I need to check the constraint", "caption", thinking=100, **args)
    assert len(node.writer.asked) == asked + 5, "thinking that spills into the answer is written again without it"
    for written, kept in (("A wizard reads a book. He wears no hat.", "A wizard reads a book."),
                          ("A woman with dark hair and no jewelry stands near the window.", "A woman with dark hair stands near the window."),
                          ("A man in a coat, no hat or gloves, waits.", "A man in a coat, waits."),
                          ("A street with cars and no people or animals.", "A street with cars."),
                          ("A dog sits and no longer barks.", "A dog sits and no longer barks.")):
        assert mod.tidy(written) == kept, mod.tidy(written)
    # With a picture: it reaches the 9B small, another picture is another text, and a writer without vision says so
    import tempfile
    from safetensors.torch import save_file
    fp = mod.folder_paths
    old_path = fp.get_full_path_or_raise
    with tempfile.TemporaryDirectory() as folder:
        for name, key in (("eyes", "model.visual.x"), ("blind", "model.x")):
            save_file({key: torch.zeros(1)}, os.path.join(folder, name + ".safetensors"))
        fp.get_full_path_or_raise = lambda kind, name: os.path.join(folder, name)
        try:
            node.writer_name = "eyes.safetensors"
            seen = []
            node.writer.tokenize = lambda text, image=None, **kw: seen.append(image) or text
            photo = {**args, "writer": "eyes.safetensors", "image": torch.zeros(2, 2000, 3000, 3)}
            assert node.interpret("a red hat", "caption", thinking=0, **photo)["result"][0] == "best quality, a red hat"
            assert seen[0].shape[0] == 1 and seen[0].shape[1] * seen[0].shape[2] <= mod.MAX_PIXELS * 1.01, seen[0].shape
            node.interpret("a red hat", "caption", thinking=0, **photo)
            assert len(seen) == 1, "the same picture keeps its text"
            node.interpret("a red hat", "caption", thinking=0, **{**photo, "image": torch.ones(1, 64, 64, 3)})
            assert len(seen) == 2 and seen[1].shape == (1, 64, 64, 3), "a small picture stays as it is"
            node.interpret("a red hat", "caption", thinking=0, image_use="use its style", **photo)
            assert seen[2] is not None and seen[3] is None, "the new scene is written without seeing the picture"
            # With the prompt of the picture: its artists and brackets stay, the words already fixed do not come twice
            whole = {**photo, "original": 'Best_Quality, 1boy, @wlop, no humans, (red hat:1.2), a "SALE" sign'}
            node.writer.asked.clear()
            text = node.interpret("a blue hat", "caption", thinking=0, **whole)["result"][0]
            assert text == "best quality, @wlop, a blue hat", text
            assert 'Prompt: 1boy, no humans, (red hat:1.2), a "TEXT1" sign' in node.writer.asked[0], node.writer.asked[0]
            assert node.interpret("", "caption", thinking=0, **whole)["result"][0] == 'best quality, @wlop, 1boy, no humans, (red hat:1.2), a "SALE" sign'
            assert len(node.writer.asked) == 1, "without a request the prompt stays as it is"
            assert node.interpret("cloud (ff7), a hat", "caption", thinking=0, **{**photo, "original": r"cloud \(ff7\)"})["result"][0] == r"best quality, cloud \(ff7\), a hat"
            node.interpret("a blue hat", "caption", thinking=0, image_use="use its style", **whole)
            assert not any("no humans" in x for x in node.writer.asked[1:]), "a style takes nothing from the prompt"
            node.writer_name = "blind.safetensors"
            try:
                node.interpret("a red hat", "caption", thinking=0, **{**photo, "writer": "blind.safetensors"})
                raise AssertionError("a writer without vision must say so")
            except ValueError as e:
                assert "cannot see images" in str(e), e
        finally:
            fp.get_full_path_or_raise = old_path
            node.writer, node.writer_name = Writer(), "9b"
    old_list, fp.get_filename_list = fp.get_filename_list, lambda folder: ["qwen_3_06b_base.safetensors", "sub/Qwen3.5-9B_x.safetensors", "a_9b_adapter.safetensors"]
    try:
        assert mod.HaDeSAnimaPromptInterpreter.INPUT_TYPES()["required"]["writer"][0] == ["sub/Qwen3.5-9B_x.safetensors"]
        fp.get_filename_list = lambda folder: ["qwen_3_06b_base.safetensors"]
        assert mod.HaDeSAnimaPromptInterpreter.INPUT_TYPES()["required"]["writer"][0] == [mod.NO_WRITER]
    finally:
        fp.get_filename_list = old_list
    try:
        node.interpret("a gate", "caption", thinking=0, **{**args, "adapter": "x_9b_adapter.safetensors"})
        raise AssertionError("an adapter without clip must fail")
    except ValueError as e:
        assert "clip input" in str(e), e

    # The 9B reads the positive; the negative and an empty text stay with Anima's own encoder
    class Clip:
        def tokenize(self, text, **kw):
            return {"own": text}

        def encode_from_tokens_scheduled(self, tokens, add_dict={}, **kw):
            assert "text" not in tokens
            return ["own", tokens["own"]]

    own = Clip()
    read = []
    reader = lambda text: read.append(text) or torch.ones(1, 512, 1024)
    studio = lambda clip, negative: pipe.HaDeSAnimaPromptStudio().process_prompt(
        "Anima Base 2B (Keep Quality Tags)", "Raw Pass-Through", True, 1.0, "", "", "a gate", negative, clip=clip)[:2]
    try:
        mod.NineBClip(reader, 1.0, own, None, True).clone()
        raise AssertionError("a LoRA loader must say where to connect it")
    except AttributeError as e:
        assert "Connect LoRA loaders" in str(e), e
    positive, negative = studio(mod.NineBClip(reader, 1.0, own, None, True), "blurry")
    assert positive[0][0].shape == (1, 512, 1024) and negative == ["own", "blurry"] and len(read) == 1, (negative, read)
    _, negative = studio(mod.NineBClip(reader, 1.0, own, None, False), "blurry")
    assert torch.is_tensor(negative[0][0]) and read[-1] == "blurry", "negative_from_anima off"
    _, negative = studio(mod.NineBClip(reader, 1.0, own, None, False), "")
    assert negative == ["own", ""], "an empty text never reaches the adapter"

    ours, other = torch.zeros(1, 8, 4), torch.zeros(1, 8, 4)
    ours[0, :3] = torch.eye(4)[:3]
    other[0, :4] = torch.eye(4)[[3, 0, 1, 2]]  # the same pieces, one late
    assert torch.equal(mod.align(ours, other), ours), "pieces are matched, not taken by position"
    print("[OK] Test 43: 9B Interpreter keeps artists, signs and its text, and the negative stays with Anima's encoder")


def test_47_image_compare():
    mod = sys.modules[hades.HaDeSAnimaImageCompare.__module__]
    before = torch.rand(1536, 1152, 3) * 0.2 + 0.4
    after = before.clone()
    after[100:180, 200:260] = 1.0
    after[190:200, 200:260] = 1.0  # close to the first: the same part
    after[900:960, 800:840] = 0.0
    near = lambda part, box: all(abs(a * side - b) <= 4 for a, b, side in zip(part, box, (1152, 1536) * 2))
    parts = mod.changed_parts([before, after])
    assert len(parts) == 2 and near(parts[0], (200, 100, 260, 200)) and near(parts[1], (800, 900, 840, 960)), parts
    assert mod.changed_parts([before, before + 0.004]) == [], "the rounding of a saved image is not a change"
    assert mod.changed_parts([before, 1 - before * 0.2]) is None, "changed all over"
    big = torch.nn.functional.interpolate(after.movedim(-1, 0)[None], scale_factor=1.5, mode="bilinear")[0].movedim(0, -1)
    assert near(mod.changed_parts([before, big])[0], (200, 100, 260, 200)), "an enlarged version is compared at the same scale"

    saved = []

    class Preview:
        def save_images(self, images, filename_prefix):
            saved.append(len(images))
            return {"ui": {"images": [{"filename": f"{len(saved)}_{n}.png"} for n in range(len(images))]}}

    original, mod.nodes.PreviewImage = mod.nodes.PreviewImage, Preview
    try:
        ui = hades.HaDeSAnimaImageCompare().compare(torch.stack([before, before]), "", image_c=after[None], image_d=before[None, ..., :1].expand(-1, -1, -1, 3))["ui"]
        alone = hades.HaDeSAnimaImageCompare().compare(before[None], "")["ui"]
    finally:
        mod.nodes.PreviewImage = original
    assert ui["letters"] == ["A", "C", "D"] and len(ui["pictures"]) == 2, "an input left empty is skipped, and each image of a batch has its picture"
    assert [f["filename"] for f in ui["pictures"][1]["images"]] == ["1_1.png", "2_0.png", "3_0.png"], "a shorter batch repeats its last image"
    assert set(ui["pictures"][0]["changes"]) == {"01", "02", "12", "all"} and len(ui["pictures"][0]["changes"]["01"]) == 2
    assert alone["pictures"][0]["changes"] == {"all": []}
    print("[OK] Test 47: Image Compare finds each changed part, also at other sizes and in batches")


def test_48_saver_rounding():
    from safetensors.torch import load_file

    # Each value goes to one of its two bf16 neighbours, its average stays, and a value bf16 can hold does not move
    x = torch.full((400, 400), 1.0 + 0.1 * 2 ** -7)
    y = hades.stochastic_bf16(x, 7)
    assert y.dtype == torch.bfloat16 and set(y.float().unique().tolist()) == {1.0, 1.0 + 2 ** -7}
    assert abs((y.float().mean().item() - 1.0) / (0.1 * 2 ** -7) - 1.0) < 0.1
    assert torch.equal(y, hades.stochastic_bf16(x, 7)) and not torch.equal(y, hades.stochastic_bf16(x, 8))
    assert torch.equal(hades.stochastic_bf16(-x, 7), -y)
    held = torch.randn(64, 64, dtype=torch.bfloat16)
    assert torch.equal(hades.stochastic_bf16(held, 1), held)

    # A LoRA at low strength, alone and inside a merge: nearest loses it, stochastic keeps it, float32 keeps it exactly
    key = "diffusion_model.blocks.0.self_attn.q_proj.weight"
    ones = torch.ones(400, 400, dtype=torch.bfloat16)
    step = 0.1 * 2 ** -7
    lora_model = DummyModelPatcher({key: ones})
    lora_model.add_patches({key: ("diff", (torch.full((400, 400), 2 ** -7),))}, 0.1)
    merged = DummyModelPatcher({key: ones})
    merged.add_patches({key: hades.AnimaMergeAdapter(set(), (merged.get_key_patches()[key], lora_model.get_key_patches()[key], 1.0, torch.bfloat16))})
    multi = DummyModelPatcher({key: ones})
    multi.add_patches({key: hades.AnimaMultiMergeAdapter(set(), (None, [multi.get_key_patches()[key], lora_model.get_key_patches()[key]], [0.0, 1.0], "SLERP", 1.0, 1.0, 0, torch.bfloat16))})

    def calculate(patches, weight, key, **kw):
        for strength, value, _, _, _ in patches:
            weight = value.calculate_weight(weight, key, strength, 1.0, None, None) if hasattr(value, "calculate_weight") else weight + strength * value[1][0].to(weight.device)
        return weight

    original, comfy.lora.calculate_weight = comfy.lora.calculate_weight, calculate
    load, comfy.model_management.load_models_gpu = comfy.model_management.load_models_gpu, lambda models, **kw: None
    try:
        for name, model in (("lora", lora_model), ("merge", merged), ("multi", multi)):
            model.model_state_dict_for_saving = lambda *a, m=model: {key.removeprefix("diffusion_model."): calculate(m.patches[key], ones.float(), key).to(torch.bfloat16)}
            for precision, rounding in (("bfloat16", "nearest"), ("bfloat16", "stochastic"), ("float32", "nearest")):
                out = hades.HaDeSAnimaModelSaver().save_anima_model(model, filename_prefix=f"hades_test_rounding_{name}", precision=precision, rounding=rounding)["result"]
                assert f"Rounding: {rounding}" in out[2]
                change = load_file(out[1])[key.removeprefix("diffusion_model.")].float() - 1.0
                os.remove(out[1])
                if precision == "float32":
                    assert torch.allclose(change, torch.full_like(change, step), atol=1e-6), name
                elif rounding == "nearest":
                    assert not change.any(), name
                else:
                    assert abs(change.mean().item() / step - 1.0) < 0.1, (name, change.mean().item() / step)
    finally:
        comfy.lora.calculate_weight, comfy.model_management.load_models_gpu = original, load
    print("[OK] Test 48: Model Saver rounding keeps a weak LoRA with stochastic and float32, alone and inside a merge")


if __name__ == "__main__":
    test_1_dynamic_topology_and_diffusers_keys()
    test_2_qr_svd_accuracy_and_speed()
    test_3_reactive_predictive_model_merger_and_llm_adapter_lock()
    test_4_subspace_multi_lora_per_secondary_slot()
    test_5_cross_format_diffusers_kohya_lora_svd_merge()
    test_6_clip_proportional_36_layer_depth()
    test_7_prompt_studio_and_aesthetic_slop_guard()
    test_8_nag_attention_guidance()
    test_9_latent_pipeline_guard()
    test_10_corner_scribble_shield()
    test_11_anima_single_pass_ksampler_and_schedulers()
    test_12_anima_dual_pass_ksampler_16ch_upscale()
    test_13_anima_triple_pass_progressive_ksampler()
    test_14_anima_model_loader_diffusers_and_external_adapter()
    test_15_anima_clip_loader_qwen3_validation()
    test_16_anima_vae_loader_64ch_pre_load_block()
    test_17_anima_smart_vae_decode_and_scribble_shield()
    test_18_nag_only_anima_gate()
    test_19_prompt_header_canonical_and_dual_legacy()
    test_20_corner_shield_batch_isolation()
    test_21_nag_dynamic_shift_propagation()
    test_22_anima_suite_telemetry()
    test_23_anima_model_saver()
    test_24_silent_bug_regressions()
    test_25_info_meta_contract()
    test_26_lora_extractor()
    test_27_lora_block_weight()
    test_28_lora_resize()
    test_29_artist_character_picker()
    test_30_audit_regressions()
    test_31_sampler_metadata()
    test_32_multi_model_merger()
    test_33_cross_depth_28_40_52()
    test_34_merge_math_and_atomic_saves()
    test_35_prompt_board()
    test_36_all_in_one_loader()
    test_37_all_in_one_saver()
    test_38_turbo_lora()
    test_39_image_saver()
    test_40_multi_lora()
    test_41_second_audit_regressions()
    test_42_audit_minor_fixes()
    test_43_prompt_interpreter()
    test_44_prompt_preview()
    test_45_image_start()
    test_46_detailer()
    test_47_image_compare()
    test_48_saver_rounding()
    print("\nALL 48 HADES ANIMA SUITE TEST SUITES PASSED!")
