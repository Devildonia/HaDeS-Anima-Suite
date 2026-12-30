"""The 9B adapter: turns what Qwen3.5-9B reads into the text context Anima's llm_adapter gives (up to 512 T5 pieces of 1024 values).

Imported only when an adapter is used: MOSS-Image's blocks are not in older ComfyUI versions.
"""
import types

import torch

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
from comfy.ldm.moss_image.model import MOSSImage, TextBlock, TextEmbedder

MAX_CONTEXT = 512


def _rope(length, head_dim, device):
    return MOSSImage.rope(types.SimpleNamespace(rope_axes_dim=[head_dim // 4] * 4), 0, 0, length, device)


class NineBAdapter(torch.nn.Module):
    def __init__(self, dtype, operations):
        super().__init__()
        kw = dict(dtype=dtype, operations=operations)
        self.enc = TextEmbedder(4096, 3072, 8192, 24, **kw)
        self.count = torch.nn.Sequential(operations.RMSNorm(3072, eps=1e-6, dtype=dtype), operations.Linear(3072, 768, dtype=dtype), torch.nn.SiLU(), operations.Linear(768, 17, dtype=dtype))
        self.norm = operations.RMSNorm(3072, eps=1e-6, dtype=dtype)
        self.down = operations.Linear(3072, 1024, dtype=dtype)
        self.sub = operations.Embedding(16, 1024, dtype=dtype)
        self.blocks = torch.nn.ModuleList([TextBlock(1024, 2730, 16, **kw) for _ in range(2)])
        self.norm2 = operations.RMSNorm(1024, eps=1e-6, dtype=dtype)
        self.out = operations.Linear(1024, 1024, dtype=dtype)

    def forward(self, h):
        x = self.enc(h, _rope(h.shape[1], 128, h.device))
        # How many of the T5 pieces Anima expects end inside each token of the 9B
        counts = self.count(x)[0].argmax(-1).tolist()
        slots = [(token, min(15, sub)) for token, n in enumerate(counts) for sub in range(n)][:MAX_CONTEXT] or [(h.shape[1] - 1, 0)]
        tokens, subs = zip(*slots)
        x = self.down(self.norm(x[:, list(tokens)])) + self.sub(torch.tensor([subs], device=h.device), out_dtype=h.dtype)
        pe = _rope(len(slots), 64, h.device)
        for block in self.blocks:
            x = block(x, pe)
        x = self.out(self.norm2(x)).float()
        return torch.nn.functional.pad(x, (0, 0, 0, MAX_CONTEXT - x.shape[1]))


def load_adapter(path):
    model = NineBAdapter(torch.bfloat16, comfy.ops.manual_cast).eval()
    model.load_state_dict(comfy.utils.load_torch_file(path, safe_load=True))
    mm = comfy.model_management
    return comfy.model_patcher.CoreModelPatcher(model, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device())


def run_adapter(patcher, hidden):
    comfy.model_management.load_models_gpu([patcher])
    return patcher.model(hidden.to(patcher.load_device, torch.bfloat16)).cpu()
