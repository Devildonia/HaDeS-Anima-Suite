"""Anima Image Start: a picture ready for image to image and for the 9B Interpreter, at a size Anima draws well."""
import json
import os
import re

import torch
from PIL import Image

import comfy.utils
import folder_paths
import nodes
from comfy_execution.graph import ExecutionBlocker

from .anima_image_saver_nodes import is_link, read_text
from .anima_pipeline_nodes import HaDeSAnimaLatentPipelineGuard, _split_tags_preserving_parens, check_anima_vae

AUTO_SIZE = "Auto (shape of the image)"
SIZES = {
    **HaDeSAnimaLatentPipelineGuard.RESOLUTION_MAP,
    "1152x1536 (3:4 Portrait - 1.77 MP)": (1152, 1536),
    "1536x1152 (4:3 Landscape - 1.77 MP)": (1536, 1152),
    "1344x1792 (3:4 Portrait - 2.41 MP)": (1344, 1792),
    "1792x1344 (4:3 Landscape - 2.41 MP)": (1792, 1344),
}
CROP, WHOLE = "crop the edges", "keep it whole"


# Praise only: anime screencap, cinematic lighting or safe say something about the picture
QUALITY_TAG = re.compile(
    r"^\(*(?:score[_ ]\d+(?:[_ ]up)?|masterpiece|(?:best|amazing|great|high|good|normal) quality|(?:incredibly )?absurdres|highres|(?:very )?aesthetic|"
    r"(?:best|perfect) anatomy|(?:very|finely|highly|extremely|insanely|incredibly|ultra)[ -]detailed|[48]k)(?::[\d.]+)?\)*$", re.I)


def drop_quality(prompt):
    return "\n".join(", ".join(tag for tag in _split_tags_preserving_parens(line) if not QUALITY_TAG.match(tag)) for line in prompt.split("\n")).strip()


def auto_size(width, height, megapixels):
    scale = (megapixels * 1e6 / (width * height)) ** 0.5
    return tuple(max(256, round(side * scale / 32) * 32) for side in (width, height))


def fit_image(image, width, height, fit):
    """[B, H, W, C] at the new size without changing its proportions."""
    samples = image.movedim(-1, 1)
    if fit == CROP:
        return comfy.utils.common_upscale(samples, width, height, "lanczos", "center").movedim(1, -1)
    scale = min(width / samples.shape[3], height / samples.shape[2])
    w, h = min(width, round(samples.shape[3] * scale)), min(height, round(samples.shape[2] * scale))
    samples = comfy.utils.common_upscale(samples, w, h, "lanczos", "disabled")
    left, top = (width - w) // 2, (height - h) // 2
    return torch.nn.functional.pad(samples, (left, width - w - left, top, height - h - top), mode="replicate").movedim(1, -1)


def read_prompt(path):
    """The positive prompt inside an image: from its A1111 parameters, or from the text behind a sampler of its ComfyUI workflow."""
    with Image.open(path) as image:
        info = image.info
    parameters = info.get("parameters")
    if isinstance(parameters, str):
        return parameters.split("\nNegative prompt:")[0].split("\nSteps:")[0].strip()
    try:
        prompt = json.loads(info.get("prompt", "{}"))
    except (TypeError, ValueError):
        return ""
    for node in prompt.values():
        positive = node.get("inputs", {}).get("positive")
        text = read_text(prompt, positive, lambda node_id: None) if is_link(positive) else ""
        if text:
            return text
    return ""


class HaDeSAnimaImageStart:
    @classmethod
    def INPUT_TYPES(s):
        folder = folder_paths.get_input_directory()
        files = folder_paths.filter_files_content_types([f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))], ["image"])
        return {
            "required": {
                "image": (sorted(files), {"image_upload": True}),
                "size": ([AUTO_SIZE] + list(SIZES), {"tooltip": "Auto keeps the shape of the image and gives it the megapixels below. The others are fixed sizes."}),
                "megapixels": ("FLOAT", {"default": 1.05, "min": 0.25, "max": 4.0, "step": 0.01, "tooltip": "Only for Auto. 1.05 is 1024 x 1024; 1.77 is 1152 x 1536; 2.41 is 1344 x 1792."}),
                "fit": ([CROP, WHOLE], {"tooltip": "When the shapes differ. crop the edges: fills the size and cuts what is left over. keep it whole: cuts nothing and stretches the colour of the edges to fill the rest. Neither deforms the image."}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "Anima's VAE. Only for the latent output."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "LATENT", "INT", "INT", "STRING")
    RETURN_NAMES = ("image", "latent", "width", "height", "prompt")
    FUNCTION = "start"
    CATEGORY = "HaDeS/Anima Pipeline"
    DESCRIPTION = "Loads an image at a size Anima draws well. Connect image to the 9B Interpreter and latent to the KSampler, with a denoise of 0.6-0.75."

    def start(self, image, size, megapixels, fit, vae=None):
        picture = nodes.LoadImage().load_image(image)[0][:1]
        height, width = picture.shape[1:3]
        w, h = SIZES.get(size) or auto_size(width, height, megapixels)
        picture = fit_image(picture, w, h, fit)
        if vae is None:
            latent = ExecutionBlocker("Anima Image Start: the latent output needs the vae input connected.")
        else:
            check_anima_vae(vae)
            latent = nodes.VAEEncode().encode(vae, picture)[0]
        prompt = drop_quality(read_prompt(folder_paths.get_annotated_filepath(image)))
        return {"ui": {"sizes": [[width, height, w, h, bool(prompt)]]}, "result": (picture, latent, w, h, prompt)}

    @classmethod
    def IS_CHANGED(s, image, **kwargs):
        return nodes.LoadImage.IS_CHANGED(image)

    @classmethod
    def VALIDATE_INPUTS(s, image):
        return nodes.LoadImage.VALIDATE_INPUTS(image)
