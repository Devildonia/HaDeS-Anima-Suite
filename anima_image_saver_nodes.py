import collections
import hashlib
import json
import os
import re
import time

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths
from comfy.cli_args import args

from . import parse_info_meta
from .anima_multi_lora_nodes import active_lora_rows

SAMPLER_NODES = ("ksampler", "ksampler_dual", "ksampler_triple")
MODEL_FILE_EXTENSIONS = (".safetensors", ".sft", ".gguf", ".ckpt", ".pt", ".pth")

# ==============================================================================
# WHAT EACH NODE DID - kept so the Image Saver needs no cable besides the images
# ==============================================================================
# The workflow only holds the widgets: the settings a profile, a turbo LoRA or a linked seed ended up with, and the prompt the
# Prompt Studio wrote, exist when the node runs. Strings only, the newest 512 nodes.
_RECORDS = collections.OrderedDict()
_RECORDS_MAX = 512


def node_signature(prompt, node_id, memo):
    """Hash of a node's id, class and inputs, with links followed: what ComfyUI's own cache depends on, so a node it did not
    run again is found by the record of the run that produced its cached output."""
    if node_id not in memo:
        memo[node_id] = "loop"
        node = prompt.get(node_id, {})
        parts = {k: [node_signature(prompt, str(v[0]), memo), v[1]] if is_link(v) else v for k, v in node.get("inputs", {}).items()}
        memo[node_id] = hashlib.sha1(json.dumps([node_id, node.get("class_type"), parts], sort_keys=True, default=str).encode()).hexdigest()
    return memo[node_id]


def record_outputs(cls):
    """Makes a node keep its text outputs for the Image Saver. Its inputs and outputs do not change: the two it gains are hidden."""
    input_types, run = cls.INPUT_TYPES, getattr(cls, cls.FUNCTION)

    def recorded_input_types(_cls):
        types = input_types()
        return {**types, "hidden": {**types.get("hidden", {}), "hades_prompt": "PROMPT", "hades_node_id": "UNIQUE_ID"}}

    def recorded_run(self, *run_args, hades_prompt=None, hades_node_id=None, **kwargs):
        result = run(self, *run_args, **kwargs)
        if hades_prompt is not None:
            outputs = result["result"] if isinstance(result, dict) else result
            key = node_signature(hades_prompt, str(hades_node_id), {})
            _RECORDS[key] = [out if isinstance(out, str) else None for out in outputs]
            _RECORDS.move_to_end(key)
            while len(_RECORDS) > _RECORDS_MAX:
                _RECORDS.popitem(last=False)
        return result

    cls.INPUT_TYPES = classmethod(recorded_input_types)
    cls.FUNCTION = "recorded_run"
    cls.recorded_run = recorded_run


# ==============================================================================
# READING THE WORKFLOW UP FROM THE IMAGES
# ==============================================================================
def is_link(value):
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], (str, int)) and isinstance(value[1], int)


def walk_up(prompt, link, follow=lambda name, inputs, slot: True):
    """(node id, output slot) of every node upstream of a link, nearest first."""
    queue, seen = collections.deque([link]), set()
    while queue:
        node_id, slot = queue.popleft()
        node_id = str(node_id)
        if node_id in seen or node_id not in prompt:
            continue
        seen.add(node_id)
        yield node_id, slot
        inputs = prompt[node_id].get("inputs", {})
        queue.extend(v for k, v in inputs.items() if is_link(v) and follow(k, inputs, slot))


def same_side(name, inputs, slot):
    """Nodes that take both conditionings (ControlNet, inpaint) return the positive first and the negative second."""
    if slot > 1 or not (is_link(inputs.get("positive")) and is_link(inputs.get("negative"))):
        return True
    return name == ("positive", "negative")[slot]


def read_text(prompt, link, records):
    """The prompt text behind a conditioning or text link: what the Prompt Studio wrote, or the text typed in another node."""
    # A clip cable carries no text, and may come from the node that wrote it; "original" is what was typed before it
    for node_id, slot in walk_up(prompt, link, follow=lambda name, inputs, slot: name not in ("clip", "original") and same_side(name, inputs, slot)):
        node = prompt[node_id]
        if node["class_type"] == "ConditioningZeroOut":
            return ""
        if node["class_type"] == "HaDeSAnimaPromptStudio":
            record = records(node_id)
            return record[2 + slot % 2] if record and slot < 4 else ""  # positive, negative, positive_string, negative_string
        if (node["class_type"], slot == 0) in (("HaDeSAnimaPromptInterpreter", True), ("HaDeSAnimaPromptBoard", False)):
            record = records(node_id)
            return record[slot] if record else ""
        for name in ("text", "value", "string"):
            if isinstance(node["inputs"].get(name), str):
                return node["inputs"][name]
    return ""


def read_models(prompt, link):
    """[(folder, file)] of the diffusion models behind a model link: one, or several when the workflow merges them."""
    found = []
    for node_id, _ in walk_up(prompt, link, follow=lambda name, inputs, slot: "model" in name.lower()):
        inputs = prompt[node_id].get("inputs", {})
        if any(is_link(v) and "model" in k.lower() for k, v in inputs.items()):
            continue
        for name, value in inputs.items():
            if not isinstance(value, str) or not value.lower().endswith(MODEL_FILE_EXTENSIONS) or not re.search("model|unet|ckpt", name):
                continue
            folder = next((f for f in ("diffusion_models", "checkpoints") if folder_paths.get_full_path(f, value)), None)
            if (folder, value) not in found:
                found.append((folder, value))
    return found


def read_loras(prompt, node_ids):
    """{file: strength} of the LoRAs the given nodes apply."""
    loras = {}
    for node_id in node_ids:
        inputs = prompt[node_id].get("inputs", {})
        if prompt[node_id]["class_type"] == "HaDeSAnimaPredictiveMultiLoraLoader":
            rows = [(inputs.get(f"lora_{i}"), inputs.get(f"strength_{i}")) for i in range(1, 5) if inputs.get("enable_all") and inputs.get(f"on_{i}")]
        elif prompt[node_id]["class_type"] == "HaDeSAnimaMultiLora":
            loras_text = inputs.get("loras")
            rows = [row[:2] for row in active_lora_rows(loras_text)] if inputs.get("enabled") and isinstance(loras_text, str) else []
        elif prompt[node_id]["class_type"] == "HaDeSAnimaTurbo":
            continue  # the KSampler's record says whether it was on
        else:
            rows = [(inputs.get("lora_name"), inputs.get("strength_model"))]
        for name, strength in rows:
            if isinstance(name, str) and name != "None" and strength != 0:
                loras.setdefault(name, None if is_link(strength) else strength)  # a strength from a cable is not in the workflow
    return loras


def read_generation(prompt, node_id):
    """What made the images linked to this node: settings of the nearest Anima KSampler, prompts, model files and LoRAs."""
    memo = {}

    def records(nid):
        key = node_signature(prompt, nid, memo)
        if key in _RECORDS:
            _RECORDS.move_to_end(key)
        return _RECORDS.get(key)

    link = prompt.get(node_id, {}).get("inputs", {}).get("images")
    if not is_link(link):
        return None
    upstream = [nid for nid, _ in walk_up(prompt, link)]
    # A LoRA that only reaches the text side (the 9B Interpreter's model input, a clip) does not draw
    drawing = walk_up(prompt, link, follow=lambda name, inputs, slot: not name.startswith(("positive", "negative", "conditioning", "clip")))
    generation, loras = None, read_loras(prompt, [nid for nid, _ in drawing])
    for nid in upstream:
        meta = next((m for m in map(parse_info_meta, filter(None, records(nid) or [])) if m), None)
        if meta is None or meta["node"] not in SAMPLER_NODES:
            continue
        if meta.get("turbo"):
            loras.setdefault(meta["turbo"], meta["turbo_strength"])
        for name, strength in meta.get("turbos", {}).items():
            loras.setdefault(name, strength)
        if generation is None:
            inputs = prompt[nid]["inputs"]
            generation = {
                **{k: meta[k] for k in ("steps", "sampler", "scheduler", "cfg", "seed", "width", "height", "denoise", "flow_shift")},
                "positive": read_text(prompt, inputs["positive"], records), "negative": read_text(prompt, inputs["negative"], records),
                "models": read_models(prompt, inputs["model"]),
            }
    if generation is not None:
        generation["loras"] = loras
    return generation


# ==============================================================================
# A1111 PARAMETERS
# ==============================================================================
_HASHES = {}


def file_hash(path):
    """First 10 characters of the file's SHA256 (AutoV2, what Civitai links resources by), read once while the file does not change."""
    stat = os.stat(path)
    key = (path, stat.st_size, stat.st_mtime_ns)
    if key not in _HASHES:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 24):
                digest.update(chunk)
        _HASHES[key] = digest.hexdigest()[:10]
    return _HASHES[key]


def stem(name):
    return os.path.splitext(os.path.basename(name.replace("\\", "/")))[0]


def model_label(models):
    return stem(models[0][1]) if len(models) == 1 else " + ".join(stem(name) for _, name in models)


def format_parameters(gen, with_hashes):
    fields = [
        ("Steps", gen["steps"]), ("Sampler", gen["sampler"]), ("Schedule type", gen["scheduler"]), ("CFG scale", f"{gen['cfg']:g}"),
        ("Seed", gen["seed"]), ("Size", f"{gen['width']}x{gen['height']}"),
    ]
    hashes = {}
    if len(gen["models"]) == 1:
        folder, name = gen["models"][0]
        if with_hashes and folder:
            hashes["model"] = file_hash(folder_paths.get_full_path(folder, name))
            fields.append(("Model hash", hashes["model"]))
        fields.append(("Model", stem(name)))
    elif gen["models"]:
        fields.append(("Model", f"merge: {model_label(gen['models'])}"))
    if gen["denoise"] < 1.0:
        fields.append(("Denoising strength", f"{gen['denoise']:g}"))
    fields.append(("Shift", f"{gen['flow_shift']:g}"))
    lora_tags, lora_hashes = {}, {}
    for name, strength in gen["loras"].items():
        label = stem(name) if stem(name) not in lora_tags else os.path.splitext(name)[0].replace("\\", "/")
        lora_tags[label] = f"<lora:{label}>" if strength is None else f"<lora:{label}:{strength:g}>"
        path = folder_paths.get_full_path("loras", name) if with_hashes else None
        if path:
            lora_hashes[label] = hashes[f"lora:{label}"] = file_hash(path)
    if lora_hashes:
        fields.append(("Lora hashes", '"' + ", ".join(f"{k}: {v}" for k, v in lora_hashes.items()) + '"'))
    if hashes:
        fields.append(("Hashes", json.dumps(hashes)))
    fields.append(("Version", "ComfyUI, HaDeS Anima Suite"))
    lines = [" ".join([gen["positive"].strip(), *lora_tags.values()]).strip()]
    if gen["negative"].strip():
        lines.append(f"Negative prompt: {gen['negative'].strip()}")
    return "\n".join([*lines, ", ".join(f"{k}: {v}" for k, v in fields)])


def expand_filename(prefix, gen, now=None):
    """%seed%, %model%, %steps%, %cfg%, %sampler% and the %date:yyyy-MM-dd% of the core Save Image, which the frontend only fills in there."""
    now = now or time.localtime()
    date = {"yyyy": "%Y", "yy": "%y", "MM": "%m", "dd": "%d", "hh": "%H", "mm": "%M", "ss": "%S"}
    prefix = re.sub("%date:([^%]*)%", lambda m: re.sub("yyyy|yy|MM|dd|hh|mm|ss", lambda t: time.strftime(date[t[0]], now), m[1]).replace(":", "-"), prefix)
    values = {"seed": "", "model": "image", "steps": "", "cfg": "", "sampler": ""}
    if gen is not None:
        values = {"seed": gen["seed"], "model": model_label(gen["models"]) or "image", "steps": gen["steps"], "cfg": f"{gen['cfg']:g}", "sampler": gen["sampler"]}
    for name, value in values.items():
        prefix = prefix.replace(f"%{name}%", re.sub(r'[\\/:*?"<>|]+', "_", str(value)))
    return prefix.rstrip("_ ")


# ==============================================================================
# NODE 29: HaDeS Anima Image Saver
# ==============================================================================
class HaDeSAnimaImageSaver:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The only cable it needs: the settings are read from the Anima nodes that made the images."}),
                "filename_prefix": ("STRING", {"default": "Anima/%model%_%seed%", "tooltip": "Folder and name inside ComfyUI/output. It can use %seed%, %model%, %steps%, %cfg%, %sampler% and %date:yyyy-MM-dd%."}),
                "write_metadata": ("BOOLEAN", {"default": True, "tooltip": "Write the prompt, settings, model and LoRAs in the PNG, in the A1111 format that Civitai and most image browsers read."}),
                "embed_workflow": ("BOOLEAN", {"default": True, "tooltip": "Write the workflow in the PNG, so dropping the image on ComfyUI opens it. The workflow also holds the prompt and file names: turn both off to share an image without them."}),
                "hashes": ("BOOLEAN", {"advanced": True, "default": True, "tooltip": "Write the model and LoRA hashes Civitai links them by. The first save of a session reads each file once. Nothing is looked up online."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("parameters",)
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "HaDeS/Anima Pipeline"
    DESCRIPTION = "Saves PNG images with their prompt, settings, model and LoRAs, read from the Anima nodes that made them."

    def save_images(self, images, filename_prefix, write_metadata, embed_workflow, hashes, prompt=None, extra_pnginfo=None, unique_id=None):
        generation = read_generation(prompt, str(unique_id)) if prompt else None
        parameters = format_parameters(generation, hashes and write_metadata) if generation else ""

        pnginfo = PngInfo()
        if write_metadata and parameters and not args.disable_metadata:
            pnginfo.add_text("parameters", parameters)
            pnginfo.add_text("hades_anima", json.dumps(generation))
        if embed_workflow and not args.disable_metadata:
            for name, value in {"prompt": prompt, **(extra_pnginfo or {})}.items():
                if value is not None:
                    pnginfo.add_text(name, json.dumps(value))

        prefix = expand_filename(filename_prefix, generation)
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(prefix, folder_paths.get_output_directory(), images[0].shape[1], images[0].shape[0])
        saved = []
        for i, image in enumerate(images):
            file = f"{filename.replace('%batch_num%', str(i))}_{counter + i:05}_.png"
            pixels = np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(os.path.join(folder, file), pnginfo=pnginfo, compress_level=4)
            saved.append({"filename": file, "subfolder": subfolder, "type": "output"})
        summary = {k: generation[k] for k in ("steps", "cfg", "sampler", "seed")} | {"loras": len(generation["loras"])} if generation else None
        return {"ui": {"images": saved, "generation": [summary]}, "result": (parameters,)}
