"""Anima Detailer: redraws the parts of an image you name or paint, and keeps the original wherever the new one is not better."""
import re

import numpy as np
import scipy.ndimage
import torch

import comfy.utils
import folder_paths

from .anima_interpreter_nodes import IS_WRITER, REFUSED, _ask, check_vision, load_writer
from .anima_ksampler_nodes import (
    ANIMA_SAMPLER_LIST, ANIMA_SCHEDULER_LIST, _decode_or_placeholder, _pass_seed, refining_shift, run_anima_ksampler_pass, turbo_pass,
)
from .anima_pipeline_nodes import check_anima_vae

MASK_ONLY = "off (only the painted mask)"
FIND = (
    "Find {thing} in this image. Each one gets its own box. Include small and partly hidden ones. Answer only with a JSON list of boxes as "
    "[x_min, y_min, x_max, y_max], with coordinates normalised to 0-1000 (0,0 top-left, 1000,1000 bottom-right). Answer [] if there is none."
)
# Asked for a dog that was not there, the 9B boxed a bush
CHECK = "This is a piece of a drawing. Does it show {thing}, whole or in part? Answer only YES or NO."
# Asked about one hand alone it calls every hand good; between two it sees the broken one
JUDGE = (
    "Two versions of the same piece of a drawing, side by side. In which one does {thing} look more like real, complete {thing}, "
    "with every part clear and in its place? Answer only LEFT or RIGHT."
)
BETTER = 0.6  # measured on 32 redrawn hands: below it the 9B's preference is noise
# With the prompt of the whole scene, Anima painted a tiny gardener inside the gardener's hand
DESCRIBE = """This is a close-up cut from a drawing, where {thing} may be badly drawn. Describe the close-up for a painter who will draw it again, as it should look.
- Start with {thing}: whose, what it does or holds, from which side it is seen, with its colours. Then what touches it, and the background in a few words.
- Only what is inside this close-up. No whole people, no faces that are not seen.
- Never speak of mistakes, quality or "the drawing". One or two sentences, at most 40 words. Answer only with them."""
BOX = re.compile(r"\[\s*" + r"\s*,\s*".join([r"(\d+(?:\.\d+)?)"] * 4) + r"\s*\]")
SAME_PART = 0.7  # boxes that overlap this much are one part read twice
BOX_GROW = 1.15  # the 9B's boxes are tight: fingertips touch the edge
MAX_SAMPLED = 1536
CLOSE = 1.6  # what the 9B looks at to check and compare a part, in times its size
JUDGED = 640


def read_boxes(answer, width, height):
    boxes = []
    for found in BOX.finditer(answer):
        x1, y1, x2, y2 = (min(1000.0, float(v)) / 1000 for v in found.groups())
        box = (min(x1, x2) * width, min(y1, y2) * height, max(x1, x2) * width, max(y1, y2) * height)
        if box[2] - box[0] >= 2 and box[3] - box[1] >= 2 and all(overlap(box, other) < SAME_PART for other in boxes):
            boxes.append(box)
    return boxes


def overlap(a, b):
    shared = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def grow(box, factor, width, height):
    """The box times factor around its centre, inside the image, in whole pixels."""
    cx, cy, w, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, (box[2] - box[0]) * factor / 2, (box[3] - box[1]) * factor / 2
    return max(0, int(cx - w)), max(0, int(cy - h)), min(width, int(np.ceil(cx + w))), min(height, int(np.ceil(cy + h)))


def resize(image, width, height):
    return comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1).clamp(0, 1)


def painted_parts(mask, width, height):
    """[(box, mask)] of each separate spot of a painted mask, the largest first."""
    if mask.shape[-2:] != (height, width):
        mask = torch.nn.functional.interpolate(mask[None, None], size=(height, width), mode="bilinear")[0, 0]
    spots, count = scipy.ndimage.label(mask.numpy() > 0.1, structure=np.ones((3, 3)))
    parts = [((x.start, y.start, x.stop, y.stop), (spots == i + 1).astype(np.float32)) for i, (y, x) in enumerate(scipy.ndimage.find_objects(spots, count))]
    return sorted(parts, key=lambda part: -part[1].sum())


def look(writer, question, image, length):
    return _ask(writer, question, length, image=resize(image, *judged_size(image.shape[2], image.shape[1])))


def find_parts(writer, image, thing):
    height, width = image.shape[1:3]
    parts = []
    for box in read_boxes(_ask(writer, FIND.format(thing=thing), 600, image=image), width, height):
        x1, y1, x2, y2 = grow(box, CLOSE, width, height)
        if not look(writer, CHECK.format(thing=thing), image[:, y1:y2, x1:x2], 4).upper().startswith("YES"):
            continue
        mask = np.zeros((height, width), np.float32)
        a, b, c, d = grow(box, BOX_GROW, width, height)
        mask[b:d, a:c] = 1
        parts.append((box, mask))
    return parts


def judged_size(width, height):
    scale = JUDGED / max(width, height)
    return max(32, round(width * scale)), max(32, round(height * scale))


def left_over_right(writer, question, image):
    """How much more the 9B wants to answer LEFT than RIGHT: the word alone is nearly always LEFT."""
    model = writer.cond_stage_model
    transformer = getattr(model, model.clip).transformer
    read, seen = transformer.logits, []
    transformer.logits = lambda x: seen.append(read(x)) or seen[-1]
    try:
        _ask(writer, question, 1, image=image)
    finally:
        del transformer.logits
    words = getattr(writer.tokenizer, writer.tokenizer.clip).tokenizer
    left, right = (seen[0][0, -1, words(word)["input_ids"][0]] for word in ("LEFT", "RIGHT"))
    return float(left - right)


def preference(writer, thing, old, new):
    """Above 0 the 9B prefers the new one. Asked in both orders, its lean to the left cancels out."""
    old, new = (resize(x, *judged_size(x.shape[2], x.shape[1])) for x in (old, new))
    gap = torch.ones(1, old.shape[1], 20, 3)
    question = JUDGE.format(thing=thing)
    return (left_over_right(writer, question, torch.cat([new, gap, old], 2)) - left_over_right(writer, question, torch.cat([old, gap, new], 2))) / 2


def draw_box(image, box, color):
    line = max(2, round(max(image.shape) / 400))
    x1, y1, x2, y2 = grow(box, 1, image.shape[1], image.shape[0])
    for rows, cols in ((slice(y1, y1 + line), slice(x1, x2)), (slice(max(0, y2 - line), y2), slice(x1, x2)),
                       (slice(y1, y2), slice(x1, x1 + line)), (slice(y1, y2), slice(max(0, x2 - line), x2))):
        image[rows, cols] = torch.tensor(color)


class HaDeSAnimaDetailer:
    @classmethod
    def INPUT_TYPES(s):
        writers = [f for f in folder_paths.get_filename_list("text_encoders") if IS_WRITER.search(f) and "9b_adapter" not in f.lower()]
        writers.sort(key=lambda f: "vision" not in f.lower())
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("MODEL", {"tooltip": "The Anima model that made the image, or another one."}),
                "clip": ("CLIP", {"tooltip": "Anima's own text encoder: each part gets its own prompt."}),
                "vae": ("VAE", {"tooltip": "Anima's VAE."}),
                "negative": ("CONDITIONING",),
                "fix": ("STRING", {"default": "hands", "tooltip": "What to redraw, in your words: hands, the face, the sword. Several, separated by commas. Without the 9B, describe what the mask covers: a hand holding a cup."}),
                "fixed_words": ("STRING", {"default": "masterpiece, best quality, score_7, safe", "tooltip": "They go before the prompt of each part, exactly as written: quality tags, and the artist or the LoRA words of the image."}),
                "writer": (writers + [MASK_ONLY], {"tooltip": "A 9B with vision, such as qwen3.5_9b_anima_vision: it finds what you ask for and compares before and after. Off: paint a mask."}),
                "denoise": ("FLOAT", {"default": 0.6, "min": 0.05, "max": 1.0, "step": 0.01, "tooltip": "How much each part changes. Lower it for a face that must stay the same, to 0.4-0.5."}),
                "tries": ("INT", {"default": 3, "min": 1, "max": 12, "tooltip": "Versions of each part, each with another seed. The 9B keeps the best. Without the 9B only one is made."}),
                "only_if_better": ("BOOLEAN", {"default": True, "tooltip": "On: a part changes only if the 9B prefers the new one. Off: it always changes, to the best of the tries."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "steps": ("INT", {"advanced": True, "default": 20, "min": 1, "max": 100, "tooltip": "Steps for each version. A turbo on the turbo input sets its own."}),
                "cfg": ("FLOAT", {"advanced": True, "default": 4.5, "min": 0.0, "max": 20.0, "step": 0.1}),
                "sampler_name": (ANIMA_SAMPLER_LIST, {"advanced": True, "default": "euler"}),
                "scheduler": (ANIMA_SCHEDULER_LIST, {"advanced": True, "default": "simple"}),
                "surroundings": ("FLOAT", {"advanced": True, "default": 2.5, "min": 1.0, "max": 4.0, "step": 0.1, "tooltip": "How much of the image around each part Anima sees while it redraws it, in times its size."}),
                "crop_size": ("INT", {"advanced": True, "default": 1024, "min": 512, "max": MAX_SAMPLED, "step": 32, "tooltip": "Each part is enlarged to this size, redrawn and put back."}),
                "feather": ("INT", {"advanced": True, "default": 16, "min": 0, "max": 128, "tooltip": "Soft edge between the new part and the image, in pixels."}),
                "max_parts": ("INT", {"advanced": True, "default": 8, "min": 1, "max": 64, "tooltip": "At most this many parts per image, the largest first."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Paint what to redraw (right click on the loaded image, Open in MaskEditor). Each separate spot is one part, and the 9B does not search."}),
                "turbo": ("HADES_ANIMA_TURBO", {"tooltip": "Anima Turbo LoRA: applied to the model, and its steps, CFG, sampler and scheduler replace this node's."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "mask", "boxes", "info")
    FUNCTION = "detail"
    CATEGORY = "HaDeS/Anima Samplers"
    DESCRIPTION = "Redraws the parts you name (with the 9B Vision) or paint in a mask, several times each, and keeps the original where no version is better."

    def detail(self, image, model, clip, vae, negative, fix, fixed_words, writer, denoise, tries, only_if_better, seed, steps, cfg, sampler_name, scheduler,
               surroundings, crop_size, feather, max_parts, mask=None, turbo=None):
        check_anima_vae(vae)
        painted = mask is not None and bool((mask > 0.1).any())
        things = [x.strip() for x in fix.split(",") if x.strip()]
        if writer == MASK_ONLY:
            if not painted:
                raise ValueError("Anima Detailer: without a 9B, paint what to redraw and connect the mask. To find it by name, choose a 9B with vision in writer.")
            nine, tries = None, 1
        else:
            if not things and not painted:
                raise ValueError("Anima Detailer: write in fix what to redraw, such as hands.")
            check_vision("Anima Detailer", writer)
            nine = load_writer(writer)
        model, steps, cfg, sampler_name, scheduler = turbo_pass(model, turbo, steps, cfg, sampler_name, scheduler)
        shift = refining_shift(turbo, 0.0)

        # Find everything, draw everything, judge everything: on a small card the 9B and Anima take turns only once
        image = image[..., :3].cpu().float()
        height, width = image.shape[1:3]
        jobs, prompts, lines, skipped = [], [], [], 0
        for b in range(image.shape[0]):
            picture = image[b:b + 1]
            if painted:
                parts = [(fix.strip() or "the main thing in it", *part) for part in painted_parts(mask[b % mask.shape[0]].cpu().float(), width, height)]
            else:
                parts = [(thing, *part) for thing in things for part in find_parts(nine, picture, thing)]
                parts.sort(key=lambda part: -part[2].sum())
            for thing, box, part_mask in parts[:max_parts]:
                longest = max(box[2] - box[0], box[3] - box[1])
                region = grow(box, max(1.0, min(surroundings, (MAX_SAMPLED - 2) / longest)), width, height)
                if longest > MAX_SAMPLED:
                    skipped += 1
                    lines.append(f"image {b + 1}: {thing} left as it is, larger than {MAX_SAMPLED} px")
                    continue
                part_mask = scipy.ndimage.gaussian_filter(part_mask, feather / 2) if feather else part_mask
                text = fix.strip()
                if nine is not None:
                    written = look(nine, DESCRIBE.format(thing=thing), picture[:, region[1]:region[3], region[0]:region[2]], 90)
                    text = thing if not written or REFUSED.match(written) else written
                jobs.append((b, thing, box, region, torch.from_numpy(part_mask)))
                prompts.append(", ".join(x for x in (fixed_words.strip().strip(","), text) if x))

        positives = [clip.encode_from_tokens_scheduled(clip.tokenize(text)) for text in prompts]
        versions = []
        for n, (b, thing, box, (x1, y1, x2, y2), part_mask) in enumerate(jobs):
            crop, soft = image[b:b + 1, y1:y2, x1:x2], part_mask[y1:y2, x1:x2]
            scale = max(1.0, crop_size / max(x2 - x1, y2 - y1))
            w, h = (max(64, round(side * scale / 16) * 16) for side in (x2 - x1, y2 - y1))
            latent = {"samples": vae.encode(resize(crop, w, h)), "noise_mask": torch.nn.functional.interpolate(soft[None, None], size=(h // 8, w // 8), mode="bilinear")}
            made = []
            for t in range(tries):
                drawn, _ = run_anima_ksampler_pass(model, _pass_seed(seed, n * tries + t), steps, cfg, sampler_name, scheduler, positives[n], negative, latent, denoise, shift)
                made.append(resize(_decode_or_placeholder(vae, drawn["samples"])[:1, ..., :3].cpu().float(), x2 - x1, y2 - y1))
            versions.append(made)

        out, boxes, changed = image.clone(), image.clone(), torch.zeros(image.shape[:3])
        fixed = 0
        for (b, thing, box, (x1, y1, x2, y2), part_mask), made, text in zip(jobs, versions, prompts):
            a, c, d, e = grow(box, CLOSE, width, height)
            close = lambda crop: crop[:, max(c, y1) - y1:min(e, y2) - y1, max(a, x1) - x1:min(d, x2) - x1]
            soft = part_mask[y1:y2, x1:x2, None]
            if nine is None:
                winner, score = 1, ""
            else:
                old = image[b:b + 1, y1:y2, x1:x2]
                scores = [preference(nine, thing, close(old), close(torch.lerp(old, new, soft))) for new in made]
                winner = scores.index(max(scores)) + 1
                score = f" ({max(scores):+.2f})"
                if only_if_better and max(scores) < BETTER:
                    winner = 0
            if winner:
                fixed += 1
                out[b, y1:y2, x1:x2] = torch.lerp(out[b, y1:y2, x1:x2], made[winner - 1][0], soft)
                changed[b] = torch.maximum(changed[b], part_mask)
            draw_box(boxes[b], box, (0.3, 0.9, 0.5) if winner else (0.6, 0.6, 0.6))
            lines.append(f"image {b + 1}: {thing} {[round(v) for v in box]} " + (f"version {winner} of {tries}" if winner else "the original was better") + f"{score}\n    {text}")
        found = len(jobs) + skipped
        info = "\n".join([f"HaDeS Anima Detailer | {found} found, {fixed} redrawn | denoise {denoise:.2f} | {tries} tries | {steps} steps | CFG {cfg:g} | {sampler_name} / {scheduler} | seed {seed}", *lines])
        return {"ui": {"parts": [[found, fixed]]}, "result": (out, changed, boxes, info)}
