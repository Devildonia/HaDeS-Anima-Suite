"""Anima Image Compare: up to four versions of a picture in one viewer, which finds each part that changed."""
import scipy.ndimage
import torch

import nodes

SEARCH_SIDE = 768  # changes are searched in a copy of this size
CHANGED = 10 / 255  # a pixel changes from here on: a rerun or the PNG rounding stay below it
SMALLEST = 12  # pixels of that copy, below which a spot is noise
ALL_OVER = 0.5  # of the image: no separate parts to visit
MOST_PARTS = 24
MOST_PICTURES = 32


def shrink(picture, width, height):
    return torch.nn.functional.interpolate(picture[None, ..., :3].movedim(-1, 1).cpu().float(), size=(height, width), mode="area")[0]


def changed_parts(pictures):
    """[x1, y1, x2, y2] from 0 to 1 of each part that differs from the first picture, the largest first; None when it changed all over."""
    height, width = pictures[0].shape[:2]
    scale = min(1.0, SEARCH_SIDE / max(width, height))
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    first, *others = [shrink(picture, w, h) for picture in pictures]
    changed = (torch.stack([(other - first).abs().amax(0) for other in others]).amax(0) > CHANGED).numpy()
    if changed.mean() > ALL_OVER:
        return None
    # Spots closer than this belong to the same part: the fingers of a hand
    near = scipy.ndimage.maximum_filter(changed, size=2 * max(3, round(max(w, h) / 100)) + 1)
    labels, _ = scipy.ndimage.label(near)
    labels[~changed] = 0
    parts = []
    for n, place in enumerate(scipy.ndimage.find_objects(labels), 1):
        if place is None or (labels[place] == n).sum() < SMALLEST:
            continue
        y, x = place
        parts.append([x.start / w, y.start / h, x.stop / w, y.stop / h])
    return sorted(parts, key=lambda p: -(p[2] - p[0]) * (p[3] - p[1]))[:MOST_PARTS]


class HaDeSAnimaImageCompare:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image_a": ("IMAGE", {"tooltip": "The image the others are compared with, such as the one before the Detailer."}),
                "names": ("STRING", {"default": "", "tooltip": "Optional. What to call each image, in order, separated by commas: before, after."}),
            },
            "optional": {f"image_{x}": ("IMAGE", {"tooltip": "Another version. It can have another size: each image is shown with its own pixels."}) for x in "bcd"},
        }

    RETURN_TYPES = ()
    FUNCTION = "compare"
    OUTPUT_NODE = True
    CATEGORY = "HaDeS/Anima Pipeline"
    DESCRIPTION = "Up to four versions of an image under a slider or side by side. It takes you to each part that changed, and with Blind you vote without knowing which is which."

    def compare(self, image_a, names, image_b=None, image_c=None, image_d=None):
        given = [(x, image) for x, image in zip("ABCD", (image_a, image_b, image_c, image_d)) if image is not None]
        files = [nodes.PreviewImage().save_images(image[:MOST_PICTURES], filename_prefix="hades_compare")["ui"]["images"] for _, image in given]
        pictures = []
        for n in range(max(map(len, files))):
            shown = [image[min(n, len(image) - 1)] for _, image in given]
            pairs = {f"{i}{j}": changed_parts([shown[i], shown[j]]) for i in range(len(shown)) for j in range(i + 1, len(shown))}
            pictures.append({
                "images": [saved[min(n, len(saved) - 1)] for saved in files],
                "changes": {**pairs, "all": pairs["01"] if len(shown) == 2 else changed_parts(shown) if len(shown) > 2 else []},
            })
        return {"ui": {"letters": [x for x, _ in given], "pictures": pictures}}
