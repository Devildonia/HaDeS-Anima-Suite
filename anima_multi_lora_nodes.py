import json
import logging

from . import HaDeSAnimaLoraBlockWeight, add_lora_by_group, format_info, load_anima_lora_patches
from .anima_ksampler_nodes import read_turbo_lora

logger = logging.getLogger("HaDeSAnimaSuite")

GROUPS = tuple(HaDeSAnimaLoraBlockWeight.GROUPS)


def active_lora_rows(loras):
    """[(name, strength, groups)] of the rows switched on in the node's list."""
    try:
        rows = json.loads(loras or "[]") or []
    except json.JSONDecodeError as e:
        raise ValueError(f"HaDeS Anima Multi-LoRA: the LoRA list is not valid JSON ({e}).") from e
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError('HaDeS Anima Multi-LoRA: the LoRA list must look like [{"name": "a.safetensors", "strength": 1.0}].')
    weight = lambda value: 1.0 if value is None else float(value)
    active = [(row.get("name"), weight(row.get("strength")), {g: weight(w) for g, w in (row.get("groups") or {}).items()})
              for row in rows if row.get("on", True)]
    return [row for row in active if row[0] and row[1] != 0.0]


class HaDeSAnimaMultiLora:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off passes the model and CLIP through and keeps the list."}),
                "loras": ("STRING", {"default": "[]", "tooltip": 'The list the rows edit, as JSON: [{"name": "a.safetensors", "on": true, "strength": 1.0, "groups": {"blocks_00_04": 1.0, "other_layers": 1.0}}]. "groups" is optional.'}),
                "protect_llm_adapter": ("BOOLEAN", {"advanced": True, "default": True, "tooltip": "Leaves out the llm_adapter weights of the LoRAs that have them."}),
            },
            "optional": {
                "clip": ("CLIP", {"tooltip": "Only for LoRAs that also train the text encoder."}),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "STRING")
    RETURN_NAMES = ("MODEL", "CLIP", "info")
    FUNCTION = "apply_loras"
    CATEGORY = "HaDeS/Anima Mergers"
    DESCRIPTION = "Any number of LoRAs, each with its own switch, strength and optional strength per group of blocks."

    def apply_loras(self, model, enabled, loras, protect_llm_adapter=True, clip=None):
        rows = active_lora_rows(loras) if enabled else []
        lines = [f"HaDeS Anima Multi-LoRA | LoRAs applied: {len(rows)}" if enabled else "HaDeS Anima Multi-LoRA | off"]
        if rows:
            model = model.clone()
            clip = clip.clone() if clip is not None else None
        for name, strength, groups in rows:
            patches, note = load_anima_lora_patches(name, model, clip, protect_llm_adapter=protect_llm_adapter)
            clip_patches = add_lora_by_group(model, patches, strength, [groups.get(g, 1.0) for g in GROUPS], groups.get("other_layers", 1.0))
            if clip_patches and clip is not None:
                clip.add_patches(clip_patches, strength)
            line = f"{name} {strength:+.2f}"
            changed = {g: w for g, w in groups.items() if w != 1.0}
            if changed:
                line += " | " + ", ".join(f"{g} x{w:.2f}" for g, w in changed.items())
            if note:
                line += f" | {note}"
            if not patches:
                line += " | no weights for this model: not an Anima LoRA?"
                logger.warning("[HaDeS Multi-LoRA] %s has no weights for this model", name)
            recipe = read_turbo_lora(name)[1]
            if recipe:
                line += f" | few-step LoRA ({recipe['steps']} steps, CFG {recipe['cfg']:g}): Anima Turbo LoRA also sets the KSampler"
            lines.append(line)
        return (model, clip, format_info("\n".join(lines), "multi_lora", active_loras=len(rows), protect_adapter=bool(protect_llm_adapter)))
