import difflib
import re

from .anima_image_saver_nodes import is_link
from .anima_interpreter_nodes import MAX_PIECES, count_pieces

WORD = re.compile(r"\d+(?:\.\d+)+|[^\W_]+(?:['’][^\W_]+)*")
BOARD_OUTPUTS = ("board", "quality", "positive", "negative", "character", "artist")
TEXT_INPUTS = ("text", "value", "string", "prompt")


def read_original(prompt, link):
    """What was typed at the start of a text cable, or None when the cable starts in a node that makes its own text."""
    seen = set()
    while is_link(link):
        node_id, slot = str(link[0]), link[1]
        if node_id in seen or node_id not in prompt:
            return None
        seen.add(node_id)
        inputs = prompt[node_id].get("inputs", {})
        if prompt[node_id]["class_type"] == "HaDeSAnimaPromptStudio":
            if slot not in (2, 3):  # positive_string, negative_string
                return None
            side = ("positive", "negative")[slot - 2]
            board, link = inputs.get("board"), inputs.get(f"{side}_prompt")
            if is_link(board) and not is_link(link):
                link = prompt.get(str(board[0]), {}).get("inputs", {}).get(side)
        elif prompt[node_id]["class_type"] == "HaDeSAnimaPromptBoard":
            link = inputs.get(BOARD_OUTPUTS[slot])
        else:
            link = next((inputs[name] for name in TEXT_INPUTS if name in inputs), None)
    return link if isinstance(link, str) and link.strip() else None


def compare(original, text):
    """(parts, words added, words removed). parts: [kind, text] with kind same, added or removed; None when the text is another
    wording or another language, where marking every word would say nothing."""
    before, after = list(WORD.finditer(original)), list(WORD.finditer(text))
    a, b = [m[0].lower() for m in before], [m[0].lower() for m in after]
    blocks = [list(op) for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()]
    added = sum(j2 - j1 for tag, _, _, j1, j2 in blocks if tag != "equal")
    removed = sum(i2 - i1 for tag, i1, i2, _, _ in blocks if tag != "equal")

    asked = {w for w in a if len(w) > 3} or set(a)
    if len(asked & set(b)) < 0.35 * len(asked):
        return None, added, removed

    merged = []
    for n, (tag, i1, i2, j1, j2) in enumerate(blocks):
        # A lone "a" or "of" between two changes is a coincidence
        same = tag == "equal" and not (0 < n < len(blocks) - 1 and i2 - i1 <= 2 and all(len(w) <= 3 and w.isalpha() for w in a[i1:i2]))
        if merged and not same and not merged[-1][0]:
            merged[-1][2], merged[-1][4] = i2, j2
        else:
            merged.append([same, i1, i2, j1, j2])

    parts = []
    for same, i1, i2, j1, j2 in merged:
        if not same and i2 > i1:
            gap = " " if parts and not parts[-1][1][-1].isspace() else ""
            parts.append(["removed", gap + original[before[i1].start():before[i2 - 1].end()] + " "])
        if j2 > j1:
            start = after[j1].start() if j1 else 0
            end = after[j2].start() if j2 < len(after) else len(text)
            parts.append(["same" if same else "added", text[start:end]])
    return parts, added, removed


class HaDeSAnimaPromptPreview:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True, "tooltip": "The final prompt: positive_string from Anima Prompt Studio, or text from Anima 9B Interpreter."}),
            },
            "optional": {
                "original": ("STRING", {"forceInput": True, "tooltip": "Only when the node cannot find what you typed by following the text cable."}),
            },
            "hidden": {"hades_prompt": "PROMPT", "hades_node_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    OUTPUT_NODE = True
    FUNCTION = "preview"
    CATEGORY = "HaDeS/Anima Pipeline"
    DESCRIPTION = "Shows the prompt Anima receives and what changed from the one you typed."

    def preview(self, text, original=None, hades_prompt=None, hades_node_id=None):
        if original is None and hades_prompt is not None:
            original = read_original(hades_prompt, hades_prompt[str(hades_node_id)]["inputs"]["text"])
        parts, added, removed = compare(original, text) if original else (None, 0, 0)
        pieces = count_pieces(text)
        return {
            "ui": {"text": [text], "original": [original or ""], "parts": [parts], "words": [added, removed], "pieces": [pieces, MAX_PIECES]},
            "result": (text,),
        }
