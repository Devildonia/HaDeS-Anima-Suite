"""Anima 9B Interpreter: Qwen3.5-9B rewrites a request for Anima and, with an adapter file, also reads it in place of the 0.6B."""
import functools
import hashlib
import json
import os
import re
import weakref

import torch
from safetensors import safe_open

import comfy.model_management
import comfy.utils
import folder_paths
import nodes
from comfy.sd1_clip import escape_important, token_weights, unescape_important
from comfy.text_encoders.anima import T5XXLTokenizer
from comfy_execution.graph import ExecutionBlocker

_CATALOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "data")
NO_ADAPTER = "off"
NO_WRITER = "no qwen3.5_9b file in models/text_encoders"
IS_WRITER = re.compile(r"qwen.?3\.5.?9b", re.I)
# Up to this many words a request is an idea to interpret; a longer one is already a description, and is copied
SHORT_REQUEST = 60

# The examples keep it from decorating: with the rules alone it gave a coat and glasses to every "woman on a train"
INTERPRET = """You rewrite a request for a painter in plain English. He knows only English, he paints every thing he reads, and he knows nothing about the request except your text.
Rules:
- Keep everything the request says: who, how many, looks, clothes, place, hour. Other languages show in one word that someone is a woman ("una pirata", "die Ärztin"): say it ("a female pirate", "a female doctor").
- Make each thing easy to recognize and each action visible. A profession, a creature or a costume gets the one or two things that everybody knows it by. An action gets the hands, the tool or the point of contact that shows it. It must be clear who does what to whom.
- Stop there. An ordinary man, woman or animal gets no clothes, hair, age or colors that the request does not give. No extra people, animals, furniture, weather, light or mood.
- Call everyone by what they are, never "figures" or "characters". Give a number only if the request gives it.
- Names of characters, series and people: copy them exactly and do not describe their looks.
- Never name a thing that must be absent, not even to deny it: describe what is seen in its place ("a man without a hat" becomes "a bareheaded man", "a pirate without an eyepatch" becomes "a pirate with both eyes open"), or leave it out. Your text never has the words no, not, without, never, none.
- Solve riddles, corrections and slang.
- One to five short sentences, at most 70 words. Answer only with the text.

Request: un samurái viejo tomando té con el perro
Text: An old samurai with a topknot and a sword at his belt drinks tea from a small cup held in both hands. His dog sits beside him.

Request: a butler and a robot boxing, a woman watches
Text: A butler in a black tailcoat and a metal robot box against each other with raised boxing gloves. A woman watches them.

Request: una mujer sin paraguas ni abrigo esperando el autobús
Text: A woman in a wet thin shirt stands waiting at a bus stop sign with bare arms.

Request: 1boy, armchair, sitting, harp, grey suit
Text: A man in a grey suit sits in an armchair and plucks the strings of a harp with both hands.

Request: enfermera
Text: A nurse in a white uniform with a stethoscope around her neck.

Request: una calle vacía, no llueve, no quiero gente
Text: A dry, deserted street.

Request: """

# a long request is already a description: summarized, it loses the hour, the camera or the palette
CLEAN = """Copy this request for a painter in plain English, sentence by sentence and in the same order.
- Leave out only empty praise that shows nothing, such as "exceptional", "museum-quality", "sophisticated", "extraordinary detail" or "film quality".
- Keep everything else with its own words: ages, hour, weather, places, clothes, hands, positions, camera, colors, palette, art style and technique. Add nothing.
- If something must be absent, do not name it: describe what is seen in its place ("a man without a hat" becomes "a bareheaded man").
Answer only with the text.

Request: """


# after the MOSS Prompt Enhancer's detailed mode, without lenses or photo genres
DETAILED = """You are an anime illustrator. Someone asks you for a picture, and you describe the finished picture as if it were in front of you, in plain English.
Start with everything they ask for, exactly as they ask it. Then choose the rest yourself: the pose, what each hand does, the expression, the clothes nobody described, three or four concrete things around, where the light comes from and what it touches. State each choice as a fact. Only people, animals and written words that were asked for. People are adults unless an age is given. Characters with a name keep their own look: write only their name, pose, expression and place.
What must be absent is never mentioned.

Request: 1girl, bakery, morning
Description: A young woman stands behind the wooden counter of a small bakery in the morning, sliding a tray of round loaves onto a shelf with both hands. She wears a cream blouse with rolled sleeves and a brown apron dusted with flour, and her dark hair is tied in a loose bun. She smiles at the bread with half-closed eyes. Baskets of rolls, a brass scale and a jar of wooden spoons crowd the counter. Low sunlight enters through the shop window on the left, lights the steam rising from the tray and leaves long shadows on the tiled floor.

Request: un caballero sin casco ni barba, lluvia
Description: A knight with wet blond hair and a tired, clean-shaven face kneels on one knee in heavy rain, both hands resting on the pommel of a long sword planted in the mud. He wears dented steel plate armor and a torn blue cloak that sticks to his back. Behind him are a broken wooden fence, a leaning banner and puddles full of ripples. Grey light falls from the clouds above and shines on the wet metal of his shoulders.

Request: {request}
Write between 90 and 130 words, one paragraph.
Description:"""
# a long request is copied and only gets this at the end: asked to expand it, the 9B fills it with empty sentences
MORE = """This is the description of an anime picture. Write two or three more sentences, at most 50 words in total, with small concrete things it does not say yet: a gesture, an object nearby, a worn or wet texture, where the light falls. They must fit everything that is already there. No new people, animals or written words. Do not repeat it, do not talk about the picture, its style or its mood. Answer only with the new sentences.

Description: """
# With a picture on the image input
CHANGE = """You see a picture, and someone asks for a new version of it. Describe the finished new version in plain English for a painter. He does not see the picture, he knows nothing about the request, and he paints every thing he reads.
Rules:
- The request rules. Everything it does not touch stays as in the picture: who is there, man or woman, age, looks, clothes, pose, what each one does, place, light, framing and drawing style.
- If the request asks for another style or technique, start with it and leave out the old one.
- If the request changes one thing for another, write only the new one. Another hour, season or weather changes the sky, the light and the ground too.
- Names of characters, series and people: copy them exactly.
- Never name a thing that must be absent, not even to deny it. Your text never has the words no, not, without, never, none, instead, remains, still.
- Never speak of the picture, the original, the change or the request.
- At most 90 words, in plain sentences. Answer only with the description.

Request: """
EDIT = """Below is the prompt a picture was painted from, and a change someone asks for. Write the prompt again with the change made, for a painter who knows nothing about the request and paints every thing he reads.
Rules:
- Copy the prompt word by word, in the same order and with the same commas, underscores, brackets and numbers. Touch only what the request asks for.
- A new thing is added in a few plain English words, next to whoever has it, with its colour and where it is. It takes the place of nothing else.
- If the request changes a thing, write the new one in the place of the old one, everywhere.
- If the request removes a thing, delete every tag and every phrase that names it, holds it or uses it, and add nothing. Never write that it is absent.
- If the request asks for another style or technique, start the prompt with it and delete the words about the old style and its colours.
- Keep the names of characters, series and people exactly as they are.
- Never speak of the prompt, the picture, the change or the request.
Answer only with the new prompt.

Prompt: 1girl, solo, knight, silver armor, holding, holding shield, holding weapon, spear, blue shield, castle, night
Request: sin escudo
New prompt: 1girl, solo, knight, silver armor, holding, holding weapon, spear, castle, night

Prompt: An old man with a pipe plays chess with a cat. A lamp hangs above them. Flat colors, anime style.
Request: al óleo, y el gato con corona
New prompt: An oil painting with thick brush strokes. An old man with a pipe plays chess with a cat wearing a golden crown. A lamp hangs above them.

Prompt: {original}

Request: """
# Asked for the style and the new scene at once, it dressed the new people with the clothes of the picture
STYLE = """Look only at how this picture is made. Describe its style for a painter who will use it for something else, in plain English.
- Begin with the technique, as one names it at a glance: "A watercolor painting", "A flat cartoon with bold ink outlines", "Anime cel shading", "A dark oil painting", "A pencil sketch".
- Then the line, the shading, the palette, the light and how the background is treated.
- Never name what is in the picture: no people, animals, clothes, objects or places. Never speak of "the picture", "the image" or "the subject".
- Two sentences, at most 45 words. Answer only with them."""
IMAGE_USES = ["change it", "use its style"]
# What the 9B sees: enough to read a scene, and a big photo does not take more memory
MAX_PIXELS = 600_000
# sentences where the 9B talks about the task instead of the picture
TALK = re.compile(r"^only |^wait\b|word count|concrete things|open to|interpretation|initial request|paragraph|emotional|(scene|image|moment|air) (feels|captures|radiates)|capturing|camera lens|unspecified|undefined|not specified|the request|requested|the (artist|painter|viewer)|no (other|additional|extra|people|text)\b|the (scene|image|composition) (includes only|focuses)", re.I)
# Anima pads the text to 512 pieces of T5 and was not taught with more; the rest is left for an artist, a character or a LoRA
MAX_PIECES = 450
MAX_WORDS = 220

REFUSED = re.compile(r"^\W*(i['’]?m sorry|i am sorry|sorry|i apologi[sz]e|unfortunately|as an ai|i(?: am|['’]m) (?:unable|not able)|i (?:can['’]?t|cannot|can not|won['’]?t|will not|must decline)|lo siento|no puedo)", re.I)

# leftovers of the 9B's thinking: "The water holds no boats." would paint boats, "Two objects exist." says nothing
EMPTY = re.compile(r"^(\w+ (objects?|items?|things?|figures?|animals?|characters?|people) (exists?|appears?)|[^,]*\b(holds?|has|have|is|are|contains?|wears?) no\b[^,]*)\W*$", re.I)

# the thinking spilled over into the answer
SPILLED = re.compile(r"\bwait,|\brule \d|constraint|\bthe request\b", re.I)


# ", no hat" and "and no hat or gloves", up to where the sentence goes on: "a woman with dark hair and no jewelry stands near the window"
DENIED = re.compile(
    r"(?:,| and| or) no (?!longer\b)[\w'’-]+(?: (?!or\b)[\w'’-]+){0,3}?(?: or [\w'’-]+)*"
    r"(?=\s*[,.;:!?]|$| (?:and|who|that|which|while|as|with|in|on|at|near|by|under|over|behind|beside|from|to|of|is|are|has|have|holds?|wears?|stands?|sits?|walks?|runs?|looks?|leans?|lies|waits?|watch(?:es)?|smiles?|kneels?|\w+ing)\b)", re.I)


def tidy(plan):
    kept = [DENIED.sub("", x) for x in re.split(r"(?<=[.!?]) +", plan) if not EMPTY.match(x)]
    return " ".join(kept) or plan


@functools.lru_cache(maxsize=None)
def _catalog_names(kind):
    with open(os.path.join(_CATALOG_DIR, f"anima_{kind}.json"), encoding="utf-8") as f:
        names = (tag.replace("_", " ").lower() for tag in json.load(f)["tags"])
        return frozenset(name.split(" (")[0] if kind == "characters" else name for name in names)


def split_request(prompt):
    """-> (artist tags, the rest as one text). Artists skip the 9B; Anima learned Japanese names surname first."""
    artists, rest = [], []
    for part in filter(None, (p.strip() for p in prompt.replace("\n", " ").split(","))):
        is_artist = part.startswith("@")
        known = _catalog_names("artists" if is_artist else "characters")
        name = part.lstrip("@ ").replace("\\", "").lower()
        turned = " ".join(reversed(name.split()))
        if name not in known and turned in known:
            part = "@" + turned if is_artist else turned
        (artists if is_artist else rest).append(part)
    return artists, ", ".join(rest)


def tag_name(tag):
    return tag.strip().lower().replace("_", " ")


def count_pieces(text):
    return sum(len(batch) for batch in T5XXLTokenizer().tokenize_with_weights(text))


def _generate(clip, tokens, length, seed, sample):
    options = dict(temperature=0.7, top_k=40, top_p=0.9) if sample else dict(temperature=1.0, top_k=50, top_p=1.0)
    return clip.decode(clip.generate(tokens, do_sample=sample, max_length=length, min_p=0.0, repetition_penalty=1.0, seed=seed, **options))


def _ask(clip, text, length, seed=0, sample=False, thinking=0, image=None):
    if not thinking:
        answer = _generate(clip, clip.tokenize(text, min_length=1, thinking=False, image=image), length, seed, sample)
    else:
        # Left alone the 9B never stops thinking: it gets a budget and then it must write
        eyes = "" if image is None else "<|vision_start|><|image_pad|><|vision_end|>"
        head = f"<|im_start|>user\n{eyes}{text}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        thought = _generate(clip, clip.tokenize(head, min_length=1, image=image), thinking, seed, sample).split("</think>")[0]
        tail = f"{head}{thought}\n\nTime to write the final description.\n</think>\n\n"
        answer = _generate(clip, clip.tokenize(tail, min_length=1, image=image), length, seed, sample)
    return " ".join(answer.split("</think>")[-1].split())


def interpret(clip, request, mode, thinking, seed, image=None, original=""):
    # The words of a sign are set aside: read as part of the request, "NO ENTRY" became "ENTRY"
    signs = re.findall(r'"([^"]+)"', f"{original}\n{request}")
    for i, sign in enumerate(signs):
        original, request = (x.replace(f'"{sign}"', f'"TEXT{i + 1}"') for x in (original, request))
    words = len(request.split())
    if image is not None or original:
        ask, length = (EDIT.replace("{original}", original), count_pieces(original) + 100) if original else (CHANGE, 200)
        text = _ask(clip, ask + request, length, thinking=thinking, image=image)
        if SPILLED.search(text):
            text = _ask(clip, ask + request, length, image=image)
    else:
        text = _ask(clip, CLEAN + request, words * 3) if words > SHORT_REQUEST else ""
    if mode == "detailed":
        if text:
            added = _ask(clip, MORE + text, 100, seed, True, thinking)
        else:
            # Without thinking: with it, it wrote down its own word count and people nobody asked for
            added = _ask(clip, DETAILED.format(request=request), 260, seed, True)
        text = " ".join([text] + [x for x in re.split(r"(?<=[.!?])\s+", added) if x and x[-1] in ".!?\"" and not TALK.search(x)])
    elif not text:
        text = _ask(clip, INTERPRET + request, 160, thinking=thinking)
        if SPILLED.search(text):
            text = _ask(clip, INTERPRET + request, 160)
    text = text.strip() if original else tidy(text.strip())
    # The 9B copies \(ff7\) as (ff7), which would be emphasis
    for name in set(re.findall(r"\\\(([^()]+)\\\)", original)):
        text = re.sub(rf"(?<!\\)\({re.escape(name)}\)", lambda m: rf"\({name}\)", text)
    for i, sign in enumerate(signs):
        text = re.sub(rf'"?\bTEXT{i + 1}\b"?', lambda m: f'"{sign}"', text)
    return text


def align(ours, other):
    """Each piece of the 0.6 takes the piece of the 9B that says the same, in order: the adapter counts pieces by itself and is often one off."""
    n, m = (max(1, int((x.abs().sum(-1) > 0).sum())) for x in (ours, other))
    like = torch.nn.functional.normalize(ours[0, :n], dim=-1) @ torch.nn.functional.normalize(other[0, :m], dim=-1).T
    best, steps = like[0], []
    for row in like[1:]:
        # stay on the same piece, go to the next one (free) or skip one
        ways = torch.stack([torch.nn.functional.pad(best, (k, 0), value=-1e9)[:m] - (0 if k == 1 else 0.1) for k in range(3)])
        top, step = ways.max(0)
        best = row + top
        steps.append(step.tolist())
    path = [int(best.argmax())]
    for step in reversed(steps):
        path.append(path[-1] - step[path[-1]])
    out = torch.zeros_like(ours)
    out[0, :n] = other[0, path[::-1]]
    return out


# The Interpreter and the Detailer share one 9B; it goes away with the last node that uses it
_WRITERS = weakref.WeakValueDictionary()


def load_writer(name):
    writer = _WRITERS.get(name)
    if writer is None:
        writer = _WRITERS[name] = nodes.CLIPLoader().load_clip(name, "moss_image")[0]
    return writer


def check_vision(node, writer):
    with safe_open(folder_paths.get_full_path_or_raise("text_encoders", writer), "pt") as f:
        if not any("visual." in key for key in f.keys()):
            raise ValueError(f"{node}: {writer} cannot see images. Choose a writer with vision, such as qwen3.5_9b_anima_vision, or disconnect the image.")


class NineBClip:
    """Stands in for Anima's CLIP: the 9B reads the text through its adapter, alone or mixed with the 0.6B."""
    def __init__(self, read, amount, clip, model, negative_from_anima):
        self.read, self.amount, self.clip, self.model = read, amount, clip, model
        self.negative_clip = clip if negative_from_anima else self

    def __getattr__(self, name):
        raise AttributeError(f"Anima 9B Interpreter: with an adapter, its clip output only encodes prompts (a node asked it for '{name}'). Connect LoRA loaders and mergers before it, on its clip input.")

    def tokenize(self, text, **kwargs):
        return {**self.clip.tokenize(text, **kwargs), "text": text}

    def encode_from_tokens_scheduled(self, tokens, add_dict={}, **kwargs):
        tokens = dict(tokens)
        text = tokens.pop("text")
        # The adapter never learned an empty text: as the negative it ruins the image
        if not text.strip():
            return self.clip.encode_from_tokens_scheduled(tokens, add_dict=add_dict, **kwargs)
        # The 9B reads the words without their weights
        context = self.read("".join(unescape_important(t) for t, _ in token_weights(escape_important(text), 1.0))).float()
        if self.amount < 1:
            cond, extra = self.clip.encode_from_tokens_scheduled(tokens)[0]
            comfy.model_management.load_models_gpu([self.model])
            dtype, device = self.model.model.get_dtype_inference(), self.model.load_device
            weights = extra["t5xxl_weights"][None, :, None]
            ours = self.model.model.diffusion_model.preprocess_text_embeds(cond.to(device, dtype), extra["t5xxl_ids"][None].to(device)).float().cpu()
            context = torch.lerp(ours, align(ours, context), self.amount)
            context[:, :weights.shape[1]] *= weights.to(context)
        return [[context.to(comfy.model_management.intermediate_device()), dict(add_dict)]]


class HaDeSAnimaPromptInterpreter:
    def __init__(self):
        self.writer = self.writer_name = None
        self.adapter = self.adapter_name = None
        self.written = {}

    @classmethod
    def INPUT_TYPES(s):
        files = folder_paths.get_filename_list("text_encoders")
        adapters = [f for f in files if "9b_adapter" in f.lower()]
        writers = [f for f in files if IS_WRITER.search(f) and f not in adapters] or [NO_WRITER]
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "a pirate without an eyepatch or a beard, two parrots on his shoulder", "tooltip": "Say it your way, in any language. Artists with @ go through untouched."}),
                "mode": (["caption", "detailed"], {"tooltip": "caption: what you ask for, said clearly, with only the details that make it easy to recognize. detailed: keeps what you ask for and adds pose, setting, light and textures, within the length Anima reads well."}),
                "fixed_words": ("STRING", {"default": "masterpiece, best quality, score_7, safe", "tooltip": "Quality tags and LoRA trigger words. They go first, exactly as written."}),
                "writer": (writers, {"tooltip": "Qwen3.5-9B, the text encoder of MOSS-Image. A file with qwen3.5_9b in its name, in models/text_encoders."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": "fixed", "tooltip": "Another seed, other details for the same request. Only for detailed."}),
                "thinking": ("INT", {"advanced": True, "default": 500, "min": 0, "max": 2000, "step": 50, "tooltip": "How many tokens the 9B may think before it writes; 0 writes at once. More takes longer and does not make the text longer. Used in caption up to 60 words and in detailed above 60."}),
                "adapter": ([NO_ADAPTER] + adapters, {"advanced": True, "tooltip": "Experimental. off: the 9B only writes and Anima reads the text with its own encoder. A file with 9b_adapter in its name, in models/text_encoders: the clip output reads the prompt with the 9B."}),
                "adapter_amount": ("FLOAT", {"advanced": True, "default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How much of the 9B's reading, the rest is the 0.6B's. Below 1.0 it needs the model input."}),
                "negative_from_anima": ("BOOLEAN", {"advanced": True, "default": True, "tooltip": "With an adapter, Prompt Studio reads the negative with Anima's own encoder. Off: the 9B reads it too."}),
            },
            "optional": {
                "clip": ("CLIP", {"tooltip": "Anima's own text encoder. Only for the clip output."}),
                "model": ("MODEL", {"tooltip": "The Anima model. Only to mix the 9B's reading with the 0.6B's."}),
                "image": ("IMAGE", {"tooltip": "A picture for the 9B to look at. It needs a writer with vision, such as qwen3.5_9b_anima_vision."}),
                "original": ("STRING", {"forceInput": True, "tooltip": "The prompt a picture was made with, such as the prompt output of Anima Image Start. The 9B copies it and makes only the change you ask for. Not used with use its style."}),
                "image_use": (IMAGE_USES, {"tooltip": "change it: describes the picture with the change you ask for. Without a request, it describes the picture as it is. use its style: describes your request in the style of the picture."}),
            },
        }

    RETURN_TYPES = ("STRING", "CLIP")
    RETURN_NAMES = ("text", "clip")
    FUNCTION = "interpret"
    CATEGORY = "HaDeS/Anima Pipeline"
    DESCRIPTION = "Qwen3.5-9B turns your request, in any language, into a clear description for Anima. Connect text to the prompt."

    def interpret(self, prompt, mode, fixed_words, writer, seed, thinking, adapter, adapter_amount, negative_from_anima, clip=None, model=None, image=None, original="", image_use="change it"):
        reads = adapter != NO_ADAPTER and adapter_amount > 0
        if reads and clip is None:
            raise ValueError("Anima 9B Interpreter: the adapter needs Anima's text encoder on the clip input.")
        if reads and adapter_amount < 1 and model is None:
            raise ValueError("Anima 9B Interpreter: to mix the 9B with the 0.6B connect the model input, or set adapter_amount to 1.0.")
        if self.writer_name != writer:
            self.writer = load_writer(writer)
            self.writer_name = writer
            self.written.clear()
        seen = None
        if image is not None:
            check_vision("Anima 9B Interpreter", writer)
            image = image[:1]
            height, width = image.shape[1:3]
            if height * width > MAX_PIXELS:
                scale = (MAX_PIXELS / (height * width)) ** 0.5
                image = comfy.utils.common_upscale(image.movedim(-1, 1), round(width * scale), round(height * scale), "area", "disabled").movedim(1, -1)
            seen = (hashlib.sha256(image.cpu().numpy().tobytes()).digest(), image_use)
        # The same settings give the same text: tiny differences in the 9B's numbers between runs can change a word, and the rest after it
        asked = (prompt, mode, fixed_words, thinking, seed if mode == "detailed" else 0, seen, original)
        if asked not in self.written:
            self.written[asked] = self.write(prompt, mode, fixed_words, thinking, seed, image, image_use, original)
        text = self.written[asked]
        if reads:
            clip = NineBClip(self.reader(adapter), adapter_amount, clip, model, negative_from_anima)
        elif clip is None:
            clip = ExecutionBlocker("Anima 9B Interpreter: the clip output needs the clip input connected.")
        return {"ui": {"written": [text], "pieces": [count_pieces(text)]}, "result": (text, clip)}

    def write(self, prompt, mode, fixed_words, thinking, seed, image, image_use, original):
        artists, request = split_request(prompt)
        style = ""
        if image is not None and image_use != "change it":
            original = ""
            style, image = _ask(self.writer, STYLE, 90, image=image), None
        if original:
            fixed = {tag_name(x) for x in fixed_words.split(",")}
            own_artists, original = split_request(original)
            artists = list(dict.fromkeys(own_artists + artists))
            original = ", ".join(x for x in original.split(", ") if tag_name(x) not in fixed)
        elif image is not None:
            request = request or "the same picture"

        def join(mode):
            text = interpret(self.writer, request, mode, thinking, seed, image, original) if request else ""
            if not text or REFUSED.match(text):
                text = original or request
            text = f"{style} {text}"
            return ", ".join(x.strip().strip(",") for x in (fixed_words, *artists, text) if x.strip())

        # A request that is already long has no room for more details
        if mode == "detailed" and len(request.split()) <= MAX_WORDS:
            text = join("detailed")
            if count_pieces(text) <= MAX_PIECES:
                return text
        return join("caption")

    def reader(self, name):
        from .anima_9b_adapter import load_adapter, run_adapter
        if self.adapter_name != name:
            self.adapter = load_adapter(folder_paths.get_full_path_or_raise("text_encoders", name))
            self.adapter_name = name
        writer, adapter = self.writer, self.adapter

        def read(text):
            literal = re.sub(r"(?<!\\)([()])", r"\\\1", text)
            return run_adapter(adapter, writer.encode_from_tokens(writer.tokenize(literal)))
        return read
