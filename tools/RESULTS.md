# Lettering, styles and few-step LoRAs on Anima (2026-12-22 / 2026-12-30)

Where Anima writes its text, whether it can learn to write better, what training makes it forget, and which blocks a turbo
LoRA needs. Failed attempts are included. Block groups, schedulers, `flow_shift` and Corner Shield are in
[`ABLATION_RESULTS.md`](ABLATION_RESULTS.md).

**Contents:** [Setup](#setup) · [Where the text comes from](#where-the-text-comes-from) · [A 9B text encoder on Anima](#a-9b-text-encoder-on-anima)
· [A retrained 0.6B encoder in other models](#a-retrained-06b-encoder-in-other-models) · [Text LoRAs](#text-loras) · [Learning words by repetition](#learning-words-by-repetition) · [What that LoRA forgets](#what-that-lora-forgets)
· [Style separation](#style-separation) · [Turbo LoRAs: which blocks do the work](#turbo-loras-which-blocks-do-the-work)
· [What Aesthetic v1.1 changed](#what-aesthetic-v11-changed) · [Prompt weights](#prompt-weights-not-the-sdxl-scale) · [A 9B that writes the prompt](#a-9b-that-writes-the-prompt) · [Smaller checks](#smaller-checks) · [Not measured](#not-measured)

**How far to trust each part**

| Result | Images behind it | Status |
|---|---|---|
| Text follows the T5 token ids, not the Qwen encoder | 72 | Clear effect |
| A retrained 0.6B encoder works in other models | 24 scenes x 3 encoders, 1 seed | Screen, by eye, not blind |
| The retrained encoder (T200) keeps the artists | 200 artists x 3 scenes x 2 encoders, 24 repeated | No clear change; Anima base only |
| Blocks 10-16 carry the lettering | 6 texts x 1 seed per block | Screen |
| Second text LoRA does not generalise | 60 per model, texts fixed before training | Firm for that LoRA |
| Anima learns words by repetition | 24 per group and checkpoint | Clear effect, one training run |
| Turbo LoRAs work in blocks 16-27 | 6 prompts x 1 seed, three turbos | Screen; the three agree |
| Prompt weights need higher values than SDXL and do not burn | 304, 2-3 seeds | Clear by eye, not blind; one SDXL model |
| A 9B that rewrites the prompt gets more of the scene right | 45 scenes x 2 seeds, with and without | Clear effect; judged by a 9B, not by people |
| With an image, the 9B's text makes image to image follow a short request | 12 changes x 2 seeds, with and without | Clear effect against the request alone; no hand-written description was tried |
| With the 9B, prompts in other languages work | 1 sentence x 9 languages x 2 seeds, with and without | Clear, but a single sentence |

## Setup

- **Hardware:** one RTX 5090 (32 GB), Windows, ComfyUI in process with PyTorch attention.
- **Files:** `anima-base-v1.0` (SHA256 `bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e`), text encoder
  `qwen_3_06b_base`, VAE `qwen_image_vae`. "HaDeS v3.0" is an unreleased merge, so its results can be compared but not replicated.
- **Sampling, unless stated:** 768 x 768, euler / normal, 18 steps, CFG 4.5, model shift.
- **Prompt prefix:** `masterpiece, best quality, score_7, safe, `
- **Negative:** `worst quality, low quality, score_1, score_2, score_3, artist name, nsfw, explicit`
- **Reading:** `qwen3.5_9b_int8_convrot` reads each image without seeing the requested text ("Copy it exactly letter by letter, including
  any misspelling"), greedy. "Exact" ignores case, punctuation and line breaks. The reader sometimes forgives a typo, so
  small differences mean little.
- **Similarity:** `difflib` ratio between the text read and the text asked (1 = equal).
- **Image distance:** mean absolute RGB difference (0-1) after reducing both images to 48 x 48.
- **Scripts:** [`tools/lab`](lab/README.md), with what each one measures.

## Where the text comes from

Anima receives the prompt twice: the Qwen3-0.6B states and the T5 token ids, joined in the `llm_adapter`.

**Swapping one path** (HaDeS v3.0, 8 texts x seeds 11 / 22 / 33). One path gets the prompt with another sign text:

| What gets the other text | Similarity to the asked text |
|---|---:|
| Nothing | 0.78 |
| The Qwen encoder | 0.80 |
| The T5 ids | 0.24 (0.87 to the other text) |

Anima writes what the T5 ids say. Changing the text encoder alone cannot fix its spelling. Through the T5 ids `ñ`, `í`, `ú`, `¿`,
Japanese and `{ } < >` become `<unk>`, and line breaks are lost; `é`, `ó` and `ü` survive.

**Skipping one block at a time** (HaDeS v3.0, 6 texts, 1 seed; mean similarity to the asked text, 1.00 with every block):

| Block skipped | Similarity | Scene kept (of 6) |
|---|---:|---:|
| 0, 1, 12 | 0.16 | 0 |
| 10 / 11 | 0.38 / 0.21 | 5 / 5 |
| 13 / 14 / 15 / 16 | 0.16 / 0.18 / 0.20 / 0.37 | 5 / 5 / 6 / 6 |
| 17 | 0.63 | 6 |
| 2 / 8 / 9 / 23 | 0.75 / 0.80 / 0.81 / 0.79 | 6 |
| 5 / 19 / 27 | 0.86 / 0.87 / 0.84 | 6 / 6 / 5 |
| 3, 4, 6, 7, 18, 20-22, 24-26 | 0.96-1.00 | 6 |

Without any one of blocks 10-16 the lettering is lost, while the scene mostly holds. Without 0, 1 or 12 the whole image breaks.

## A 9B text encoder on Anima

A linear translator (ridge regression, 386 prompts) from Qwen3.5-9B states to the Qwen3-0.6B states Anima expects:

- **Fit:** R2 0.92 on held-out synthetic prompts, 0.82 on 8 real ones. The images are on par with the original encoder.
- **Lettering** (HaDeS v3.0): 31 / 72 exact texts against 30 / 72 with the original. A tie, as the section above predicts.
- **11 hard prompts** (counts, positions, who carries whom): 82 of 114 checks against 92. Worse; it swaps the order of colours.

Not worth its size as a reader. As a writer it is: see [A 9B that writes the prompt](#a-9b-that-writes-the-prompt). The 4B adapter of Anima-3.8B on `anima-base-v1.0` was discarded too: a wrong prompt gave nearly the same image.

## A retrained 0.6B encoder in other models

Checked 2026-12-28. The Qwen3-0.6B encoder retrained for Anima Awakens, loaded alone in models it was not trained with. Everything else
in the workflow stays the same.

- **Encoders:** `qwen_3_06b_base` (`cd2a5120...`), [Qwen HaDeS T100](https://huggingface.co/DeVilDoNia/Qwen-HaDeS-Anima-Text-Encoder)
  (`8b763754...`) and T200 (`84ea11c6...`), the next version, not published yet.
- **Models:** `anima-base-v1.0` and `anima-aesthetic-v1.1` with prompts 1-4; HaDeS v3.0 and `WAI-ANIMA1` (`9d5a1e13...`) with all eight.
- **Sampling:** 1152 x 1536, euler_ancestral / simple, 28 steps, CFG 5, shift 3.9, seed 5301. Same prefix and negative as in [Setup](#setup).
- **Prompts,** written before drawing, no image picked or repeated:
  1. `fox, forest, autumn, magic`
  2. `An adult woman in a yellow raincoat gives a red umbrella to an old man in a blue coat. Rainy street at night, side view.`
  3. `Three cats sit on a wooden table: a black cat on the left, a white cat in the middle and an orange cat on the right. A green teapot stands behind them. Morning light from a window.`
  4. `A small red lighthouse on the left and a big sailing ship with blue sails on the right. Stormy sea, lightning, night.`
  5. `woman with sword, rain, night`
  6. `robot, desert, sunset`
  7. `knight vs giant wolf, snow`
  8. `old man fishing, lake, morning`

**Result: close to a tie.** Neither version breaks a model, and each model keeps its own look. In most of the 24 scenes the three encoders
draw what was asked. The differences found by eye:

| Scene | Original | T100 | T200 |
|---|---|---|---|
| HaDeS v3.0, old man fishing | No fishing rod | No fishing rod | **Rod** |
| WAI-ANIMA1, red umbrella | Two umbrellas | **One** | **One** |
| HaDeS v3.0, fox and magic | **Magic drawn** | No magic | No magic |
| HaDeS v3.0, woman with sword | Two swords, clean | Two swords | Extra swords and sheaths at the hip |
| HaDeS v3.0, knight vs giant wolf | No wolf | No wolf | No wolf |

On `anima-base-v1.0` the fox prompt changes most: a woman with fox ears with the original, a fox in a coat with T100 and T200.

One seed, one viewer who knew which encoder was which: it shows that the encoders can be swapped, not that one follows prompts better.

### Does it keep the artists?

Checked 2026-12-29. Original encoder against T200 on `anima-base-v1.0`.

- **Artists:** 200 drawn at random from the Suite's Danbooru list: 50 with 1000 images or more, 75 with 300-999 and 75 with 100-299.
  They are not listed here.
- **Pictures:** `@artist` plus one of three scenes (a woman on a bridge, a man reading, a cat on a windowsill), and the same scenes with no
  artist. 768 x 960, euler_ancestral / simple, 20 steps, CFG 5, shift 3.3, seed 901.
- **Measure:** CLIP ViT-H image embeddings. The picture without the artist is subtracted from the picture with the artist, and then the mean
  of all artists. *Steadiness* is the mean cosine between the three scenes of one artist. *Own artist found* counts the pictures
  that are closest to their own artist, seen only in the other two scenes, among the 200. Each encoder is compared with itself, so
  an artist known only by T200 could show up.

| | Original | T200 | Difference (95% interval) |
|---|---|---|---|
| Steadiness | 0.188 | 0.185 | -0.003 (-0.010 to 0.004) |
| Own artist found, of 600 | 215 | 194 | -21 (-49 to 7) |

The 12 artists with the biggest gain and the 12 with the biggest loss were drawn again with two new seeds (902, 903). Nine of the 12 losses were
no longer losses. The gains shrank to 0.02 on average, about the same as in the other group (0.02). By eye, both encoders draw the same
style in all 24.

**No artist is clearly gained or lost.** A small overall loss is not ruled out. This measures whether a name changes the picture in a steady
way, not whether the result looks like the real artist.

## Text LoRAs

Both on HaDeS v3.0, rank 16, `llm_adapter` + blocks 8-17.

**First one** (325 images made by MOSS-Image, 1,200 steps, lr 2e-4). At strength 0.5: 38 / 72 exact against 27 for the model alone; at 1.0:
19. The strength was chosen on those same texts. It pulls the model toward MOSS's flat, bright look (image distance on scenes
without text 0.155 at 0.5).

**Second one** (379 signs drawn by HaDeS itself, with the text repainted by a MOSS-Image finetune at denoise 0.7 and checked letter by letter; 96
scenes without text where the LoRA is penalised for changing the model). At strength 1.0:

| | Model alone | Second LoRA | First LoRA at 0.5 |
|---|---:|---:|---:|
| Development texts, exact of 48 | 19 | 32 | 27 |
| **Final exam, exact of 60** (12 new texts x 5 seeds) | 10 | **12** | 14 |
| Exam similarity | 0.867 | 0.862 | 0.911 |
| Image distance without text | 0 | 0.031 | 0.155 |
| Hard prompts, of 114 checks | 88 | 94 | 92 |

- **It failed its purpose:** better on the development texts, no better on new ones (similarity -0.005, 95% interval -0.040 to 0.027).
- The style brake worked: scenes without text barely change.
- The remaining errors are spelling, and repeat across seeds: Jazz > Juzz, Canyon > Cannon, noon > neon.
- Words that appeared at most twice in the training signs were not learnt (12 / 36 against 11 / 36).

**Training stability.** lr 2e-4 without averaging went from 21 / 48 at 1,200 steps to 3 / 48 at 2,000, with repeated and extra
text (3.8 extra words per image). Stable recipe, used from here on: AdamW, lr 1e-4 with warm-up and cosine decay, two accumulated batches of 2 (signs and
scenes without text), LoRA weights averaged (EMA 0.995), gradient clip 0.15. On 72 images the best checkpoint of the stable run was
step 1,000 (27 exact, against 18 at 500 and 19 at 1,500), picked after seeing the data.

**ComfyUI detail:** the fused RMS norm + rotary embedding used by this model's self-attention (`rms_rope_split_half`) has no
backward pass. The training script replaces it with plain torch operations (largest relative difference 0.7% in bf16).

## Learning words by repetition

On `anima-base-v1.0`. 12 words, 169 clean signs, 12-16 different signs per word, stable recipe, 1,000 steps in 20 minutes
(1.19 s per step, 19.3 GB). The signs were drawn by HaDeS v3.0 and repaired as above. Test: "Hello {word}" on an enamel plate and
"{word} House" on a paper lantern, seeds 31 and 32. Neither phrase nor object is in the training set.

| Exact texts, of 24 | Base | 200 | 500 | 1,000 |
|---|---:|---:|---:|---:|
| **Unknown words, trained** (Jazz, Canyon, Plumber, Telescope, Astronaut, Orchestra) | 5 | 13 | 16 | **20** |
| Unknown words, not trained (Bicycle, Peninsula, Professional, Tomorrow, Arctic, Daughter) | 5 | 11 | 8 | 11 |
| Known words, trained (Copper, Lagoon, Turtle, Biscuit, Volcano, Grandma) | 22 | 20 | 23 | 23 |
| Known words, not trained (Waffles, Private, Submarine, Collect, Hidden, Friday) | 22 | 22 | 19 | 17 |

- **Anima learns to write a word it sees often enough.** The second text LoRA failed because it saw each word once or twice.
- **It learns words more than spelling.** Untrained words gain some at 200 steps and then stop; "Peninsula" is wrong in every image at every step.
- **Words it knew start to slip** after 500 steps (Hidden > Hidven, Private > Priyate): 22 to 17 of 24.
- No extra text appears, and four scenes without text move 0.036 at 1,000 steps.
- Four of the six words reach 4 / 4; Plumber and Orchestra stay at 2 / 4.

At about 14 signs per word this suits a short vocabulary (shop signs, a brand name), not a general spelling fix.

## What that LoRA forgets

The 1,000-step LoRA at strength 1.0 on things that are not in its training signs: 6 characters, 4 media, 11 hard compositions and 10
styles, two seeds each (124 images). The 9B answers yes / no questions about each image.

| | `anima-base-v1.0` | With the LoRA |
|---|---:|---:|
| Characters, checks right of 32 | 30 | 30 |
| Compositions, of 76 | 55 | 59 |
| Media, of 8 | 6 | 4 |
| Difference between styles | 0.179 | 0.176 |

- **Almost nothing outside lettering is lost.** Images move 0.024-0.038 on average and the ten styles stay as far apart as before.
- The two media checks lost are one pixel-art castle and one pencil sketch. By eye the base had already drawn both weakly (a painted castle, a
  realistic cat), so this is the reader changing its mind on a near-identical image more than a lost medium.
- What it does lose is other words, as the table above shows. Forgetting stays close to what is being trained.
- The no-text half of the training (96 scenes, with 24 style tags, none of them among the ten styles) is meant to protect this; training without it was not tested.

## Style separation

10 style tags (five artist tags, 1990s retro, ukiyo-e, oil painting, flat colour, watercolor) on two scenes, two seeds. The number is the mean image distance between
images that differ only in the style tag: lower means the styles look more alike.

| Model | Difference between styles |
|---|---:|
| `anima-base-v1.0` | 0.180 |
| HaDeS v1.0 / v2.0 / v3.0 | 0.154 / 0.154 / 0.154 |

All the HaDeS merges lose part of the separation, already in the first one, and the 1990s look is gone in the three. By eye v3.0
is also more uniform in portraits, which this number does not show. New training therefore starts from `anima-base-v1.0`.

## Turbo LoRAs: which blocks do the work

| Name here | File | Made for | Run at |
|---|---|---|---|
| bif | `sorryhyun/anima-turbo-bif`, `anima_turbo.safetensors` (`2d73a742...abe54`) | see its page | 4 steps |
| einhorn8 | `Einhorn/Anima-Preview2-Turbo-LoRA`, `anima_preview2_turbo_8step.safetensors` (`fdb09f2f...9e887`) | Preview2 | 8 steps |
| official | `circlestone-labs/Anima`, `anima-turbo-v1.2.safetensors` minus the base (`61399914...2be21`) | full model | 8 steps |

All on `anima-base-v1.0`, euler / simple, CFG 1, 6 prompts (portrait, landscape, night scene, ukiyo-e, 1990s style, a sign), seed 3. Each row keeps only
part of the turbo.

**By eye**

| Kept | bif | einhorn8 | official |
|---|---|---|---|
| Nothing | blurry | blurry | blurry |
| Blocks 0-15 | blurry | blurry | blurry |
| **Blocks 16-27** | clean | clean | clean |
| **Blocks 20-27** | clean | clean | clean |
| Blocks 24-27 | broken | soft | soft |
| 16-27 without cross-attention | clean | clean | washed out |
| The same cut to rank 2 | clean | blurry | not run |
| The same cut to rank 16 | clean | clean, darker | hazy |
| All but block 27 | not run | not run | clean |

**Distance to the full turbo's image** (0 = the same image, 1 = as far as no turbo)

| Kept | bif | einhorn8 | official |
|---|---:|---:|---:|
| Blocks 0-15 | 0.98 | 0.97 | 0.95 |
| Blocks 8-27 | 0.54 | 0.19 | 0.58 |
| Blocks 16-27 | 0.62 | 0.37 | 0.57 |
| Blocks 20-27 | 0.69 | 0.44 | 0.60 |
| 16-27 without cross-attention | 0.63 | 0.47 | 0.68 |

- **The step reduction lives in the last blocks**, as MOSS-Image turbos do in layers 24-41 of 42
  ([HaDeS MOSS Suite results](https://github.com/Devildonia/HaDeS-MOSS-Suite/blob/main/tools/RESULTS.md#few-step-loras)).
- **Unlike MOSS, the cut does not give the full turbo's image:** composition changes, so the early blocks matter for the layout.
- Whether cross-attention can be left out, and how low the rank can go, depends on the turbo. Cutting a trained LoRA to a rank is
  not the same as training at that rank.
- The sign ("Hidden Lagoon") is right in the full bif and official turbos and wrong in the full einhorn8; the 16-27 cut spells it right in
  einhorn8 and the official one and wrong in bif. One image each.

**The size of the weight change does not show where the effect is** (change per block, ‖ΔW‖ / ‖W‖):

| Blocks | bif | einhorn8 | official |
|---|---:|---:|---:|
| 0 / 1 | 1.6 / 1.2% | 1.9 / 1.8% | 2.8 / 2.3% |
| 8-15 | 0.6% | 1.2-1.5% | 1.3-1.5% |
| 20-24 | 0.6-0.7% | 1.5-1.7% | 1.7-2.4% |
| 25 / 26 / 27 | 0.7 / 0.7 / 0.7% | 1.7 / 1.5 / 2.2% | 2.9 / 3.8 / 12.1% |

The two LoRAs are nearly flat, yet only their late blocks matter. The official turbo peaks at block 27, yet removing that block
keeps the image clean. The three changes are unrelated (cosine similarity below 0.01), as is a third LoRA, rdbt
(`anima_preview_rdbt_finetuned_cfg_distilled_v0.19b.safetensors`), which only trains blocks 6-27.

## What Aesthetic v1.1 changed

`anima-aesthetic-v1.1` (`3c186838...0c082`) minus the base: a small, even change of 0.46-0.67% per block, highest in 16-19.
Cross-attention changes least (0.41%, against 0.61% in self-attention and 0.66% in the MLPs). It is not low rank: rank 16 holds 47% of the change in the MLPs and 39%
in self-attention (blocks 4, 14, 22, 26). It is unrelated to turbo v1.2 (0.008). What each block does to the image is in
[`ABLATION_RESULTS.md`](ABLATION_RESULTS.md#block-groups).

## Anima, 2.9B and 3.8B share their blocks

Quick test (2026-12-23): 3 prompts (woman in a cafe, castle, knight) x 2 seeds (101, 202), 832x1216, euler / simple, 24 steps, CFG 4.5, shift 3,
Qwen3-0.6B only. Models: `anima-base-v1.0`, `Anima-2.9B-preview-v1` (`0b3020d1...`), `Anima-3.8B` (`1432c925...`, without the Qwen3.5 connector).

- **The 28 base blocks are identical in the three models,** and the 40 of 2.9B in 3.8B: merging them with each other modifies 0 tensors and
  the images are pixel-identical. Merge a finetune instead. 3.8B with `anima-aesthetic-v1.1` at 0.5 modifies 521 tensors and renders clean.
- **28-block LoRAs on 3.8B, moved to the matching blocks or left on their old numbers.** "Same change" is the CLIP ViT-H cosine between what
  the LoRA changes on 3.8B and what it changes on Anima, averaged over the 6 images (strength 1.0; turbo: 8 steps, CFG 3.5, shift 9).

| LoRA | Same change, moved | Same change, old numbers |
| :--- | :--- | :--- |
| Comic style | 0.74 | 0.05 |
| HaDeS Turbo Faithful v0.1 | 0.54 | 0.05 |
| Pixel art style | 0.41 | 0.12 |
| Semi-realistic style | 0.36 | -0.07 |
| Realistic style | 0.32 | 0.23 |

- On the old numbers the turbo renders blurry (sharpness 9.1, against 21.5 moved) and the styles hardly show.
- Moved, the styles show but weaker than on Anima: the pixel art LoRA keeps its palette and drawing and loses the visible pixels.
- **Copying the LoRA onto the 24 inserted blocks does not help.** Each inserted block got the LoRA of the block it was copied from, at 0.5 and
  at 1.0: the images barely change and "same change" moves by 0.03 at most, up or down. The suite leaves those blocks alone.
- **Strength 1.5 helps some LoRAs:** pixel art goes from 0.41 to 0.79 and its pixels come back; the comic style stays at 0.75 with stronger ink.
  The realistic and semi-realistic ones get softer and worse (0.24 and 0.23), and the turbo overcooks, so keep it at 1.0.

## Prompt weights: not the SDXL scale

[Anima's model card](https://huggingface.co/circlestone-labs/Anima) says that prompt weighting works but needs higher values than SDXL, with `(chibi:2)` as its example. This looks at how much higher, and
at what a weight does (2026-12-29, 304 images, judged by eye and not blind).

![The same prompts at weight 1, 2, 3 and 6 on Anima and on an SDXL model](../docs/images/prompt_weights.webp)

**Why it differs, from ComfyUI's code.** For SDXL, ComfyUI moves the encoder output of the word away from an empty prompt. For Anima it sets the Qwen weights to 1 and multiplies the
output of the `llm_adapter` for that word. Anima's cross-attention then normalizes the keys (`k_norm`) and not the values, so the weight should change how much a word adds
more than where the model looks. That last step is a reading of the code; no separate test was made.

- **Anima:** `anima-base-v1.0`, `qwen_3_06b_base`; 896 x 1152, euler_ancestral / simple, 28 steps, CFG 5, shift 3. Weights 0.5, 1, 1.3, 1.6, 2, 2.5, 3 and the prompt without the word, seeds 101 / 202 / 303
  (192 images). Four concepts (chibi, red umbrella, fog, watercolor) also at 4, 6 and 10, seeds 101 / 202 (24).
- **Check on a finetune:** Anima Awakens Preview-2 with T200; chibi, red umbrella, crying and fog at 1, 1.6, 2, 3 and without the word, seeds 101 / 202 (40). It behaves the same.
- **SDXL:** `Illustrious from HaDeS v1.0.12` with ComfyUI's own nodes, euler_ancestral / normal, 28 steps, CFG 5; the same four concepts at 1, 1.3, 1.6, 2, 3 and 6, seeds 101 / 202 (48). One SDXL model, and with another look:
  compare how each one reacts, not the images.
- **Prompts,** fixed before drawing, no image repeated or left out. `{}` is the word with its weight. Prefix and negative as in [Setup](#setup), plus `watermark, signature, blurry, jpeg artifacts` in the negative; SDXL without
  `score_7, safe`.
  1. `1boy, solo, adult man, knight, armor, {chibi}, castle, forest, day`
  2. `1girl, solo, adult woman, black coat, {red umbrella}, city street, night, rain, neon lights`
  3. `1girl, solo, adult woman, {green hair}, red dress, sunset, orange sky, field`
  4. `no humans, lighthouse, sea, cliff, {watercolor}, clouds, scenery`
  5. `1girl, solo, adult woman, {crying}, upper body, white shirt, cafe, window`
  6. `1boy, solo, adult man, old man, fishing, {fog}, lake, boat, morning, mountain`
  7. `1girl, solo, adult woman, {cat}, reading, library, bookshelf, sitting, lamp`
  8. `A tall adult knight in silver armor stands on a stone bridge, with a {tiny blue dragon} on one shoulder, holding a spear. Autumn trees grow on both sides of the river.`

| What the word is | What a higher weight does on Anima |
|---|---|
| Style, mood, weather (chibi, watercolor, crying, fog) | Grows with the weight. 1.3 is a small change; from 2 it is plain in most seeds |
| An object already drawn (cat, umbrella) | Adds more of them: at 3 there are cats all over the shelves |
| A colour or detail already right (green hair, the dragon) | Almost nothing |

- **Lowering works too:** at 0.5 the fog is gone in the three seeds and the chibi knight has almost normal proportions. The umbrella and the cat stay.
- **It does not burn.** At 3 the 24 images are clean. At 6 the scene is still there; at 10 the composition changes (the chibi knight turns into a sticker, the lighthouse into a vignette) without burnt colours.
- **SDXL reacts sooner:** the knight is fully chibi at 1.6. At 3 parts of the scene change, and at 6 the fog erases the fisherman and the boat in both seeds.
- **Side effect:** in one seed of three, `red umbrella` from 1.6 up is also written on a neon sign ("Redt ummar").
- **A weight does not fix a missing thing elsewhere:** the dragon knight loses or misplaces the spear in two of three seeds at every weight.

**Use:** start at 1.5-2 for style, mood and weather, and go to 3 if needed. For an object that is already there, describe it instead. A CLIP score of each concept was also tried; it was too noisy to rank the weights.

## A 9B that writes the prompt

Here the 9B does not replace Anima's encoder. It rewrites the prompt in plain English and Anima reads that text as always. This is what `Anima 9B Interpreter` does with `adapter` off (2026-12-30).

![Four scenes, the same seed: Anima with the sentence as typed, and with the text the 9B wrote](../docs/images/nine_b_scenes.webp)

**Setup:** `anima-base-v1.0`, `qwen_3_06b_base`, euler_ancestral / simple, 28 steps, CFG 5, shift 3.9, 896 x 1152 for the languages; 24 steps, shift 3.5, 832 x 1024 for the scenes. Prefix and negative as in [Setup](#setup); for the languages the negative has `blurry, jpeg artifacts` instead of `artist name`. Seeds 71 / 72, no picture repeated or left out.
Writer: `qwen3.5_9b_anima_vision.safetensors` (6.28 GB, SHA256 `d7b3cc31d7c396f9a4b532458b06955bf0ff242c0a987ecdddee5c3bfce8a548`), `caption`, `thinking` 500. Judge: `qwen3.5_9b_int8_convrot` looks at each picture and answers short questions fixed before drawing; it does not see the prompt.

### Hard scenes, already in English

45 sentences: who does what to whom, looks that must not be swapped, two actions at once, three characters. A picture counts only if every answer is right.

| Scenes | Pictures | Anima alone | The 9B writes |
|---|---|---|---|
| Contact (who carries, feeds or shaves whom) | 36 | 19 | 28 |
| Looks of two or three characters | 24 | 22 | 23 |
| Two actions at once | 20 | 5 | 12 |
| Three characters | 10 | 3 | 6 |
| **All** | **90** | **49** | **69** |

- **+20 pictures** (95 % interval over scenes: +8 to +32). 18 scenes get better, 5 get worse and 22 stay the same.
- **What helps** is naming what makes each thing recognizable and what the hands do: the chef gets a white hat, the vampire sits in a dental chair. A version of the instructions that only kept to the request got 54, almost no gain.
- **Four versions of the instructions** were compared on these same scenes: 54, 66, 71 and the published one, 67 with an earlier file and 69 with this one. The last three are too close to rank, and new scenes could give a smaller gain.
- **What it breaks:** it can swap who does what. With the earlier file, "a policeman being handcuffed by a thief" became a policeman who handcuffs the thief.
- The writer and the judge are the same family of model, so the judge may read its own way of describing kindly. The four scenes above were chosen because they show the difference; they are not the average.

### The same sentence in nine languages

"An old fisherman in a yellow raincoat gives a red apple to a fox on a snowy bridge at night", six questions per picture, twelve per language:

| | English | The other eight together |
|---|---|---|
| Anima alone | 11 / 12 | 1 / 96 |
| The 9B writes | 12 / 12 | 92 / 96 |

Spanish, French, German, Russian, Japanese, Chinese, Korean and Arabic got 11 or 12 each with the 9B. By eye there are faults the questions miss: an extra person in Russian and two foxes in one Chinese picture. One sentence shows that it works, not how often. This test used an earlier file (`qwen3.5_9b_anima_lite4`, 5.5 GB, without vision) and earlier instructions, and was not repeated.

### Changing an image

The 9B looks at a picture and writes the whole scene with the change; Anima redraws the picture from its latent (image to image, denoise 0.7, 28 steps, 832 x 1024, seeds 171 / 172). The other arm uses the same picture and settings with the request alone, in English. The pictures come from the scenes above.

![Four pictures, the request alone and the text of the 9B](../docs/images/nine_b_changes.webp)

| 12 changes x 2 seeds | The request alone | The 9B writes |
|---|---|---|
| The change is there | 11 of 24 | 20 of 24 |
| The change is there and the rest was kept | 2 of 24 | 20 of 24 |

- **What fails:** a change of technique. "In watercolor" and "black and white, manga style" stayed half way in the four pictures: the latent keeps the old colours. From an empty latent, or with more denoise, they come out, with another framing.
- **Half right:** the red umbrella was only partly red, and where the bear was removed Anima painted something else with its shape. The judge accepted both.
- **With the prompt the picture was made with** (`original` input; Suite 0.6.2; same changes, seeds and judge): the 9B copies that prompt and makes only the change. The change is there and the rest was kept in 17 of 24, and the pictures stay a little closer to the first one (mean difference per pixel 29.7 of 255, against 32.1). With 24 pictures that is no clear winner. The three it loses are "remove the bear", in both seeds, and one red umbrella.
- **The seed the picture was made with** works like any other: 10 of 12 with seed 71, against 20 of 24.
- **It is not an editor.** The whole picture is drawn again: faces, clothes and small objects change a little.
- A person who describes the whole picture by hand would do better than the request alone. That was not measured.
- **Style from a picture** (3 pictures x 2 scenes x 2 seeds, by eye): technique, line and palette carry over. It is a description, so it does not copy an author's hand.

### Speed and the MTP layers

Tokens per second on the 5090, one run each. The MTP layers let ComfyUI write several words at once.

| File | Size | Tokens per second | One `caption`, `thinking` 500 |
|---|---|---|---|
| Last layer in 4 bits, no MTP, no vision | 5.50 GB | 39 | 15.7 s |
| The same with MTP | 5.78 GB | 83 | 6.3 s |
| **The same with MTP and vision** (published) | 6.28 GB | 83 | 6.1 s, 6.4 s with an image |

Taking the MTP layers out to save 0.28 GB makes it write at half the speed. Moving the last layer from 8 to 4 bits costs no speed.

### On smaller cards

The 5090 with its memory limited to the size of each card, 1152 x 1536, 28 steps, `qwen3.5_9b_anima_vision`. Seconds per picture with the 9B's text included, one run each; the first column also loads the model. `caption` has `thinking` 500, and is
the first time the 9B is loaded; the image column is `caption` with a picture and image to image at denoise 0.7. The last column is the highest extra system RAM.

| Memory | Anima alone | `detailed` | `caption` | `caption` with an image | Extra RAM |
|---|---|---|---|---|---|
| 12 GB | 18 | 14 | 17 | 17 | 4 GB |
| 8 GB | 15 | 14 | 17 | 18 | 6 GB |
| 6 GB | 15 | 17 | 30 | 32 | 10 GB |
| 4 GB | 15 | 28 | 59 | 64 | 12 GB |

Looking at a picture did not raise the peak of the card. A real card of that size is slower than a 5090: compare the columns, not the seconds. Not measured: a real small card, a PC with 16 GB of RAM, AMD.

Prompts, texts written, questions and the result of every picture: [`nine_exam.json`](lab/nine_exam.json), [`nine_languages.json`](lab/nine_languages.json) and [`nine_images.json`](lab/nine_images.json).

## Redrawing hands and faces

A quick screen of `Anima Detailer`: 12 images of anima-base (seed 42), one detailer seed, three tries per part, looked at once by eye, without a blind vote.

| Fix | Denoise | Found | Redrawn | Better | As good | Worse | Seconds per image (RTX 5090) |
|---|---|---|---|---|---|---|---|
| `hands` | 0.60 | 27 | 7 | 4 | 2 | 1 | 11-63 |
| `face` | 0.50 | 12 | 3 | 3 | 0 | 0 | 4-34 |

- **The word is not enough, the score is.** Asked LEFT or RIGHT in both orders, the 9B answered LEFT nearly always, so hardly any part changed. How much more it wants to say LEFT than RIGHT, averaged over both orders, tells the versions apart. The part changes from 0.6 up; the worse one had +1.94, so a high score is not a guarantee.
- **The prompt of the scene paints the scene again:** at 0.6 a small gardener appeared inside the gardener's hand. With a prompt per part, written by the 9B, it did not.
- **Hands it does not save:** the smallest ones (20-40 px) and those whose shape is not a hand.
- **Painted mask without the 9B:** the clasped hands came out well in 6 seconds (0.60). Asking for a rubber glove over a hand at 0.80 broke it.

Prompts, settings, boxes, scores and verdicts: [`detailer.json`](lab/detailer.json).

## Smaller checks

- **All-in-one file:** model + Qwen3-0.6B + VAE in one 5.63 GB checkpoint loads with ComfyUI's stock checkpoint loader and renders
  pixel-identical images.
- **Face detailer:** the MOSS Face Detailer of HaDeS MOSS Suite runs on Anima unmodified; its defaults do not suit it (20 steps, CFG 4.5 were used).
- **Prompts Anima fails** (HaDeS v3.0): who carries whom (0 / 6), exact counts of cutlery and cups, phrases of four or more words.

## Not measured

- `Anima Detailer` on more seeds, on finetunes, with turbo LoRAs or in a blind vote.
- The retrained encoders over several seeds or in a blind vote.
- Other seeds, samplers and sizes for the turbo cuts; the official turbo at 12 steps.
- Training a turbo in blocks 16-27 only. The table above cuts finished turbos.
- Style separation of the turbos and of Aesthetic v1.1.
- Feeding the quoted text letter by letter instead of as whole-word T5 tokens.
- A second training run of the 12-word test, or more words.
