<div align="center">

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/banner.webp" alt="HaDeS Anima Suite: ComfyUI nodes for Anima" width="100%">

# HaDeS Anima Suite

**ComfyUI nodes for the Anima model family: from your first image to your own merged model.**

[![Comfy Registry](https://img.shields.io/badge/Comfy_Registry-hades--anima--suite-ff6a55)](https://registry.comfy.org/publishers/hades/nodes/hades-anima-suite)
[![License: MIT](https://img.shields.io/badge/License-MIT-ff6a55)](LICENSE)
[![Hugging Face models](https://img.shields.io/badge/Hugging_Face-models-ffcc33)](https://huggingface.co/DeVilDoNia)

[Your first image](#your-first-image) · [What you can do](#what-you-can-do) · [Models](#hades-models-for-anima) · [Nodes](#nodes) · [Workflows](#example-workflows-examples) · [Changelog](CHANGELOG.md)

</div>

- **Simple to start:** six nodes make an image, and rarely used settings stay folded.
- **Everything in one pack:** prompts, LoRAs, turbo, two- and three-pass sampling, merging and saving, with no extra dependencies.
- **Measured, not assumed:** the tests behind the nodes and the models are in [tools/RESULTS.md](https://github.com/Devildonia/HaDeS-Anima-Suite/blob/main/tools/RESULTS.md).

## Your first image

<a href="https://youtu.be/-G7uN2s08tA"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/video_first_image.webp" alt="Video tutorial: your first Anima image, explained from zero" width="480"></a>

**Video tutorial:** [Your first Anima image, explained from zero](https://youtu.be/-G7uN2s08tA). Five nodes from an empty canvas, with every value explained. Audio in English, Spanish, French, German and Italian; subtitles also in Chinese and Japanese. Its workflow is [`HaDeS Anima Suite - Anima Awakens Example.json`](examples).

**More videos:**
- [How to prompt Anima](https://youtu.be/keOnnRmxgMM)
- [Artists and characters: mix your own style](https://youtu.be/eoV0RRA9IK4)
- [Easy img2img: change an image with one sentence](https://youtu.be/qrJxFSlI2Qg)

Or in four steps:

1. **Install** the Suite from ComfyUI-Manager (search *HaDeS Anima Suite*) or with git, and restart ComfyUI:

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/Devildonia/HaDeS-Anima-Suite
   ```

2. **Download three files** from [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima/tree/main/split_files):
   - `anima-base-v1.0.safetensors` in `models/diffusion_models`
   - `qwen_3_06b_base.safetensors` in `models/text_encoders`
   - `qwen_image_vae.safetensors` in `models/vae`
3. **Open the Simple Pass example**: it is in ComfyUI's template browser under the Suite's name, or drag [`HaDeS Anima Suite - Simple Pass Generation Example.json`](examples) onto the canvas.
4. **Write your prompt and press Run.** The image is saved in `output/Anima` with its settings inside the PNG.

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/workflow.webp" alt="The simple workflow, numbered: Anima Loader, Latent, Prompt Studio, KSampler, VAE Decode and Image Saver with the finished image" width="100%">

| | Node | What it does |
|---|---|---|
| **1** | Anima Loader | Loads the model, the text encoder and the VAE. |
| **2** | Anima Latent | Sets the size of the image. |
| **3** | Anima Prompt Studio | Takes what you want to see and what you don't, and tidies up the tags. |
| **4** | Anima KSampler | Draws the image, step by step. |
| **5** | Anima VAE Decode | Turns the result into an image you can see. |
| **6** | Anima Image Saver | Saves the PNG with its prompt, seed, model and LoRAs. |

The picture shows the same six nodes with [Anima Awakens](#hades-models-for-anima) and its settings.

<table>
<tr>
<td width="20%" align="center"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/g_warrior.webp" alt="A warrior with a huge sword standing on a giant skull in the desert" width="100%"><br><sub>Warrior</sub></td>
<td width="20%" align="center"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/g_festival.webp" alt="An oni in a red kimono walking through a lantern festival" width="100%"><br><sub>Night festival</sub></td>
<td width="20%" align="center"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/g_shrine.webp" alt="A shrine maiden sweeping at night under the rain" width="100%"><br><sub>Shrine in the rain</sub></td>
<td width="20%" align="center"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/g_sunflowers.webp" alt="A cyclist on a road between sunflower fields" width="100%"><br><sub>Sunflowers</sub></td>
<td width="20%" align="center"><img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/g_cafe.webp" alt="A woman reading in a cafe on a rainy day" width="100%"><br><sub>Rainy cafe</sub></td>
</tr>
</table>

<p align="center"><sub>Made with Anima Awakens Preview-1.</sub></p>

## What you can do

### Write prompts with artists and characters

Pick artists and characters from a local catalog that you can search. **Prompt Studio** joins them with your text and writes the tags the way Anima reads them.

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/prompt.webp" alt="Artist and Character Picker connected to Prompt Studio" width="85%">

What comes out of the nodes above:

```text
masterpiece, best quality, 1girl, solo, hatsune miku, vocaloid, (@ebifurya:1.2), @cougar \(cougar1404\), rain coat, neon sign "OPEN", She waits for the last train on an empty platform while the rain falls.
```

### Mix LoRAs, and use a turbo

**Multi-LoRA** holds any number of LoRAs, each with its switch, its strength and, if you open it, a strength per group of blocks. **Turbo LoRA** reads the settings from its file and gives them to the KSampler: 8 steps with no values to copy.

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/loras.webp" alt="Multi-LoRA with four LoRAs, and Turbo LoRA setting the KSampler to 8 steps" width="100%">

### Merge two models into your own

Choose how much of each model goes into every group of blocks, try the result in the same workflow and save it as a model file.

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/merge.webp" alt="Two model loaders into the Block Merger and the Model Saver" width="100%">

### Sample in two or three passes

**Dual-Pass** and **Triple-Pass KSampler** compose at a small size and refine at a larger one, in a single node. See the [example workflows](#example-workflows-examples).

---

## What the suite does, in detail

35 ComfyUI nodes for the **Anima** model family (CircleStone Labs / Comfy Org: `MiniTrainDIT` DiT + `Qwen3-0.6B` text encoder + 6-layer `llm_adapter` + 16-channel Wan 2.1 VAE): loaders, block, multi-model (TIES / DARE / Model Stock / SLERP) and LoRA mergers, a LoRA extractor and resizer, per-block LoRA strength, a model saver, prompt and pipeline helpers (including a local artist / character catalog), three samplers with a metadata reader for image savers, a detailer that redraws bad hands and faces, and a telemetry node, with a shared canvas UI.

Claims about what block groups, presets and schedulers do are measured with [`tools/anima_ablation.py`](tools/anima_ablation.py); results are in [`tools/ABLATION_RESULTS.md`](tools/ABLATION_RESULTS.md). Lettering, LoRA training, forgetting and turbo LoRA tests are in [`tools/RESULTS.md`](https://github.com/Devildonia/HaDeS-Anima-Suite/blob/main/tools/RESULTS.md).

1. **Topology detection (`28L / 40L / 52L`).** Detects Anima-2.0B (28 DiT blocks), 2.9B (40) and 3.8B (52) plus the 6-layer `llm_adapter`, and maps any depth onto a 34-band index (`0..27` DiT, `28..33` adapter) used by every merger: 2.9B and 3.8B by their known block positions, other depths proportionally.
   - **Anima 28 + Anima-2.9B + Anima-3.8B.** 2.9B is Anima's 28 blocks with 12 new ones interleaved, and 3.8B is 2.9B with 12 more. The three model mergers and the LoRA loaders match the blocks both sides share, in every direction; blocks only one side has keep their own weights and get no LoRA. The result keeps the depth of `model1` (`base_model` in the Multi-Model Merger), so put the larger model there to keep its new blocks.
   - **Where the 3.8B positions come from.** There is no official map. They are the ones [ComfyUI-Anima-Remap](https://github.com/shin131002/ComfyUI-Anima-Remap) (MIT) reconstructed, checked here by comparing weight samples of 2.9B with Anima-3.8B and 3.8B v1.1: the 40 original blocks are practically unchanged (cosine 0.999 or more) and all 12 new ones match the block they were copied from. In a [quick test](tools/RESULTS.md#anima-29b-and-38b-share-their-blocks) the LoRAs show their style on 3.8B, weaker than on Anima; if one falls short, try a strength up to 1.5 (not with turbo LoRAs).
   - **Merging the official models with each other does nothing:** the blocks they share are identical. Merge a finetune into the larger model.
2. **`llm_adapter` protection.** Mergers keep Model 1's adapter (`0.0`) and LoRA loaders strip adapter keys by default, following the training rule `llm_adapter_lr = 0`. Most finetunes leave the adapter untouched, but not all: `anima-aesthetic-v1.1` retrained it (see the results file).
3. **Diffusers / Kohya / OneTrainer / Musubi key remapping.** ComfyUI does not translate Diffusers-format Anima LoRAs (`transformer_blocks.X.attn1.to_q`, `ff.net.0.proj`, `text_conditioner`, …). A 24-rule converter maps them to native `MiniTrainDIT` keys, so Diffusers and Kohya LoRAs can be loaded or merged together.
4. **Pipeline helpers.**
   - **Prompt Studio:** strips `score_*` (and optionally `masterpiece`) tags for Anima-Aesthetic, normalizes Booru tags while keeping kaomojis and whitelisted tokens, builds the `ye-pop` / `deviantart` header, and scales the `T5XXL` emphasis weights.
   - **Loader:** model, text encoder and VAE in one node. It lists only Anima models and takes from an all-in-one file whatever it includes.
   - **Prompt Board:** large text boxes for quality tags, positive, negative, character and artist, sent through one cable or each through its own.
   - **9B Interpreter:** Qwen3.5-9B looks at your image and writes the prompt with the change you ask for, for easy image to image. Without an image, it turns an idea in any language into a clear description for Anima.
   - **Prompt Preview:** the prompt Anima receives, with the words added and removed since you typed it in colour.
   - **NAG:** Normalized Attention Guidance on cross-attention, for negative prompts at `CFG = 1.0` (Turbo / Lightning).
   - **Latent:** 16-channel latents with VAE validation (blocks the 64-channel Qwen-Image 2.1 VAE), 11 aspect presets, sizes snapped to 32 px.
   - **Corner Shield:** detects and heals or masks scribble-like marks in image corners.
   - **Artist & Character Picker:** searchable local catalog of Danbooru tags (83k artists, 57k characters, 12k series), output in Anima prompt form.
5. **Telemetry.** Reads the `info` outputs of the other nodes and checks flow-shift consistency, CFG = 1 without NAG, the 16 px resolution grid, the 16-channel VAE and adapter protection. Outputs a Markdown report, JSON and a one-line summary.
6. **LoRA Extractor.** Turns a finetune or merge into a LoRA against its base (SVD of the weight difference). Rank 32 of `anima_pixelart_from_hades_v1.0` against `anima-base-v1.0` is 132 MB instead of 4 GB and renders close to the full model.
7. **Multi-LoRA with block weights.** Any number of LoRAs in one node, each with an optional strength per DiT depth group. Where a LoRA acts differs per LoRA, so there are no fixed style / identity presets; `tools/anima_ablation.py --mode lora` measures a given LoRA.
8. **LoRA Resize.** Lowers a LoRA's rank (fixed, or per layer by an energy target). Measured: keeping about 90% of the energy or more stays visually close to the source.
9. **Model Saver.** Saves merged / LoRA-patched models with the patches baked in, in native ComfyUI or Diffusers layout, as `bfloat16`, `fp8_e4m3fn`, ComfyUI-native ConvRot `INT8` / `W4A4`, or `float32`. Native files load in the stock `Load Diffusion Model` node.

---

## HaDeS Models for Anima

| Model | What it is | Folder | Download |
|---|---|---|---|
| **Anima Awakens · Preview-1** | Checkpoint made from Anima base v1.0. An early preview, at about 10% of its planned training; new versions follow on the same pages. | `models/diffusion_models` | [Hugging Face](https://huggingface.co/DeVilDoNia/Anima-Awakens) · [Civitai](https://civitai.com/models/3097349/anima-awakens) |
| **Qwen HaDeS T100** | Text encoder for Anima. Awakens needs it, and it can be tried with other Anima finetunes in place of `qwen_3_06b_base`. | `models/text_encoders` | [Hugging Face](https://huggingface.co/DeVilDoNia/Qwen-HaDeS-Anima-Text-Encoder) · [Civitai](https://civitai.com/models/3097345/qwen-hades-t100-text-encoder-for-anima) |
| **HaDeS Anima 9B Vision** | Qwen3.5-9B in one 6.3 GB file for [`Anima 9B Interpreter`](#31-anima-9b-interpreter): it looks at your image and writes the prompt with the change you ask for. [`Anima Detailer`](#34-anima-detailer) uses it to find and judge what to redraw. | `models/text_encoders` | [Hugging Face](https://huggingface.co/DeVilDoNia/HaDeS-Anima-9B) · [Civitai](https://civitai.com/models/3101553) |
| **HaDeS Anima Turbo** | Two 8-step LoRAs, see [`Anima Turbo LoRA`](#28-anima-turbo-lora). | `models/loras` | [Hugging Face](https://huggingface.co/DeVilDoNia/HaDeS-Anima-Turbo) · [Civitai](https://civitai.com/models/3092444/hades-anima-turbo-loras) |

**To use Awakens:** pick the model and `Qwen_HaDeS_T100` in `Anima Loader`, with the usual Anima VAE. Settings: `euler_ancestral` / `simple`, 28 steps, CFG 5, flow shift 3.9, 1152 × 1536. Each model has its own license, stated on its page; the suite's does not cover them.

---

## Nodes

```
HaDeS Anima Suite
├── HaDeS/Anima Loaders (5 Nodes)
│   ├── 27. Anima Loader
│   ├── 14. Anima Diffusion Model Loader
│   ├── 15. Anima Text Encoder Loader
│   ├── 16. Anima VAE Loader
│   └── 17. Anima VAE Decode
├── HaDeS/Anima Mergers (11 Nodes)
│   ├── 1. Anima Model Block Merger
│   ├── 2. Anima Predictive Model Merger
│   ├── 25. Anima Multi-Model Merger
│   ├── 30. Anima Multi-LoRA
│   ├── 3. Anima Predictive Multi-LoRA (deprecated)
│   ├── 4. Anima LoRA Merger
│   ├── 5. Anima CLIP Block Merger
│   ├── 19. Anima Model Saver
│   ├── 20. Anima LoRA Extractor
│   ├── 21. Anima LoRA Block Weight (deprecated)
│   └── 22. Anima LoRA Resize
├── HaDeS/Anima Pipeline (13 Nodes)
│   ├── 6. Anima Prompt Studio
│   ├── 26. Anima Prompt Board
│   ├── 31. Anima 9B Interpreter
│   ├── 32. Anima Prompt Preview
│   ├── 23. Anima Artist & Character Picker
│   ├── 7. Anima Attention Guidance (NAG)
│   ├── 8. Anima Latent
│   ├── 33. Anima Image Start
│   ├── 9. Anima Universal LoRA Remapper
│   ├── 10. Anima Corner Shield
│   ├── 29. Anima Image Saver
│   ├── 35. Anima Image Compare
│   └── 18. Anima Suite Telemetry
└── HaDeS/Anima Samplers (6 Nodes)
    ├── 11. Anima KSampler
    ├── 28. Anima Turbo LoRA
    ├── 12. Anima Dual-Pass KSampler
    ├── 13. Anima Triple-Pass KSampler
    ├── 34. Anima Detailer
    └── 24. Anima Sampler Metadata
```

---

## 34-Band Block Index (measured)

Input names (`BLOCKS_Layout_Geometry`, …) are kept for workflow compatibility; the UI shows depth-based labels. "Share" is how much of an A→B change the group alone carries (swap-in, two model pairs, see [`tools/ABLATION_RESULTS.md`](tools/ABLATION_RESULTS.md)).

| Index | Native keys (`28L` / `40L` / `52L`) | Input name | UI label | Share of an A→B change |
| :--- | :--- | :--- | :--- | :--- |
| `00–04` | `blocks.0` .. ~18% depth | `BLOCKS_Layout_Geometry` | Early Blocks | 0.22–0.84 |
| `05–09` | ~18% .. ~36% | `BLOCKS_Global_Composition` | Early-Mid Blocks | 0.18–0.57 |
| `10–14` | ~36% .. ~54% | `BLOCKS_Subject_Identity` | Core Blocks (strongest) | 0.44–0.75 |
| `15–19` | ~54% .. ~71% | `BLOCKS_Material_Substance` | Mid-Late Blocks | 0.38–0.62 |
| `20–23` | ~71% .. ~86% | `BLOCKS_Art_Style_Medium` | Late Blocks | 0.19–0.38 |
| `24–27` | ~86% .. 100% | `BLOCKS_Lighting_Sharpness` | Final Blocks (weakest) | 0.12–0.32 |
| `28–33` | `llm_adapter.blocks.0..5` | `ADAPTER_Text_Alignment` | LLM Adapter Bridge | 0 when the finetune kept the adapter |

No group isolates one attribute: each moves composition, structure, texture and color together. Neither per-sublayer merges nor a late model switch separate style from composition either.

---

## Node Reference

### Part A — Mergers & LoRA tools (`HaDeS/Anima Mergers`)

#### 1. `Anima Model Block Merger`
- **Class:** `HaDeSAnimaModelBlockMerger`
- **Purpose:** Merges two Anima `MODEL`s per block group, reading patched (merged / LoRA) weights and skipping identical tensors.
- **Inputs:**
  - `model1`, `model2` (`MODEL`).
  - `base_ratio` (`FLOAT`, default `0.50`): ratio for non-block layers (`x_embedder`, `t_embedder`, `final_layer`). `0.0` = Model 1, `1.0` = Model 2.
  - `BLOCKS_Layout_Geometry` .. `BLOCKS_Lighting_Sharpness` (`FLOAT`, default `0.50`).
  - `ADAPTER_Text_Alignment` (`FLOAT`, default `0.00`): keeps Model 1's `llm_adapter`.
  - `recipe_override` (`STRING`, optional): 34-float CSV or the JSON export of the Predictive Merger.
- **Anima-2.9B with a 2B finetune:** connect the 2.9B to `model1`. If the 2B looks weak, raise the block ratios, up to `1.0`: in Anima-2.9B preview v1 the 28 shared blocks are identical to `anima-base-v1.0`, so what it learned is in its 12 inserted blocks, and those are kept at any ratio. In a quick screen (one finetune, two scenes, one seed each), `1.0` came closer to the 2B than `0.5`, with clean images. Replacing the inserted blocks with the 2B's broke every image (two finetunes), so the node does not offer it.

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/block_merger.webp" alt="Anima Model Block Merger" width="480">

#### 2. `Anima Predictive Model Merger`
- **Class:** `HaDeSAnimaPredictiveModelMerger`
- **Purpose:** Derives per-block ratios from weight similarity and divergence between the two models (or task vectors against `base_model` when connected) and outputs the merged model plus a reusable recipe.
- **Inputs:**
  - `model1`, `model2` (`MODEL`), `base_model` (`MODEL`, optional).
  - `preset`: `Style Transfer (Keep A identity, B style)`, `Interference Guard (Anti-Burn / Artifact Shield)`, `Complementary Richness (Fill gaps of A with B)`, or `Balanced Geometric Fusion`. Measured, the presets mainly scale Model 2 strength; `Style Transfer` stays closest to Model 1 and is shown as **Conservative (mostly Model 1)** in the HaDeS UI, since no merge keeps Model 1's composition with Model 2's style. For Model 2 detail on Model 1's composition, use the Dual-Pass KSampler with `model_pass2` at low denoise.
  - `target_influence` (`0.0..1.0`, default `0.50`), `aggressiveness` (`0.1..2.5`, default `1.00`).
  - `protect_llm_adapter` (`BOOLEAN`, default `True`): locks blocks `28..33` to Model 1.

#### 25. `Anima Multi-Model Merger`
- **Class:** `HaDeSAnimaMultiModelMerger`
- **Purpose:** Merges 2–4 Anima models with the community's standard methods. Every method except SLERP works on task vectors (`model − base_model`):
  - `TIES`: keeps each task vector's largest entries (`density`), elects a sign per entry from their sum and averages the agreeing ones.
  - `DARE` / `DARE-TIES`: drops entries at random with keep probability `density` and rescales the rest, then averages (`DARE`) or elects signs like TIES (`DARE-TIES`). `seed` fixes the drop mask.
  - `Task Arithmetic`: weighted average of the task vectors.
  - `Model Stock` (Jang et al. 2024): the average of the models pulled toward `base_model`, per tensor, by the angle between their task vectors; it ignores weights, `density` and `scale`. When the models changed the base in unrelated directions it stays close to the base.
  - `SLERP`: spherical blend of `model_1` and `model_2` only, `t = weight_2 / (weight_1 + weight_2)`; needs no `base_model`.
- **Inputs:**
  - `model_1`, `model_2` (`MODEL`), `model_3`, `model_4`, `base_model` (`MODEL`, optional; `base_model` is required by every method except SLERP and should be the checkpoint the models were finetuned from).
  - `weight_1`…`weight_4` (`0.0..2.0`): relative weights, normalized by their sum over the connected models.
  - `density` (`0.05..1.0`, default `0.5`), `scale` (`0.0..2.0`, default `1.0`; `1.0` has the strength of an average, higher extrapolates), `seed`.
  - `protect_llm_adapter` (`BOOLEAN`, default `True`): keeps the `llm_adapter` from `base_model` (from `model_1` for SLERP).
- **Memory:** like the other mergers it adds lazy patches that reference the input models and are evaluated when the model loads. Measured with four models (base + 3): about +0.05 GiB of RAM, and sampling takes ~3 s longer than a single model at 1024² (the merge is recomputed whenever the model is loaded).
- **Not measured:** which method gives better images. On a test with `anima-aesthetic-v1.1`, a pixel-art and a 3D finetune, the methods gave clearly different results and none kept the pixel-art look; pick by eye for your models.

#### 3. `Anima Predictive Multi-LoRA`
- **Class:** `HaDeSAnimaPredictiveMultiLoraLoader`
- **Deprecated:** replaced by `Anima Multi-LoRA` (30). It no longer appears in the node search; saved workflows load and render as before.
- **Purpose:** Loads up to 4 Anima LoRAs (`PRI`, `S2`–`S4`), remaps Diffusers / Kohya keys, and damps secondary slots by their overlap with the primary LoRA (reduced QR on the low-rank factors).
- **Notes:** per-slot 34-band curve; strips `llm_adapter` keys when `protect_llm_adapter = True`; `1/√N` damping on shared CLIP layers.
- **Presets (measured with two style LoRAs):** `Character + Style Fusion (A identity, B style)` leans towards slot 1 in composition and style alike and is shown as **Favor Slot 1 (PRI)** in the HaDeS UI; `Anti-Overcook`, `Orthogonal Synthesis` and `Balanced 50/50 Adaptive` stay within 0.03 of stacking the LoRAs at 1.0.

#### 4. `Anima LoRA Merger`
- **Class:** `HaDeSAnimaStandaloneLoraMerger`
- **Purpose:** Merges two Anima LoRAs (Diffusers and Kohya / ComfyUI formats can be mixed) into one `.safetensors` file with reduced QR-SVD:
  $$\Delta W = U_{\text{cat}} D_{\text{cat}} = Q_U (R_U R_D^T) Q_D^T$$
  so the SVD runs on a $2r \times 2r$ core instead of the full $M \times N$ matrix.
- **Modes:** `Additive (A + B, Multi-LoRA match)` (default) or `Interpolated (Lerp (1-r)A + rB)`, optional DARE pruning, and protection against overwriting a donor file.
- **Presets:** same formula family as the Multi-LoRA presets; `Character + Style Fusion` is shown as **Favor Donor A**.

#### 5. `Anima CLIP Block Merger`
- **Class:** `HaDeSAnimaCLIPBlockMerger`
- **Purpose:** Merges two Anima text encoders (`Qwen3-0.6B` 28 layers or `Qwen3.5-4B` 36 layers) across 5 bands: token embeddings (`vocab_embeddings`), early `[0–35%]` (`syntax_rigidity`), middle `[35–72%]` (`semantic_focus`) and late `[72%+]` (`style_abstraction`) layers, and the final norm (`final_projections`); the input names are kept for saved workflows.
- **Measured** (`qwen_3_06b_base` vs `qwen_3_06b_abliterated` on `anima-base-v1.0`, [`tools/ABLATION_RESULTS.md`](tools/ABLATION_RESULTS.md)): the late layers carry almost all of the difference. Taking only them from CLIP 2 gives 79–105% of the full image change (per metric), while the early, middle and embedding bands give 13–53% each. Every band changes composition, pose, texture and color together, like a different seed; none isolates syntax or style. The `Late B` button is therefore close to CLIP 2.

#### 19. `Anima Model Saver`
- **Class:** `HaDeSAnimaModelSaver`
- **Purpose:** Saves a `MODEL` with its merge / LoRA patches baked in (same lazy path as ComfyUI's checkpoint saver), as native ComfyUI or Diffusers layout, and passes the model through for downstream samplers.
- **Inputs:**
  - `model`: input `MODEL`.
  - `filename_prefix`: path under `ComfyUI/output` (default `diffusion_models/Anima_HaDeS_Merged`).
  - `save_format`: `Native ComfyUI (MiniTrainDIT)` or `Diffusers (HuggingFace / Trainer)`.
  - `precision`: `bfloat16 (Original Master)`, `fp8_e4m3fn (ComfyUI Native FP8)`, `convrot_int8 (Hadamard Rotated INT8)`, `convrot_int4 (Hadamard Rotated INT4)`, `float32 (Uncompressed)`. ConvRot uses ComfyUI's own `comfy.quant_ops` layouts (`int8_tensorwise` + convrot, `convrot_w4a4`) on the DiT block linears, with per-layer `comfy_quant` configs.
  - `llm_adapter_mode`: `Embed in Checkpoint (Full)`, `Strip (Pure DiT)`, `Export Adapter Separately` (bare `llm_adapter` keys, as `external_llm_adapter` expects).
  - `include_metadata`, `custom_author`, `custom_model_title`: SAI ModelSpec metadata. These three, `llm_adapter_mode` and `rounding` are folded as advanced.
  - `rounding`: how the merged weights are fitted to the precision of the file. `nearest` (default) takes the closest value, so a change smaller than the step is lost. `stochastic` goes up or down at random, the nearer the likelier: small changes stay on average, in exchange for some noise. The file is the same every time. `float32` keeps the merge in full and needs neither.
  - `clip`, `vae` (optional): connected, they are saved inside the file.
- **All-in-one files:** with `clip` or `vae` connected the file is a ComfyUI checkpoint, whatever `save_format` says, and a `diffusion_models/` prefix becomes `checkpoints/`. ComfyUI reads `output/checkpoints`, so press `R` and pick it in `Anima Loader` or `Load Checkpoint`. The text encoder and VAE are stored as `bfloat16` (`float32` if chosen); the precision applies to the model. `anima-base-v1.0` with both: 5.2 GB in `bfloat16`, 3.6 GB in INT8, 2.8 GB in INT4. At `bfloat16` and INT8, the all-in-one file renders the same image, pixel for pixel, as the same model with separate files.
- **Outputs:** `model` (pass-through), `saved_path`, `info`.

#### 20. `Anima LoRA Extractor`
- **Class:** `HaDeSAnimaLoraExtractor`
- **Purpose:** Saves `model_tuned − model_base` as a LoRA in `models/loras/`: truncated SVD per linear layer (`lora_up` / `lora_down` / `alpha`), full `.diff` / `.diff_b` for norm weights and biases, identical tensors skipped. Merge and LoRA patches on either input are included (same baked path as the Model Saver); quantized inputs are rejected with an error.
- **Inputs:**
  - `model_tuned`, `model_base` (`MODEL`).
  - `rank` (`4..256`, default `32`).
  - `export_filename` (`STRING`, saved under `models/loras/`).
  - `include_llm_adapter` (`BOOLEAN`, default `False`): also extract `llm_adapter` differences, for releases that retrained it (e.g. `anima-aesthetic-v1.1`).
  - `overwrite_existing` (`BOOLEAN`, default `False`).
- **Outputs:** `saved_lora_path`, `info` (includes the share of the difference kept by the rank, "energy kept").
- **Measured:** base → pixelart, rank 32: 132 MB, 94.5% energy kept, all keys load in the stock `LoraLoader`, renders at 0.87–0.96 of the way from base to the finetune on the suite's metrics; rank 128: 529 MB, 0.91–0.98.

#### 21. `Anima LoRA Block Weight`
- **Class:** `HaDeSAnimaLoraBlockWeight`
- **Deprecated:** replaced by the block weights of `Anima Multi-LoRA` (30), which give the same image; only a CLIP strength different from the model's is not there. It no longer appears in the node search; saved workflows load and render as before.
- **Purpose:** Applies one LoRA with a multiplier per DiT depth group (`blocks_00_04` … `blocks_24_27`, canonical 28-block index; on 2.9B and 3.8B an inserted block follows the block it was copied from) and `other_layers` for the embedders, final layer and unprotected `llm_adapter`. Keys are remapped like the other LoRA nodes.
- **Inputs:** `model`, `lora_name`, `strength_model`, the six group multipliers and `other_layers` (`-2..3`, default `1.0`); optional `clip`, `strength_clip`, `protect_llm_adapter` (default `True`).
- **Measured:** one style LoRA acted mostly in blocks 05–19, another in 00–04 (with most of its color change in 20–23); blocks 24–27 carried the least change for both. Fixed "style only" / "identity only" presets would be wrong for one of them, so the node has none; use `tools/anima_ablation.py --mode lora --lora <name>` to see where a LoRA acts.

#### 30. `Anima Multi-LoRA`
- **Class:** `HaDeSAnimaMultiLora`
- **Purpose:** Any number of LoRAs in one node. **+ ADD LORA** opens a searchable list; each row has its switch, name, strength and remove button, and the small bars open a strength per block group (the groups of `Anima LoRA Block Weight`).
- **Inputs:** `model`, `enabled` (off passes the model through and keeps the list), `loras` (the list as JSON, edited by the rows); `protect_llm_adapter` (advanced, default `True`); optional `clip`, only for LoRAs that train the text encoder.
- **Outputs:** `MODEL`, `CLIP`, `info`.
- **No presets, no damping:** a strength of 1.0 is 1.0. With one and two LoRAs the images are identical, pixel by pixel, to chained stock `Load LoRA` nodes, and with block weights to `Anima LoRA Block Weight`. LoRAs with `llm_adapter` weights are the exception while `protect_llm_adapter` is on.
- **Coming from `Anima Predictive Multi-LoRA`:** one LoRA renders the same image; two or more do not, because the old node weakened them by preset.
- **Few-step LoRAs** get a TURBO tag: in `Anima Turbo LoRA` they also set the KSampler.

#### 22. `Anima LoRA Resize`
- **Class:** `HaDeSAnimaLoraResize`
- **Purpose:** Lowers a LoRA's rank with an exact SVD of its low-rank factors (QR + small core SVD) and saves a new file in `models/loras/`; the source is never overwritten. Norm / bias diffs and unsupported formats (LoHa, LoKr, DoRA) are copied unchanged; keys are written in native Anima form.
- **Inputs:** `lora_name`, `target_rank` (max rank per layer, `1..256`, default `32`), `export_filename`; optional `dynamic_energy` (`0` = fixed rank; otherwise the smallest rank per layer that keeps that share of the layer's energy, capped at `target_rank`) and `overwrite_existing`.
- **Outputs:** `saved_lora_path`, `info` (size before / after, rank, mean and worst-layer energy kept).
- **Measured** (renders vs. the source LoRA, 0 = base model, 1 = source LoRA; every key loads in the stock LoRA loader):

  | LoRA | Variant | Size | Energy kept | layout / edges / texture / color |
  |---|---|---|---|---|
  | Niji_semi_realism_v5 (264 MB) | rank 16 | 66 MB | 86% | 0.79 / 0.80 / 0.88 / 0.92 |
  | | rank 32 | 132 MB | 94% | 0.85 / 0.87 / 0.91 / 0.95 |
  | | dynamic 0.90 | 85 MB | 93% | 0.82 / 0.83 / 0.89 / 0.94 |
  | dungeon_squad_style_anima_v1 (175 MB) | rank 16 | 44 MB | 75% | 0.57 / 0.59 / 0.65 / 0.61 |
  | | rank 32 | 88 MB | 89% | 0.68 / 0.72 / 0.79 / 0.80 |
  | | dynamic 0.90 | 80 MB | 90% | 0.69 / 0.73 / 0.74 / 0.77 |

  How far a LoRA compresses depends on the LoRA; the info output warns below 90% mean energy, where the dungeon rank-16 result visibly lost its pixel style.

---

### Part B — Pipeline nodes (`HaDeS/Anima Pipeline`)

#### 6. `Anima Prompt Studio`
- **Class:** `HaDeSAnimaPromptStudio`
- **Purpose:** Applies the CircleStone Labs prompt rules and exposes the `T5XXL` emphasis multiplier.
- **How it works:**
  - **Aesthetic tag guard:** with `Anima Aesthetic (Strip score_* & Slop Guard)` it strips `score_*`, `masterpiece`, `best quality`, `8k` and similar tags, which the Aesthetic models were trained without. `Anima Aesthetic v1.0b (Keep masterpiece, best quality)` keeps those two quality tags and still strips `score_*`.
  - **Booru sanitizer:** lowercases tags and replaces `_` with spaces, except whitelisted tokens (`score_*`, `score_*_up`, `safe_for_work`) and kaomojis (`^_^`, `o_o`, `>_<`, …).
  - **Style header:** in `Flat Vector / Graphic` mode, writes the non-anime header: one trigger (`ye-pop` or `deviantart`) on line 1, optional `artwork_title` on line 2, prompt on line 3. `header_mode = "Dual Legacy"` keeps the old two-trigger header; prompts that already start with a trigger are kept verbatim.
  - **Artist / character inputs:** a linked `artist` / `character` socket replaces the matching inline field (shown dimmed), even when the linked value is empty. Names are normalized to Anima form (`@artist`, spaces, literal parentheses escaped). Unescaped, `@hammer (sunset beach)` turns `(sunset beach)` into a weighted concept that leaks into the image ([results](tools/ABLATION_RESULTS.md#catalog-tags-and-parenthesis-escaping)).
  - **`t5_weight_multiplier`:** ComfyUI's Anima tokenizer (`comfy/text_encoders/anima.py`) forces the Qwen3 token weights to `1.0` and passes `(tag:weight)` through the `T5XXL` tokenizer to the `llm_adapter`; this slider scales those emphasis weights. Anima needs higher weights than SDXL: `(fog:2)` is a normal value ([results](tools/RESULTS.md#prompt-weights-not-the-sdxl-scale)).
  - **Advanced rows:** `t5_weight_multiplier` and the three header settings are folded behind `SHOW 4 ADVANCED` (`Show advanced inputs` in Nodes 2.0). Folded values still apply.

#### 26. `Anima Prompt Board`
- **Class:** `HaDeSAnimaPromptBoard`
- **Purpose:** Optional large text boxes for long prompts. One cable, `board`, carries the quality, positive, negative, character and artist texts to the Prompt Studio; each text also has its own output.
- **Use:** connect `board` to the Prompt Studio's `board` input. The texts then replace the Studio's own fields, even when a box is empty, and the Studio hides those rows. A Studio text with its own cable keeps that cable. The quality tags go first in the prompt, and only once if the 9B Interpreter already wrote them. `character` and `artist` take commas or one entry per line; the Picker can be linked to them.
- **With the 9B Interpreter:** connect `quality` to its `FIXED` row and `positive` to its `REQUEST`, and the Interpreter's `text` to the Prompt Studio's `POSITIVE` row or to the positive of a second Board. The other texts can go straight to the Studio.
- **UI:** click a box's title to fold it; a folded box shows the start of its text and is still used. Extra height goes to the positive prompt first.

#### 31. `Anima 9B Interpreter`
- **Class:** `HaDeSAnimaPromptInterpreter`
- **Purpose:** Qwen3.5-9B, the text encoder of MOSS-Image, looks at your image and writes for Anima the whole scene with the change you ask for (easy image to image, with `Anima Image Start`). Without an image, it rewrites your request in plain English. Write in any language and connect `text` to the Prompt Studio or to the Prompt Board's positive.
- **Needs:** a Qwen3.5-9B file in `models/text_encoders` with `qwen3.5_9b` in its name, such as [`qwen3.5_9b_anima_vision`](https://huggingface.co/DeVilDoNia/HaDeS-Anima-9B) (6.3 GB, with vision) or the INT8 (9.7 GB), and a ComfyUI version that supports MOSS-Image.
- **`mode`:** `caption` says what you ask for, with only the details that make it easy to recognize (a chef gets his white hat, a woman on a train gets nothing). `detailed` also adds pose, setting, light and textures, within the length Anima reads well (450 of 512 tokens). Over 60 words the request is copied sentence by sentence, and `detailed` adds two or three at the end.
- **`image` (optional):** the 9B looks at a picture and writes the prompt from it. It needs a writer with vision, and reads any size (big pictures are reduced for it). `image_use` chooses what it does:
  - `change it`: describes the picture with the change you ask for ("give the ghost a top hat"). Without a request it describes the picture as it is. For image to image, load it with `Anima Image Start` and connect its `latent` to the KSampler, with a denoise of 0.6-0.75. If the change does not appear, try another seed or a higher denoise. The 9B only writes: the KSampler redraws everything, so small details and faces change. If the colours drift, ComfyUI's `Transfer Color` (`reinhard_lab`) takes them back from the first picture; not when the change you asked for is a colour.
  - With `original`, which takes the prompt the picture was made with (the `prompt` output of `Anima Image Start`), the 9B copies that prompt and makes only the change, so artists, tags and names stay. It also works without a picture. Connect the same prompt to `original` in `Anima Prompt Preview` to see what changed.
  - `use its style`: describes how the picture is made (technique, line, palette, light) and then your request. It is inspired by the style, not a copy of it.
- **Kept as written:** `fixed_words` (quality tags, LoRA trigger words), artists with `@` and lettering in quotes.
- **`seed`:** other details for the same request in `detailed`. While the node keeps its settings it keeps its text, too; after restarting ComfyUI a word can change.
- **`thinking` (advanced):** how much the 9B may think before it writes; `0` writes at once. Used in `caption` up to 60 words in `detailed` above 60, and always with a picture or `original`; the row says `NOT USED` otherwise.
- **`adapter` (advanced, experimental):** `off` by default. With an adapter file (`9b_adapter` in its name, in `models/text_encoders`) the `clip` output reads the prompt with the 9B, mixed with Anima's own encoder by `adapter_amount`. Connect `clip` and `model`. The negative stays with Anima's encoder unless `negative_from_anima` is off.
- **With LoRAs:** the `model` input is only for mixing the two readings and does not reach the image. Connect the LoRA node's `MODEL` to the KSampler too, and its `CLIP` to this node's `clip`, never after it.
- **Measured:** on 45 hard scenes with two seeds, Anima drew 49 of 90 as asked with the sentence as typed and 69 with the 9B's text ([results](tools/RESULTS.md#a-9b-that-writes-the-prompt)).
- **Limits:** it can still name what you asked to leave out ("without glasses"), and `detailed` can add something odd. Read `text` before a long batch.

#### 32. `Anima Prompt Preview`
- **Class:** `HaDeSAnimaPromptPreview`
- **Purpose:** Shows the prompt Anima receives and what changed from the one you typed: the 9B Interpreter's rewriting, or the tags the Prompt Studio cleaned, moved and added.
- **Use:** connect `text` to `positive_string` of the Prompt Studio, or to `text` of the 9B Interpreter. The node follows the cable back to what you typed. If it says `ORIGINAL NOT FOUND` (another pack's node wrote the text), connect your text to `original`.
- **UI:** `Changes` marks added words in green and removed ones in red; a word that moved shows as both. A prompt in another language, or written again from scratch, shows the two texts instead. `Final` shows the prompt alone and `Copy` copies it. The first row counts words and tokens, and turns amber above 450 of the 512 tokens Anima reads.

#### 23. `Anima Artist & Character Picker`
- **Class:** `HaDeSAnimaArtistCharacterPicker`
- **Purpose:** Picks artists, a character and a series from a local Danbooru tag catalog shipped in `web/data/` (83,355 artists, 57,653 characters, 12,405 series with at least 20 posts; nothing is downloaded) and outputs them in Anima prompt form for Prompt Studio's `artist` / `character` inputs or any text node.
- **Inputs:** `artists` (comma-separated tags, optional `:weight`, e.g. `dairi:1.2, ebifurya`), `character`, `series`, `random_artists` (`0..4`, extra artists drawn by seed, never repeating a listed one), `random_min_posts` (default `200`), `seed`.
- **Outputs:** `artist` (e.g. `(@hammer \(sunset beach\):1.2), @dairi`), `character` (character + series, e.g. `firefly \(honkai: star rail\), honkai: star rail`), `info`.
- **UI:** click a row to open a search popup (prefix matches first, post counts shown; the catalog loads on first use); the current entries appear on top of the popup with −/+ for their prompt weight (artists, character and series; written as `(tag:1.2)`) and × to remove them; Shift+click edits the text.

#### 7. `Anima Attention Guidance (NAG)`
- **Class:** `HaDeSAnimaAttentionGuidance`
- **Purpose:** Normalized Attention Guidance on cross-attention only (recognized by its text keys, which are shorter than the image queries), inside a `start_percent` → `end_percent` window converted with `percent_to_sigma`. The positive queries re-attend over the negative prompt's keys / values and are blended with the reference NAG formula (scale, L1-norm ceiling `nag_tau`, `nag_alpha`).
- **Use:** negative prompts at `CFG = 1.0` on Anima-Turbo / Lightning. `nag_scale = 1.0` disables it. `only_anima = True` (default) bypasses non-Anima models via `unet_config.image_model`.

#### 8. `Anima Latent`
- **Class:** `HaDeSAnimaLatentPipelineGuard`
- **Purpose:** 16-channel latents (`[B, 16, H // 8, W // 8]`) with optional `model` / `vae` validation.
- **Shared seed:** connect the `seed` output to every node with a `seed` input, so one value reproduces the whole image. It starts on `fixed` and does not change the latent, which is empty.
- **Checks:**
  - **64-channel VAE:** raises a clear error if the 64-channel Qwen-Image 2.1 VAE is connected instead of the 16-channel `qwen_image_vae.safetensors`.
  - **Anima-2.9B `1280×1280`:** with `prevent_29b_white_bg_bias` (off by default), shifts `1280×1280` to `1216×1216`, following the community report that this size biases 2.9B towards white backgrounds (not measured here).
  - **Sizes:** 11 aspect presets (including `1:4` and `4:1`); custom sizes snap to 32 px, which also satisfies Anima's 16 px grid.

#### 33. `Anima Image Start`
- **Class:** `HaDeSAnimaImageStart`
- **Purpose:** loads an image at a size Anima draws well, ready for image to image and for the 9B Interpreter. It replaces the usual load, resize and VAE encode nodes.
- **Use:** connect `latent` to the KSampler, with a denoise of 0.6-0.75, and `image` to the 9B Interpreter. `latent` needs the `vae`; `width` and `height` give the size to other nodes.
- **Example:** the workflow of the [img2img video](https://youtu.be/qrJxFSlI2Qg) is on [Civitai](https://civitai.com/models/3027324).
- **`size`:** `Auto` keeps the shape of the image; the buttons give it 1, 1.8 or 2.4 megapixels, and `megapixels` any other. The rest are fixed sizes. Every size is a multiple of 32 px.
- **`fit`:** when the shapes differ, `crop the edges` fills the size and `keep it whole` cuts nothing and extends the colour of the edges. The image is never deformed.
- **`prompt`:** the positive prompt saved inside the image by A1111-style tools, by the `Anima Image Saver` or in a ComfyUI workflow with core text nodes; empty when there is none. Quality tags (`masterpiece`, `score_9`, `highres`...) are left out, so you put your own.

#### 9. `Anima Universal LoRA Remapper`
- **Class:** `HaDeSAnimaUniversalLoraLoader`
- **Purpose:** Loads a third-party Anima LoRA (Diffusers `transformer_blocks.*`, `ai-toolkit`, Kohya, OneTrainer, Musubi), converts keys with the 24-rule `DIFFUSERS_TO_COMFY` map, strips `llm_adapter` weights (`strip_llm_adapter = True`), optionally scrubs `NaN` / `Inf` and $>10\sigma$ outliers, and optionally saves a ComfyUI-native copy to `models/loras/`.

#### 10. `Anima Corner Shield`
- **Class:** `HaDeSAnimaCornerScribbleShield`
- **Purpose:** Handles the signature-like scribbles Anima sometimes draws in corners (learned from signed training art; negative prompts only reduce them).
- **Detection:** a corner is flagged when its high-frequency energy (99th percentile) exceeds that of the ring around it (99.5th percentile, one box size wide) by `0.14 - 0.10 × detection_sensitivity`. A mark on a flat background stands out from its surroundings; line art, texture or grain that continues into the ring does not. The box defaults to `10%` of the image (`0.03`–`0.50`), with expansion for large marks capped at 50%.
- **Measured** ([`tools/ABLATION_RESULTS.md`](tools/ABLATION_RESULTS.md), 968 Anima renders and 240 synthetic signatures): `detection_sensitivity` 0.5 / 0.75 (default) / 0.9 flags 0.4% / 0.9% / 1.7% of clean corners and catches 84% / 87% / 90% of the signatures. Misses are mostly signatures over busy backgrounds; false positives are mostly hard edges (window frames, pixel art) at the corner.
- **Modes:**
  - `Mask Only (No Pixel Modification)`: feathered `[B, H, W]` mask of the detected strokes for a second inpainting pass. Best on busy backgrounds.
  - `Smart Edge-Inward Blend (Auto-Heal)`: replaces the detected strokes (dilated, feathered outwards) with the clean edge ring (8–16 px outside the box) continued inwards. Removes marks cleanly on flat backgrounds and leaves a soft patch on busy ones; measured corner error drops 38%. Default.
  - `Aggressive Corner Fill (Forced)`: skips detection and always fills the corner boxes.
  - `Soft Corner Blur`: feathered local blur of the detected strokes. Softens marks but does not remove them (corner error unchanged).

#### 29. `Anima Image Saver`
- **Class:** `HaDeSAnimaImageSaver`
- **Purpose:** saves PNG images with their prompt, negative prompt, steps, sampler, scheduler, CFG, seed, size, shift, model and LoRAs, in the A1111 `parameters` format that Civitai and most image browsers read.
- **Use:** connect the images; there is nothing else to connect. The node follows the workflow up to the nearest Anima KSampler (single, Dual or Triple-Pass; the last two report pass 1) and writes what it really sampled with, after its profile, turbo LoRA or linked seed. The prompt is the one Prompt Studio wrote, or the text of a core text node.
- **Name:** `%seed%`, `%model%`, `%steps%`, `%cfg%`, `%sampler%` and `%date:yyyy-MM-dd%` (also `hh`, `mm`, `ss`) can be used in `filename_prefix`, folders included.
- **What goes in the file:** `write_metadata` writes the settings; `embed_workflow` writes the ComfyUI workflow, which also holds the prompt and file names. With both off the PNG holds no generation data. `hashes` (advanced) adds the SHA256 (AutoV2) of the model and LoRAs, which Civitai links them by; the first save of a session reads each file once, and nothing is looked up online.
- **Limits:** a model merged in the workflow is named after its sources, without a hash. LoRAs are read from the Suite's nodes and the core loaders. With other samplers the image is saved without settings, and the node says so.

---

#### 35. `Anima Image Compare`
- **Class:** `HaDeSAnimaImageCompare`
- **Purpose:** up to four versions of an image in one viewer: before and after the Detailer, each pass of the Dual or Triple-Pass, the same seed with and without a turbo.
- **Goes to each change:** it finds every part that differs, and the arrows take you from one to the next, close up. After the Detailer, that is each hand and each face it redrew. An image changed all over has no separate parts: click on it to zoom in, and again to go back.
- **`SLIDER` and `SIDE BY SIDE`:** two of them under the pointer, or all at once with the same zoom. With three or four, choose which goes on each side of the slider.
- **`BLIND`:** it shuffles the images and hides their names. You vote, it tells you which one you chose, and the votes add up from run to run. They are saved with the workflow.
- **Make the node larger** and the images grow with it.
- **Sizes:** each image keeps its own pixels, so an image and its enlarged version can be compared.
- **`names` (optional):** what to call them, in order: `before, after`.
- **Compare the passes of the Dual or Triple-Pass:** put an `Anima VAE Decode` after `pass1_latent` (and `pass2_latent`), and connect them with `decoded_image`.

### Part C — Samplers (`HaDeS/Anima Samplers`)

#### 11. `Anima KSampler`
- **Class:** `HaDeSAnimaKSampler`
- **Purpose:** Single-pass sampler for Anima's rectified flow. Flow shift `0` inherits the shift already set on the model (3, unless a node before changed it); other values override it with `multiplier = 1.0` (Anima's own setting; `ModelSamplingSD3` defaults to `1000`).
- **Features:**
  - **Extra schedulers:** `anima_beta57` (Beta α = 0.50, β = 0.70; more steps at low noise — measured, it converges slower than stock `beta`) and `anima_lightning_tdm` (the documented 4-step schedule, sigmas `1.0 → 0.9 → 0.75 → 0.5 → 0` at shift 3; other step counts use an improvised spacing; not tested on a TDM model).
  - **Variant profiles:** `Anima Base / Raehoshi`, `Anima Aesthetic Crisp`, `Anima Aesthetic Painterly (beta57)`, `Anima Turbo`, `Anima Lightning TDM`, `Anima 2.9B / 3.8B`.
  - **Optional decode:** when a VAE is connected, checks `latent_channels == 16` and also outputs the decoded image.

#### 28. `Anima Turbo LoRA`
- **Class:** `HaDeSAnimaTurbo`
- **Purpose:** Few-step sampling with one cable. Pick the LoRA and connect `turbo` to the `Anima KSampler`: it applies the LoRA and samples with the settings the file asks for. The KSampler shows them greyed out in place of its own; seed and denoise stay there. Dual-Pass and Triple-Pass have one turbo input per pass.
- **HaDeS turbo LoRAs:** Faithful (CFG 3.5, closest to Anima base) and DMD (CFG 1, the fastest), 8 steps each, on [Hugging Face](https://huggingface.co/DeVilDoNia/HaDeS-Anima-Turbo) and [Civitai](https://civitai.com/models/3092444/hades-anima-turbo-loras). Put them in `models/loras`.
- **Settings:** read from the file's metadata, key `settings` (e.g. `8 steps, euler / simple, CFG 3.5, shift 9`), or from `N steps` in its name at CFG 1. Few-step Anima LoRAs with settings come first in the list. A LoRA that names none asks for `steps` and `cfg`.
- **Inputs:** `lora_name`, `strength`, `enabled` (off: the KSampler goes back to its own settings, as with the node bypassed). Advanced: `steps`, `cfg`, `flow_shift`, `sampler_name` and `scheduler`, to override what the file asks for.
- **Outputs:** `turbo`, `info`.

#### 12. `Anima Dual-Pass KSampler`
- **Class:** `HaDeSAnimaDualPassKSampler`
- **Purpose:** Composition pass followed by an upscaled refinement pass (`1.25x`–`2.0x`), with the intermediate size snapped to 32 px.
- **Features:**
  - **Bridge between passes:** `Pixel-Space VAE Round-Trip (Lanczos 32px)`, the default, enlarges the decoded picture: connect the `vae`. The two latent methods skip the VAE but leave rough edges and blotchy skin that pass 2 redraws as they are; without a `vae` the node falls back to the latent and says so in the console.
  - **`model_pass2`:** optional different model for the refinement pass, e.g. composition with a character LoRA, detail with Anima-Aesthetic or Turbo. This is also the way to get Model 2 detail on Model 1's composition.
  - **`turbo_pass1`, `turbo_pass2`:** an `Anima Turbo LoRA` for that pass alone, also on top of `model_pass2`. It sets the pass's steps, CFG, sampler and scheduler, with or without a preset. Pass 1 takes the LoRA's shift too; pass 2 keeps its own unless you set `flow_shift` on the turbo node, because shift and denoise decide how much of the picture is redrawn. In three test scenes, the HaDeS DMD turbo in the refining passes kept the picture and its lines in about 60 % of the time; Faithful leaves more loose specks there.
  - **Blotches or a grid of dots with a turbo in pass 2:** seen with DMD on Awakens Preview-2, in a few scenes and by eye. Two causes:
    - **Too many steps:** at denoise 0.38, 8 steps blotched and 2 came out clean. Give pass 2 its own `Anima Turbo LoRA` node with `steps` at 2.
    - **Too large a picture:** those 2 steps are clean at 1728 x 2304 and leave dots on skin and water at 2016 x 2688. There, lower the denoise to 0.08, or leave pass 2 without a turbo.

#### 13. `Anima Triple-Pass KSampler`
- **Class:** `HaDeSAnimaTriplePassKSampler`
- **Purpose:** Three passes: composition at `1.0x`, an intermediate pass at ~`1.35x` (denoise ~0.38) and a low-denoise pass at ~`1.75x`–`2.0x` (denoise ~0.20), as an alternative to one large upscale step that must trade duplicated details (high denoise) against blur (low denoise). Optional `model_pass2` / `model_pass3`, and a turbo LoRA per pass (`turbo_pass1`, `turbo_pass2`, `turbo_pass3`) as in Dual-Pass.
- **Real noise depends on the shift:** a partial denoise is cut from the shifted schedule, so the same denoise starts at more noise with a higher shift. Denoise 0.48 at shift 3.5 on `beta` already starts at ~0.76 sigma and repaints the background. The defaults and the `Background-Safe` preset (pixel-space bridge, `euler` + `anima_beta57`, shift 3.0) keep Stage 2 at ~0.48 and Stage 3 at ~0.17; lower `denoise_stage2` toward 0.30 if a finetune still changes the background.

<img src="https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/triple_pass.webp" alt="Anima Triple-Pass KSampler with the Background-Safe preset" width="494">

#### 34. `Anima Detailer`
- **Class:** `HaDeSAnimaDetailer`
- **Purpose:** redraws badly drawn parts of a finished image. Write what to fix in `fix` (hands, a face, "hands, sword"): the 9B finds each one, Anima draws it again larger, and it goes back to its place. Connect it after the VAE Decode, with the same `model`, `clip`, `vae` and `negative` as the KSampler.
- **Needs:** a Qwen3.5-9B with vision in `models/text_encoders`, such as [`qwen3.5_9b_anima_vision`](https://huggingface.co/DeVilDoNia/HaDeS-Anima-9B) (6.3 GB). Without it, choose `off (only the painted mask)` in `writer` and paint the part.
- **`only_if_better`:** the 9B compares each new version with the original, in both orders, and a part changes only if the new one wins clearly. Good hands stay as they were. Off, it always puts the best of the tries.
- **`tries`:** versions of each part, each with another seed; the 9B keeps the best.
- **Its own prompt for each part:** the 9B writes what is in the close-up. With the prompt of the whole scene, Anima can paint a small person inside a hand. `fixed_words` go before it, exactly as written: quality tags, and the artist or LoRA words of the image.
- **`mask` (optional):** paint what to redraw and nothing is searched; each painted spot is a part. With a 9B it still writes the prompt and chooses the version. Without it, `fix` is the prompt (`a hand holding a cup`), one version is made and it is always used.
- **`denoise`:** how much a part changes: 0.6 for hands, 0.4-0.5 for a face that must stay the same.
- **Outputs:** the image, a `mask` of what changed, `boxes` (green: redrawn, grey: left as it was) and `info`, with the score and the prompt of each part.
- **Advanced:** steps, CFG, sampler and scheduler (a connected `Anima Turbo LoRA` sets its own), `surroundings` (how much around the part Anima sees), `crop_size`, `feather` and `max_parts`.
- **Measured (quick screen: 12 images of anima-base, one seed, three tries, [results](tools/RESULTS.md#redrawing-hands-and-faces)):** of 27 hands it redrew 7: by eye 4 are better, 2 are as good and 1 is worse. Of 12 faces it redrew 3, all better. 11 to 63 seconds per image with hands on an RTX 5090.
- **Limits:** it does not fix everything: a hand of a few pixels or one whose shape is not a hand usually stays as it was. Raise `tries` or change the seed. The 9B can find something that is not there, or miss a part: look at `boxes`. It repairs what is there; to change one object for another, use `Anima 9B Interpreter` with an image.

#### 24. `Anima Sampler Metadata`
- **Class:** `HaDeSAnimaSamplerMetadata`
- **Purpose:** Connect a KSampler's `info` output; it outputs `seed`, `steps`, `cfg`, `sampler_name`, `scheduler` (strings) and `denoise` for image-saver metadata nodes (e.g. Image Saver Metadata). The values are the ones actually sampled with, after the profile / preset is applied, so the metadata cannot drift from a separate settings node. Dual / Triple-Pass report pass 1, the pass that generates the image. Any other `info` string raises an error instead of saving made-up values.

---

### Part D — Loaders & VAE Decode (`HaDeS/Anima Loaders`)

#### 27. `Anima Loader`
- **Class:** `HaDeSAnimaLoader`
- **Purpose:** Loads the model, the text encoder and the VAE in one node, with the same checks as the three separate loaders below.
- **Model list:** only the Anima `.safetensors` files of `models/diffusion_models` and `models/checkpoints` (shown as `checkpoints/...`), recognized by their header.
- **All-in-one files:** a text encoder or VAE inside the model file is used, and its row is turned off. A workflow saved with an all-in-one file runs on a computer without the separate files.
- **Advanced:** `weight_dtype` and `clip_device`. The shift is set in the KSampler. For an external `llm_adapter`, the text encoder's precision or the VAE's, use the separate loaders.

#### 14. `Anima Diffusion Model Loader`
- **Class:** `HaDeSAnimaModelLoader`
- **Purpose:** Loads Anima checkpoints in native ComfyUI or Diffusers layout (`transformer_blocks.*`, `patch_embed.proj.*`, `time_embed.t_embedder.*`, `text_conditioner.*`, converted in memory), optionally injects an external `llm_adapter` (e.g. `Anima-3.8B-expanded_adapter.safetensors`), detects `28L / 40L / 52L` topology. `flow_shift` stays for saved workflows: its row shows only when the workflow has a value other than 3, and it counts when the KSampler's shift is `0`.

#### 15. `Anima Text Encoder Loader`
- **Class:** `HaDeSAnimaCLIPLoader`
- **Purpose:** Loads `qwen_3_06b_base.safetensors` after checking its header for the 1024-dim Qwen3-0.6B architecture (rejects T5-XXL, CLIP-L or 3584-dim Qwen2.5-7B files), with a `cpu (Low-VRAM 6GB Safe)` placement option. ComfyUI selects the Anima text encoder from the weights themselves, whatever `clip_type` is used.

#### 16. `Anima VAE Loader`
- **Class:** `HaDeSAnimaVAELoader`
- **Purpose:** Checks the VAE header before loading to reject the 64-channel Qwen-Image 2.1 VAE (which shares the filename `qwen_image_vae.safetensors`), with `bfloat16` as the default precision.

#### 17. `Anima VAE Decode`
- **Class:** `HaDeSAnimaVAEDecode`
- **Purpose:** Decodes 16-channel latents, switching to tiled decode above `auto_tile_mp_threshold` (default `1.35 MP`) or when free VRAM is low. Use `Anima Corner Shield` after it to handle corner marks.

#### 18. `Anima Suite Telemetry`
- **Class:** `HaDeSAnimaSuiteTelemetry`
- **Purpose:** Collects the `info` outputs of HaDeS nodes, groups them by pipeline phase (architecture, conditioning & LoRAs, sampling & guidance, post-processing) and checks: flow-shift consistency between loader and sampler, `CFG = 1` without NAG, the 16 px resolution grid, the 16-channel VAE, and `llm_adapter` protection. Outputs a Markdown report, a JSON payload and a one-line summary.
- **Info contract:** every HaDeS node ends its `info` output with one machine-readable line, `HADES_META {"node": ..., ...}` (keys per node in `HADES_META_SCHEMA`). Telemetry reads values from that line; the prose above it is for humans only and can change freely. `info` strings without the line (older versions, other packs) still go through the legacy text parser.

---

## Regional Prompts

ComfyUI's stock `ConditioningSetArea` / `ConditioningSetMask` work on Anima. In a two-character test (left / right, 8 seeds) a single natural-language prompt ("the girl on the left has …, the girl on the right has …") placed both correctly 8/8 and separated them better than area or mask conditioning, so the suite has no regional node ([results](tools/ABLATION_RESULTS.md#regional-prompts)).

---

## HaDeS Node UI vs. Standard ComfyUI Widgets

The suite draws its own canvas widgets (`web/hades_widgets.js`): a neutral dark palette with one accent color (green / amber / red only signal state), quiet uppercase row labels, preset buttons that highlight the active preset, and a compact status panel per node. Every node enforces a minimum width so nothing clips or overlaps, and hover tooltips explain each control.

![Anima KSampler with the HaDeS widgets (left) and the standard ComfyUI widgets (right)](https://raw.githubusercontent.com/Devildonia/HaDeS-Anima-Suite/main/docs/images/ui_hades_vs_standard.webp)

To use the plain ComfyUI inputs instead, open **Settings → HaDeS Anima Suite → Appearance** and enable `Use standard ComfyUI widgets on HaDeS nodes` (setting id `HaDeS.ClassicUI`). It applies immediately to all 35 nodes; a single node can also be switched from its right-click menu (**HaDeS Suite → Use standard ComfyUI widgets**).

Both the classic LiteGraph canvas and the Vue node renderer (*Nodes 2.0*, `Comfy.VueNodes.Enabled`) are supported, including the classic-widget toggle.

---

## Example Workflows (`examples/`)

1. **`HaDeS Anima Suite - Simple Pass Generation Example.json`:** `Anima Loader`, Prompt Studio, Latent, `Anima KSampler`, VAE decode and `Anima Image Saver`.
2. **`HaDeS Anima Suite - Dual Pass Generation Example.json`:** composition at 1.0 MP and a 1.5x refinement pass with the pixel-space bridge and `model_pass2`.
3. **`HaDeS Anima Suite - Triple Pass Generation Example.json`:** `1.0x → 1.35x → 1.75x` with `Anima Triple-Pass KSampler`.
4. **`HaDeS Anima Suite - Artist Picker & Sampler Metadata Example.json`:** the Simple Pass graph with `Anima Artist & Character Picker` feeding Prompt Studio's artist / character inputs (one listed artist plus one random draw) and `Anima Sampler Metadata` reading the KSampler's info for the metadata nodes of other packs; previews show its values.
5. **`HaDeS Anima Suite - LoRA Toolkit Example.json`:** `Anima Universal LoRA Remapper` and `Anima Multi-LoRA` (with a strength per block group) in the generation graph, plus a bypassed group with `Anima LoRA Extractor`, `Anima LoRA Resize` and `Anima LoRA Merger` (they write files to `models/loras`; enable a node with Ctrl+B).
6. **`HaDeS Anima Suite - NAG, Corner Shield & Telemetry Example.json`:** `Anima Attention Guidance (NAG)` before the KSampler, `Anima Corner Shield` after the decode and `Anima Suite Telemetry` auditing the info outputs of 7 nodes.
7. **`HaDeS - Anima Suite - Merge Workflow Example - Medium.json`:** two donors (`anima-base-v1.0`, `anima-aesthetic-v1.1`) through `Anima Model Block Merger`, `Anima Predictive Model Merger`, `Anima Multi-Model Merger` (SLERP of the two donors), `Anima CLIP Block Merger` and an empty `Anima Multi-LoRA` for your own LoRAs, with a preview per result, merge telemetry and a bypassed `Anima Model Saver`.
8. **`HaDeS Anima Suite - Anima Awakens Example.json`:** the five-node workflow of the first tutorial, with the settings for Anima Awakens Preview-2 and its text encoder T200: 1152 x 1536, 28 steps, CFG 5, `euler_ancestral` / `simple`, shift 3.9.

All examples use only HaDeS and core ComfyUI nodes. The generation examples save to `output/Anima`; the merge example only previews.

---

## Measuring Block Groups, Presets and Schedulers

[`tools/anima_ablation.py`](tools/anima_ablation.py) queues fixed prompt × seed grids on a running local ComfyUI (HTTP API only) and compares the results with numpy + Pillow image statistics (layout, edges, texture, color). Modes: `groups`, `presets`, `schedulers`, `lora` (one LoRA per block group, through LoRA Block Weight), `lora_presets` (Multi-LoRA presets) and `clip` (CLIP Block Merger bands, `--clip` vs `--clip-b`).

```bash
python tools/anima_ablation.py --mode groups --model-a anima-base-v1.0.safetensors --model-b <finetune>.safetensors --out <folder>
```

Re-running with the same `--out` resumes. Check the contact sheets as well as the numbers: noise artifacts can score as texture change.

[`tools/corner_shield_measure.py`](tools/corner_shield_measure.py) measures the Corner Shield in-process (no server): flagged clean corners per sensitivity on a folder of renders, then recall and heal error on synthetic signatures drawn into clean corners.

```bash
python tools/corner_shield_measure.py --images "<renders>/**/*.png" --out <folder>
```

---

## Project Structure

```
Comfyui-HaDeS-Anima-BlockMerger/
├── .github/workflows/ci.yml  # CI (Python 3.10-3.12 + JS syntax checks)
├── __init__.py               # 34-band topology, Diffusers remapper, info contract, 5 mergers, Model Saver, LoRA Extractor, LoRA Block Weight, LoRA Resize
├── anima_pipeline_nodes.py   # Prompt Studio, Prompt Board, Artist & Character Picker, NAG, Latent, LoRA Remapper, Corner Shield, Telemetry
├── anima_interpreter_nodes.py # 9B Interpreter
├── anima_detailer_nodes.py   # Detailer
├── anima_image_compare_nodes.py # Image Compare
├── anima_9b_adapter.py       # The 9B Interpreter's optional adapter
├── anima_prompt_preview_nodes.py # Prompt Preview
├── anima_ksampler_nodes.py   # Single, Dual-Pass and Triple-Pass KSamplers, Turbo LoRA, Sampler Metadata, Anima schedulers
├── anima_multi_lora_nodes.py # Multi-LoRA
├── anima_image_start_nodes.py # Image Start
├── anima_image_saver_nodes.py # Image Saver and the record of what each node sampled
├── anima_loader_nodes.py     # Anima Loader, model / text encoder / VAE loaders and VAE Decode
├── web/
│   ├── icon.png
│   ├── hades_suite.js        # Extension entry point and settings (35 nodes)
│   ├── data/                 # Local Danbooru tag catalog (artists, characters, series) for the picker
│   ├── hades_widgets.js      # Shared canvas widgets, design tokens, Vue-node adapter
│   ├── hades_mergers_ui.js   # Merger, LoRA, Saver, Extractor, Block Weight and Resize node UIs
│   ├── hades_pipeline_ui.js  # Pipeline, Picker (catalog search) and Telemetry node UIs
│   ├── hades_ksampler_ui.js  # Sampler node UIs
│   ├── hades_multilora_ui.js # Multi-LoRA list and LoRA search
│   ├── hades_compare_ui.js   # Image Compare viewer
│   └── hades_loaders_ui.js   # Loader and VAE Decode node UIs
├── examples/                 # Example workflows
├── docs/images/              # README screenshots (not in the Registry package)
├── tools/
│   ├── anima_ablation.py     # Measurement script (dev tool, not a node)
│   ├── corner_shield_measure.py  # Corner Shield detection / heal measurement (dev tool)
│   ├── ABLATION_RESULTS.md   # Measured results
│   ├── RESULTS.md            # Lettering, training and turbo LoRA tests
│   └── lab/                  # Scripts behind RESULTS.md (not in the Registry package)
├── tests/
│   ├── test_hades_suite.py   # 48 test suites (standalone stubs or real ComfyUI)
│   ├── smoke_test.py         # Boots a real ComfyUI server and runs graphs through it
│   ├── frontend_test.py      # The HaDeS widgets in a headless browser (classic + Nodes 2.0)
│   └── frontend_checks.js    # In-page checks used by frontend_test.py
├── CHANGELOG.md
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Running Tests

```bash
python tests/test_hades_suite.py
```

Set `HADES_FORCE_STANDALONE_STUBS=1` to run against the bundled stubs instead of a ComfyUI install.

The smoke test starts a real ComfyUI with only this pack loaded, checks that all nodes and web files register and runs a graph through the execution engine (CI does this on CPU with the latest ComfyUI):

```bash
python tests/smoke_test.py --comfy-dir /path/to/ComfyUI
```

Add `--models --lora <an Anima LoRA>` to also merge, apply a LoRA, sample, extract a LoRA and save a ConvRot INT8 checkpoint with real Anima models (defaults: `anima-base-v1.0`, `anima-aesthetic-v1.1`, `qwen_3_06b_base`, `qwen_image_vae`; override with `--unet`, `--unet2`, `--clip`, `--vae`). Run it from the ComfyUI environment before a release.

The frontend test opens that server in a headless browser and checks the HaDeS widgets on all 35 nodes, in the classic canvas and in Nodes 2.0: native widgets hidden, links dropped on a row reaching its input, sockets on their rows, the vanilla view complete and the dropdown filter box. It needs `pip install playwright`; CI runs it with Playwright's Chromium, locally `--channel msedge` or `--channel chrome` uses an installed browser:

```bash
python tests/frontend_test.py --comfy-dir /path/to/ComfyUI --channel msedge
```

---

## License

MIT License — © 2026 **HaDeS**.
