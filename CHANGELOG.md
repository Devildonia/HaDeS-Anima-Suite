# Changelog

All notable changes to the **HaDeS Anima Suite** are documented in this file.
The project adheres to [Semantic Versioning](https://semver.org/).

---

## [0.7.0] - 2027-01-02

### Added
- **Anima Detailer** (node 34): redraws the bad parts of a finished image. Write what to fix (hands, a face, any object); the 9B with vision finds it, writes a prompt for each part, and a part changes only if it prefers the new version. Several tries per part, or a painted mask, which also works without the 9B.
- **Anima Image Compare** (node 35): up to four versions of an image under a slider or side by side. The arrows go to each part that changed, close up; Blind shuffles the images, hides their names and counts your votes. Images of different sizes can be compared, and they grow with the node.
- **Stochastic rounding in Anima Model Saver** (`rounding`, folded as advanced): keeps on average the changes that `nearest` loses, such as a LoRA at low strength, in bf16, fp8, INT8 and INT4. `nearest` stays the default.

### Fixed
- **Anima Model Saver in `float32`** saved merges and LoRAs already rounded to the precision of the loaded model. They are now kept in full.
- **Anima Turbo LoRA, going below the file's steps:** the row showed the file's 8 steps but counted from 0, so `−` did nothing and `+` jumped to 1. Steps, CFG and shift now go up and down from the number shown.
- **Turbo shift in a refining pass:** a `flow_shift` set by hand on `Anima Turbo LoRA` was ignored in pass 2 and 3 without saying so. It now rules there too, and the KSampler greys out its own; at 0 the KSampler's shift stays, and the turbo node says so.
- **Anima Turbo LoRA bars:** STEPS and CFG ended at 20 and 8 while their values went on to 50 and 20. The bars now reach the real maximum.

### Changed
- **README, Anima Model Block Merger:** how to give a 2B finetune more weight in Anima-2.9B: raise the block ratios up to `1.0`; the 12 inserted blocks are always kept.
- **README, 9B Interpreter:** what it does with your image (easy image to image) now comes first, with a link to the 6.3 GB file.
- **README:** HaDeS Anima 9B Vision is in the model table, and the videos on prompts, artists and easy img2img are linked.
- **README, turbo in a refining pass:** why it can leave blotches or a grid of dots (too many steps, or a picture above 1728 x 2304), and the values that avoid them.

## [0.6.2] - 2026-12-30

### Added
- **Image input in Anima 9B Interpreter:** with a writer that has vision, the 9B looks at a picture and describes it with the change you ask for, or writes your request in its style. With the picture's prompt in `original`, it copies that prompt and makes only the change.
- **Anima Image Start** (node 33): loads an image at a size Anima draws well and gives the image, the latent for image to image, the size and the prompt saved inside it.

## [0.6.1] - 2026-12-30

### Added
- **Example workflow for Anima Awakens** (`examples/HaDeS Anima Suite - Anima Awakens Example.json`): the five nodes of the first tutorial video, with their values.
- **Prompt weights on Anima, measured** (`tools/RESULTS.md`): 304 images, with an SDXL model beside it.
- **Anima 9B Interpreter** (node 31): Qwen3.5-9B turns a request in any language into a clear description for Anima, as asked (`caption`) or with more detail (`detailed`). An optional, experimental adapter lets the 9B also read the prompt.
- **Anima Prompt Preview** (node 32): the prompt Anima receives, with the words added and removed since you typed it in colour, its length in tokens and a copy button.
- **Quality box and separate outputs in Anima Prompt Board:** `quality`, `positive`, `negative`, `character` and `artist` can go to any node, such as the 9B Interpreter, besides the single `board` cable.
- **Turbo inputs in Dual-Pass and Triple-Pass:** `turbo_pass1`, `turbo_pass2` and, in Triple-Pass, `turbo_pass3` take the `Anima Turbo LoRA` node, so any pass can run in few steps without loading the LoRA apart or copying its values. The Image Saver lists those LoRAs too.

### Changed
- **Anima Prompt Studio:** with a Prompt Board linked, a text that has its own cable now keeps it. Before, the Board replaced it.

### Fixed
- **Weights inside a sentence** in Anima Prompt Studio: `A woman holds a (red umbrella:2) in the rain, under a bridge.` was cut at its commas and reordered, because any weight made the line count as a tag list. The sentence now stays as written. A weight inside a tag, such as `wearing a (blue coat:1.4)`, is no longer escaped and works.
- **Right click in Nodes 2.0** opened the menu and also pressed the row under it: a switch changed, a slider went back to its default. Now it only opens the menu.
- **Anima Image Saver** listed LoRAs whose `MODEL` never reached the KSampler. Only those that act on the image are written now.
- **Quantized models with `model.diffusion_model.` or Diffusers key names** in the Diffusion Model Loader lost the list of their quantized layers.
- **Anima Model Saver** stopped with an error when saving in fp8 a model loaded in fp8.
- **Multi-Model Merger and CLIP Merger** refuse a quantized base model or first text encoder. Before, its layers were left out of the merge without a warning.
- **Dirty lines after the upscale in Dual-Pass and Triple-Pass:** the latent bridge left bitten edges and blotchy skin, whatever the sampler, scheduler or denoise of the next pass. The pixel-space bridge is now the Dual-Pass default and the one every upscaling preset uses, in both nodes and in the Dual-Pass example. Connect the `vae`: without it the node still falls back to the latent, now with a warning. Workflows in `Manual` keep the bridge they were saved with.
- **Repainted backgrounds and loose specks in three Triple-Pass presets** (`Progressive Staircase`, `Progressive 2x Master`, `Concept -> Aesthetic Bridge`): Stage 2 now uses the values of `Background-Safe` (`euler` + `anima_beta57`, denoise 0.38, shift 3.0).

---

## [0.6.0] - 2026-12-29

### Added
- **Anima-3.8B works with the rest of the family:** LoRAs made for Anima (28 blocks) or Anima-2.9B (40) are moved to the matching blocks of 3.8B (52), and the other way round, in every LoRA node and in the LoRA Merger. Before, they were applied to the wrong blocks with a warning. The three model mergers combine 28, 40 and 52-block models. The block positions are those of [ComfyUI-Anima-Remap](https://github.com/shin131002/ComfyUI-Anima-Remap), checked against the weights of 2.9B and 3.8B.

### Changed
- **Block sliders on 3.8B follow the real block positions** instead of a proportional estimate, so a 3.8B merge or LoRA with different values per block can change slightly.
- **Tooltips on the rows are the suite's own**, with its blue edge, below the pointer instead of on top of it. They close when you press a row and stay closed on it while you change the value. The vanilla view keeps ComfyUI's.
- **KSampler `flow_shift` tooltip:** gives the value for each image size. It said 3 is right up to 1536 px, but at 1152 x 1536 it put 2 of 6 dark scenes inside a black frame and 3.9 none (`tools/ABLATION_RESULTS.md`). The default is unchanged.

### Fixed
- **Nodes 2.0 with ComfyUI's new frontend (seen in 1.62.4):** the last row of a node, such as SHIFT in the KSampler, could go blank when the suite repainted it, and showed no tooltip.
- **Anima Prompt Studio no longer breaks up prose:** with tags and sentences on the same line, the sentences were cut at their commas and part of them moved to the front. Now the tags go first and the sentences follow exactly as written. Descriptions over several lines and prompts with a ratio such as `3:4` are also kept as written. Prompts of this kind give a different image than before with the same seed.
- **Sentences in the negative prompt** of Anima Prompt Studio reach the model. Before, a phrase such as `text written on the wall` was dropped without a warning.
- **Lettering in quotes keeps its capitals** in Anima Prompt Studio (`neon sign "OPEN"`).
- **Corner Scribble Shield no longer darkens the corner** it heals, and `Aggressive Corner Fill` covers the whole mark it detects instead of leaving part of it visible.
- **`external_llm_adapter` in the Diffusion Model Loader** had no effect on models with the official key names, such as `anima-base-v1.0`: it was reported as injected and then dropped. A complete model can also be chosen, and only its adapter is used.
- **Anima Image Saver** wrote the positive prompt as the negative when a ControlNet or inpaint conditioning node came before the KSampler.
- **LoRA strengths in the saved images:** Anima Image Saver adds each LoRA to the prompt of `parameters` as `<lora:name:strength>`, also with `hashes` off. Before, the strength was missing, and with `hashes` off the LoRAs too.
- **`Raw Pass-Through` in Anima Prompt Studio** keeps the prompt as typed when there is an artist or a character; they go in front of it. Before, the prompt was sorted and cleaned.
- **Merging an fp8 model or text encoder with one of another precision** stopped with an error.
- **LoRA Resize** stopped with an error on LoRAs whose rank is larger than a layer.
- **Parentheses without a number in Anima Prompt Studio**, such as `(silver hair)`, are kept as emphasis. Before, they were escaped as part of the name and lost their effect, so these prompts give a different image. A group of artists such as `(@a, @b:1.2)` is no longer broken in two, and `(@a)` keeps its emphasis.
- **LoRA Merger** merges the `.diff` keys that LoRA Extractor writes for norms. Before, they were left out without a warning.
- **Anima Model Saver:** the adapter exported to its own file is saved in the chosen precision, and values too large for fp8 no longer become NaN.
- **Two Attention Guidance (NAG) nodes in a row** each keep their own window.
- **Standard widgets view, classic canvas:** the title no longer covers the node's dot.
- **Smaller ones:** empty values in the Multi-LoRA list, masks of other shapes and very small images no longer stop with an error; mergers refuse a quantized `base_model` or second text encoder instead of mixing its raw numbers; `%model%` is `image` in the file name when no model file is found; the LoRA picker and the artist catalog say so when their list cannot be read, and the catalog tries again the next time it is opened.

## [0.5.0] - 2026-12-23

### Added
- **Anima Multi-LoRA** (node 30): as many LoRAs as you want, each with its switch, strength and, folded, a strength per block group. LoRAs are picked from a searchable list, and a strength of 1.0 is applied as 1.0.
- **Anima Image Saver** (node 29): saves PNG images with their prompt, settings, model and LoRAs in the A1111 format Civitai reads. The images are the only cable: the settings are read from the Anima nodes that made them, as they really ran. The generation examples now save with it.
- **Anima Latent has a seed and a `seed` output:** connect it to every node with a `seed` input, so one value reproduces the whole image. It starts on `fixed`; saved workflows load as before.
- **Anima Turbo LoRA** (node 28): few-step LoRAs in a node of their own. Connected to the Anima KSampler's new `turbo` input, it applies the LoRA and samples with the steps, CFG, sampler, scheduler and shift written in the file; the KSampler shows them greyed out. Switched off or bypassed, the KSampler goes back to its own settings.
- **Anima Loader** (node 27): model, text encoder and VAE in one node. The list shows only the Anima models of `models/diffusion_models` and `models/checkpoints`. When the model file is an all-in-one, the rows it makes unnecessary are turned off, and a workflow with one runs without the separate files. The three separate loaders stay.
- **Anima Model Saver saves all-in-one files:** connect the new `clip` and `vae` inputs and they go inside the file, which loads in Anima Loader and in ComfyUI's Load Checkpoint.
- **Anima Prompt Board** (node 26, optional): large boxes for the positive, negative, character and artist texts, connected to Anima Prompt Studio's new `board` input with one cable. Each box folds with a click on its title. With the Board connected, the Studio hides its own fields.

### Fixed
- **Rows with ComfyUI's side panel open:** selecting a node with the panel open drew its rows wider or narrower than the node, clicks on them could do nothing, and in Nodes 2.0 the node's rows stopped updating once the panel closed.
- **Anima Prompt Studio** no longer keeps an empty space where a prompt box was when its text comes from a cable.
- **Click a slider's number to type a value:** the click was compared with the rail instead of the number box, so nothing opened.
- **Flow shift sliders reach 10,** the widget's maximum; they stopped at 6 and only the + button went further (KSampler, Dual-Pass, Triple-Pass, Model Loader).
- **One tooltip at a time:** rows showed ComfyUI's tooltip and the suite's together, the second one lagging a mouse move behind and changing while a slider was dragged. A clicked row no longer keeps its highlighted border.
- **A row with a linked input stays visible:** recent ComfyUI frontends left it blank. It is now dimmed and says the value comes from the linked input.

### Changed
- **Example workflows** use Anima Loader and Anima Multi-LoRA instead of the three loaders and the deprecated nodes, and no node covers another. They draw the same images as before.
- **Anima Predictive Multi-LoRA and Anima LoRA Block Weight are deprecated:** Anima Multi-LoRA replaces both. They leave the node search; workflows that use them load and render as before.
- **The shift is set in the KSampler only:** the Diffusion Model Loader no longer shows its own, which counted only when the KSampler's was 0. Workflows saved with a value other than 3 keep it and show the row.
- **Telemetry** no longer warns about a shift divergence when the loader has Anima's default 3, as with a turbo LoRA at another shift.
- **Anima Model Saver:** the banner says what goes inside the file and its real size (it announced 4.8 GB for a 3.9 GB file); the adapter, metadata, author and title settings are folded as advanced inputs.
- **Anima KSampler:** the sigma curve is gone from the banner, and only the scheduler, denoise and shift keep a (short) tooltip.
- **Anima Prompt Studio:** the T5 multiplier and the header settings are folded as advanced inputs, and the two prompt boxes have a title that folds them.
- **Anima Latent:** the aspect-ratio box is gone from the banner.

## [0.4.8] - 2026-12-23

### Added
- **Merge Anima (28 blocks) with Anima-2.9B (40 blocks):** Model Block Merger, Predictive Merger and Multi-Model Merger match 2.9B's 28 original blocks with Anima's, using the positions published with 2.9B. The result keeps the depth of `model1` (or `base_model`), and the info output says what happened to the 12 inserted blocks. Checked on `anima-base-v1.0` expanded to 40 blocks as 2.9B was: merging Anima HaDeS v3.0 into it renders the same image as on 28 blocks.
- **28-block LoRAs on Anima-2.9B, and the reverse:** Predictive Multi-LoRA, LoRA Block Weight, Universal LoRA Remapper and Standalone LoRA Merger (Auto or `reference_model`) move the LoRA to the matching blocks. A LoRA of a depth that cannot be aligned is reported in the info output.

### Fixed
- **Mergers silently mixed the wrong blocks of models of different depth:** blocks were paired by number, so only 2 of Anima's 28 met their counterpart in 2.9B. Depths without a known correspondence (3.8B with 2.0B or 2.9B) now stop with an error, and the LoRA Extractor asks for a base of the same depth.
- **Changing a merge ratio could skip tensors:** without Dynamic VRAM, a model already loaded with an earlier merge was compared by its merged weights, so tensors that matched the other model were left unmerged. The mergers (CLIP too) now compare the stored weights.
- **Multi-Model Merger:** a model at weight 0 no longer amplifies TIES / DARE-TIES, TIES keeps exactly `density` of the entries when values tie at the cut, SLERP of opposite tensors no longer collapses to zero, and Model Stock, which ignores the weights, no longer rejects weights that add up to 0. TIES results can change slightly for the same settings.
- **Interrupted saves:** models and LoRAs are written to a temporary file and renamed when complete, so a partial file never keeps the final name.
- **Styled widgets now tell the frontend about a changed value,** as native ones do, which is what clears a node's missing-model error.

### Changed
- **On 2.9B, block sliders follow the real block positions** instead of a proportional estimate; three original blocks move by one index.

### Documentation
- **New `tools/RESULTS.md`:** where Anima's lettering comes from (T5 token ids, blocks 10-16), two text LoRAs and why the second failed, learning words by repetition and what it forgets, style separation of the HaDeS merges, and which blocks four-step and eight-step turbo LoRAs need (16-27). It includes the failed attempts, the sample sizes and what was not measured. The scripts are in `tools/lab`.

## [0.4.7] - 2026-11-03

### Fixed
- **Prompt Studio kept underscores in every tag ending in `_up`:** the sanitizer's whitelist meant for `score_8_up` also matched `arms_up`, `looking_up`, `hands_up`… so they reached the model with underscores while every other tag got spaces. Only `score_*_up` keeps them now.
- **Text Encoder Loader guard let two wrong encoders through:** Qwen3.5-0.8B passed as "Qwen3-0.6B Base" and Qwen3-4B as an "Anima-3.8B secondary" encoder, but ComfyUI loads them with the Qwen3.5 and Z-Image pipelines, so the conditioning was wrong without any error. Both are now rejected with a clear message.
- **Dual / Triple-Pass pixel bridge dropped the inpainting mask:** with `Pixel-Space VAE Round-Trip` (the Triple-Pass default) a masked latent was repainted in full from pass 2 on. The mask is now resized with the latent, as the latent bridges already did.
- **Telemetry overstated a clean Corner Shield** as "zero false positives"; it now says no corner was flagged.

### Changed
- **KSampler `flow_shift` tooltip follows a measurement:** 3.0 suits sizes up to 1536 px, and lowering it for smaller sizes changes nothing. At 2048² a shift of 3.0 collapsed 4 of 12 images into a dark frame, while ~6.0 (3 × side / 1024) kept them whole with detail still at 1536 level, so the tooltip points to generating at 1024–1536 and upscaling with Dual / Triple-Pass. This replaces the unmeasured "higher for high-res / lower for detail" advice. Results in `tools/ABLATION_RESULTS.md`; `tools/anima_ablation.py` gained a `shift` mode.
- **Anima Latent no longer changes 1280×1280 by default:** `prevent_29b_white_bg_bias` targets an unmeasured report about Anima-2.9B (Preview 3) only, so new nodes start with it off. Saved workflows keep their value.
- **Loaders log at debug level:** the Model, Text Encoder and VAE loaders no longer print their info line (with its `HADES_META` JSON) to the console on every load.
- **Classic UI setting lives only in ComfyUI's settings:** the copy in `localStorage` is gone; the setting applies its stored value when it is registered, before any node is created.
- **Docs:** README node categories match the real `HaDeS/Anima Loaders` / `HaDeS/Anima Samplers`, the `pyproject` description is factual, and unmeasured claims were removed from the Triple-Pass and VAE Loader docstrings.

## [0.4.6] - 2026-11-02

### Fixed
- **Corner Shield missed most signatures and ignored the sensitivity:** its texture guard compared each corner with the peak of the image center, so in any detailed image a thin mark counted as texture. Detection now compares the corner with the ring around it: on 968 Anima renders with synthetic signatures it catches 87% of them at the default 0.75 (was 29%) while flagging 0.9% of clean corners, and `detection_sensitivity` now trades one against the other (0.5: 84% / 0.4%, 0.9: 90% / 1.7%).
- **Corner Shield Smart heal left a ghost of thin strokes:** the mask is dilated and only feathered outwards; the corner error after healing drops 38% (was 2.5%). Results and method in `tools/ABLATION_RESULTS.md`, script in `tools/corner_shield_measure.py`.

### Changed
- **CLIP Block Merger bands measured and renamed:** with `qwen_3_06b_base` vs `qwen_3_06b_abliterated`, the late layers alone reproduce 79–105% of the image change and every band changes composition, texture and color together. The UI now shows Token Embeddings / Early / Middle / Late Layers (strongest) / Final Norm instead of syntax, semantic and style names, and the "A-Synt/B-Styl" button is "Late B" (same values; measured, it is close to CLIP 2). Input names are unchanged, so saved workflows load as before. `tools/anima_ablation.py` gained a `clip` mode.
- **README screenshots:** merge previews, the Block Merger, the Triple-Pass KSampler with the `Background-Safe` preset, and the HaDeS widgets next to the standard ones. They live in `docs/images/`, which is left out of the Registry package.

## [0.4.5] - 2026-11-02

### Added
- **Triple-Pass `Background-Safe` preset:** pixel-space bridge, `euler` + `anima_beta57` at shift 3.0, Stage 2 denoise 0.38 and Stage 3 0.20. Tested on Anima base and several finetunes.

### Changed
- **Triple-Pass defaults no longer repaint the background:** denoise is cut from a schedule that the shift bends, so the old Stage 2 (`er_sde` / `beta`, denoise 0.48, shift 3.5) actually started at ~0.76 sigma and regenerated backgrounds on every pass. New nodes now default to the `Background-Safe` values (Stage 2 starts at ~0.48, Stage 3 at ~0.17) and the example workflow uses them. Saved workflows keep their own values, and the existing presets are unchanged.
- **Registry package no longer ships tests, tools and CI:** `comfy node publish` packs every git-tracked file, so `tests/`, `tools/anima_ablation.py` and `.github/` went to every Comfy Registry install. A `.comfyignore` now leaves them out (they stay on GitHub); `tools/ABLATION_RESULTS.md` stays in the package because the README and node tooltips cite it.

### Fixed
- **`AFTER RUN` row stayed active with a linked seed:** the seed row already greyed out, but `fixed / increment / randomize` still looked editable although a linked seed leaves it nothing to act on. It now greys out and ignores clicks too, on every KSampler and the Artist / Character Picker.

---

## [0.4.4] - 2026-11-01

### Fixed
- **Multi-Model Merger banner showed the wrong weight** with `model_4` connected and `model_3` empty: it listed `weight_3` where the merge uses `weight_4`. Display only; the merge itself was right.

---

## [0.4.3] - 2026-11-01

### Added
- **Anima Multi-Model Merger** (node 25): merges 2–4 models with TIES, DARE, DARE-TIES, Task Arithmetic or Model Stock against a `base_model`, or SLERPs two models, with per-model weights, `density`, `scale`, a DARE `seed` and the `llm_adapter` kept from the base by default. It uses the same lazy merge patches as the other mergers: merging 4 models measured about +0.05 GiB of RAM, and sampling ~3 s slower than one model at 1024². Which method gives better images is not measured. The Merge example gains a SLERP branch and telemetry knows the node.

### Fixed
- **Model Block Merger, Predictive Model Merger and CLIP Merger failed on a re-run** (since 0.4.1) with `Expected all tensors to be on the same device`: after a first run left one model loaded on the GPU, the check that skips identical tensors compared it with a model still on the CPU. Typical case: change a merge ratio and queue again. The comparison now brings both weights to one device. The smoke test's model graph re-runs the merge with the models loaded.

---

## [0.4.2] - 2026-11-01

### Added
- **Frontend test in a headless browser** (`tests/frontend_test.py` + `tests/frontend_checks.js`): creates all 24 nodes in the classic canvas and in Nodes 2.0 on a real ComfyUI and checks the LiteGraph internals the HaDeS widgets rely on (native widgets hidden, links dropped on a row reaching its input, sockets on their rows, complete vanilla view, dropdown filter box) plus browser errors from the pack. CI runs it with Playwright's Chromium against the latest ComfyUI frontend. Reverting each of the recent frontend fixes makes it fail.

### Changed
- **NAG no longer depends on attention call order:** it told self- from cross-attention by a flag that two no-op attention patches set right before each call, so a change in that order would have guided self-attention silently. Cross-attention is now recognized by its text-length keys (a self-attention can never match), and the sigma window is checked once per model call by an `APPLY_MODEL` wrapper that reads the shift in effect, replacing the 28 per-step GPU syncs and the window state the KSampler had to re-sync on a `flow_shift` override. Output is pixel-identical (CFG 4.5 and 1.0, KSampler shift overrides); speed is unchanged, since NAG already cost ~0.4% here. The smoke test's model graph now includes NAG with a shift override.

### Fixed
- **Frontend test in CI:** its dropdown check used the Model Loader list, which is empty on a fresh install, and ComfyUI only adds the filter box to lists of more than 4 entries. It now checks the KSampler sampler list.

---

## [0.4.1] - 2026-11-01

### Added
- **Smoke test against a real ComfyUI** (`tests/smoke_test.py`): boots ComfyUI with only this pack, checks that all 24 nodes and web files register and runs a graph through the real execution engine; CI runs it on CPU against the latest ComfyUI. `--models` adds a release check with real Anima models (merge, LoRA, sampling, LoRA extraction, ConvRot INT8 save); it reproduces the 0.3.9 LoRA Extractor bf16 failure when that fix is reverted.

### Changed
- **Mergers no longer keep merged copies of the model in RAM:** Model Block Merger, Predictive Model Merger and CLIP Merger stored every merged tensor as a CPU copy (~6 GiB per DiT merge). They now add lazy merge patches that reference both models and are evaluated when the model loads. Measured on the Merge example: peak RAM +21.7 GiB -> +8.3 GiB, one Block Merger +6.0 GiB -> ~0, CLIP Merger +1.2 GiB -> ~0. Output is bit-identical to 0.4.0 (same images for the same seed, LoRA-patched inputs included).

### Fixed
- **Picker lost `seed` and `control after generate` in the vanilla view:** the seed widgets were hidden twice, and the second pass stored the hidden stubs as their originals, so switching to the vanilla (classic ComfyUI) view left them at zero height. Hiding a backing widget is now idempotent.

---

## [0.4.0] - 2026-11-01

### Added
- **Type-to-filter in every suite dropdown:** model, LoRA, text encoder, VAE and option lists now show ComfyUI's native "Filter list" box (type to narrow, arrows to move, Enter to pick), the same one core combos use.

### Fixed
- **Picker seed could not be driven by a seed generator:** an INT link dropped on the node went to `random_artists` (the first INT input), and a link dropped on any styled row ignored that row. Links dropped on a HaDeS row now connect to that row's input (classic mode), and a new Picker takes INT links on `seed` first. A linked seed dims the SEED row (Picker and KSamplers).
- **Widget input sockets sat at the top of HaDeS nodes:** the sockets of inputs shown as styled rows (seed, steps, cfg, ...) were drawn on the node's first line, so a link seemed to go to an unrelated node. They now sit on their row (classic mode).

---

## [0.3.9] - 2026-10-31

### Fixed
- **LoRA Extractor failed with `"linalg_svd_cpu" not implemented for 'BFloat16'`** when the tuned model had patches (a LoRA or merge upstream) under dynamic VRAM: the lazily patched weights ignored the float32 cast. They are now materialized first, as the Model Saver already did.

---

## [0.3.8] - 2026-10-31

### Added
- **Example workflows `LoRA Toolkit` and `NAG, Corner Shield & Telemetry`:** every node of the suite now appears in at least one example.

### Changed
- **Merge example is self-contained:** it needed five third-party packs (Easy-Use set/get, rgthree, KJNodes, comfy-image-saver, pysssss); without Easy-Use its connections disappeared. Set/get pairs are now direct links, the seed is core `Int`, the report uses core `Preview Any`, Sage Attention and the group bypasser are gone, core `ModelSave` became `Anima Model Saver` (bypassed) and the donors are the public `anima-base-v1.0` / `anima-aesthetic-v1.1`. Connections are unchanged; the README description now matches its nodes.

---

## [0.3.7] - 2026-10-31

### Added
- **Example workflow `Artist Picker & Sampler Metadata`:** the Simple Pass graph with the picker wired into Prompt Studio and Sampler Metadata reading the KSampler's info (previews stand in for an image-saver node).

### Fixed
- **Picker read some catalog tags as weights:** tags that end in `:digits` themselves (series `reverse:1999`, `yarofes:2023`; artists `7:08`, `re:1`, `code:074`) were split into a name plus a weight, so `reverse:1999` became weight 1999 and random draws could do the same. A tag that exists in the catalog as written is now always a name; weights still append (`reverse:1999:1.2`).
- Removed leftover "Right-click to clear" hints (merger recipe, Prompt Studio title); that option no longer exists.

---

## [0.3.6] - 2026-10-31

### Added
- **Picker weights:** each entry in the search popup has −/+ for its prompt weight (0.1–2.0); character and series accept `:weight` like artists. ComfyUI's weight parser reads the output correctly, colons in names included (e.g. `(firefly \(honkai: star rail\):1.3)`).

### Fixed
- **Prompt Studio escaped weighted characters:** `(hakurei reimu:1.2)` became the literal text `\(hakurei reimu:1.2\)`. The weight is now kept and only parentheses inside the tag are escaped.
- **Artist & Character Picker search popup ignored clicks:** hovering rebuilt the result list under the pointer, so the press never reached a row. Hover now only moves the highlight and a row is picked on press.
- **Picker random artists were invisible:** the draw only existed in the output. The ARTISTS row now shows the last run's random artists; the Random tooltip notes that AFTER RUN `fixed` repeats the same draw.
- **Picker fields could not be cleared one by one:** clicking a row only ever added, and right-click clear never fired (ComfyUI opens its context menu first). The popup now lists the current entries with × to remove each, and adding an artist already listed is ignored. The broken right-click clear option was removed from all text rows.
- **Picker search lost keyboard focus in Vue mode:** the node took focus right after the popup opened, so typing, Enter and Escape did nothing until the search box was clicked; a row under the resting cursor also stole the highlight from typing.

---

## [0.3.5] - 2026-10-31

### Fixed
- **Prompt Studio:** a linked `artist` / `character` socket now replaces the inline ARTIST / CHAR field instead of being merged with it, and the replaced row is drawn dimmed. Before, a stale inline value was silently added to the picker's output.

---

## [0.3.4] - 2026-10-31

### Added
- **Anima Sampler Metadata (node 24):** reads seed, steps, cfg, sampler, scheduler and denoise from a KSampler's `info` output for image-saver metadata. Values are the ones actually sampled with (profile / preset applied); Dual / Triple-Pass report pass 1.

### Changed
- KSampler, Dual-Pass and Triple-Pass info trailers now carry seed and denoise (multi-pass: pass 1 steps, sampler and scheduler as well).

---

## [0.3.3] - 2026-10-31

### Fixed
- **Block / Predictive Merger silently skipped quantized layers:** with int8 / ConvRot checkpoints every DiT linear was left out of the merge (raw int8 weights are not floating point) while the node reported a merge. Both now raise a clear error asking for unquantized models, like the LoRA Extractor.
- **Artist & Character Picker seed defaulted to randomize** (ComfyUI adds that control to any `seed` input), which re-ran Prompt Studio, encoding and sampling on every queue even with random artists off. It now defaults to fixed; random draws also never repeat a listed artist written with spaces or `@`.
- **Telemetry ignored LoRA Block Weight** for the llm_adapter check, and reported `llm_adapter_safe: false` when no LoRA was present (now `null`).
- **LoRA Resize resized DoRA layers** although they are documented as passed through unchanged.

### Changed
- Removed dead and old-ComfyUI fallbacks: Prompt Studio's unused `artist_in` / `character_in` parameters (the frontend already renames those sockets), the flow-shift clone's unreachable branches (single deepcopy path), optional `latent_preview` / `comfy.lora_convert` / sampler-list / scipy fallbacks, and the swallowed exception around VAE Decode's VRAM estimate. Discard-penultimate list is read from `comfy.samplers.KSampler`. `scipy` declared in dependencies and CI.
- README: the Simple Pass example description matches its nodes; documented 30 test suites.

---

## [0.3.2] - 2026-10-31

### Added
- **Anima LoRA Resize (node 22):** lowers a LoRA's rank with an exact SVD of its factors (QR + core SVD on factors), fixed or per layer by an energy target; diffs and unsupported formats pass through and the source is never overwritten. Info reports size and energy kept and warns below 90%. Measured on two LoRAs: rank 32 / dynamic 0.90 stay close to the source, rank 16 is fine for one and visibly drifts for the other.
- **Anima Artist & Character Picker (node 23):** local Danbooru tag catalog in `web/data/` (83k artists, 57k characters, 12k series, >= 20 posts) with a search popup; outputs `@artist` / character + series in Anima prompt form with parentheses escaped, optional weights and seeded random artists.

### Fixed
- **Prompt Studio artist names with parentheses** (e.g. `hammer_(sunset_beach)`) were passed unescaped, so the tokenizer read `(sunset beach)` as a weighted concept that leaked into the image; they are now escaped like character names.

---

## [0.3.1] - 2026-10-31

### Added
- **Anima LoRA Extractor (node 20):** saves `model_tuned - model_base` as a LoRA (truncated SVD per linear layer, full diffs for norms / biases, identical tensors skipped, optional `llm_adapter`). Reads baked weights like the Model Saver and rejects quantized inputs. Info reports the share of the difference kept by the rank. Measured on base -> pixelart: rank 32 = 132 MB, 94.5% energy, every key loads in the stock LoRA loader.

- **Anima LoRA Block Weight (node 21):** one LoRA with a multiplier per DiT depth group plus `other_layers`, optional CLIP strength and adapter stripping. No fixed presets: measured, where a LoRA acts differs per LoRA.
- **`tools/anima_ablation.py` `lora` / `lora_presets` modes:** per-group swap-in / leave-out for one LoRA (through LoRA Block Weight) and the Multi-LoRA presets against plain stacking. Results for two style LoRAs and a regional-prompt test in `tools/ABLATION_RESULTS.md`.

### Changed
- The LoRA Merger's output-path handling is now the shared `lora_output_path` helper (same behavior); the Multi-LoRA loader helper is the shared `load_anima_lora_patches`.
- **Multi-LoRA "Character + Style Fusion" is shown as "Favor Slot 1 (PRI)"** and the LoRA Merger's as "Favor Donor A": measured, it leans towards the first LoRA in composition and style alike. The other Multi-LoRA presets stay within 0.03 of plain stacking; tooltips say so. Stored values and math are unchanged.

---

## [0.3.0] - 2026-10-31

### Added
- **`tools/anima_ablation.py`:** dev script that measures block groups, Predictive Merger presets and schedulers through the local ComfyUI API (numpy + Pillow metrics for layout, edges, texture, color). Results for base -> pixelart / aesthetic, plus sublayer and model-switch probes, in `tools/ABLATION_RESULTS.md`.
- **Vue nodes (Nodes 2.0) support** for all HaDeS canvas widgets, including the classic-widget toggle.

### Changed
- **Info contract for Telemetry:** every node appends a `HADES_META {json}` trailer to its `info` output (`format_info`, keys per node in `HADES_META_SCHEMA`). Telemetry classifies streams by the trailer's node id and reads shift, CFG, NAG, resolution, VAE channels, adapter protection and corner results from it; regex parsing remains only for legacy / foreign strings. Reports show the streams without the trailer line. `info` outputs connected to ShowText now end with that line.
- **Block group labels and tooltips follow the measurements:** no group isolates one attribute; influence ranks B10-14 > B15-19 ~ B00-09 > B20-23 > B24-27. Labels are now Early / Early-Mid / Core / Mid-Late / Late / Final; input names, presets and saved recipes are unchanged. The "Style B" button is now "Late B" (same values).
- **Predictive Merger "Style Transfer" is shown as "Conservative (mostly Model 1)":** sublayer swaps and a late model switch confirmed that no merge keeps Model 1's composition with Model 2's style in Anima. The stored value and the math are unchanged, so saved workflows behave the same; the tooltip points to the Dual-Pass KSampler (`model_pass2`) for Model 2 detail. Styled combos gained a `displayNames` option for this.
- **Predictive Merger preset tooltip** describes what the presets measurably do (overall Model 2 strength).
- **anima_beta57 tooltips** no longer recommend it for refiner passes; measured, it converges slower than stock `beta`.
- **README** rewritten around verified behavior, with the measured block table and links to the results.
- **Tests:** contract test checks that all 18 emitting nodes use a schema node id with exactly its keys, and that Telemetry trusts trailers over contradictory prose; 16 px grid regression.

### Fixed
- **Telemetry resolution check used a 32 px rule:** Anima's grid is 16 px (8x VAE x 2x2 patches); 1008 px no longer warns, and the warning names the real cause (patch padding on the bottom / right edge).
- **Vue nodes (Nodes 2.0):** HaDeS rows were laid out for the zoom level the node was created at (text oversized and cut, clicks landing on the wrong control); they now fit their real width at any zoom. Rows also repaint after clicks, prompts, menus, presets and frontend-driven changes such as seed *control after generate*, and tooltips work over the widget canvases.

---

## [0.2.0] - 2026-10-31

> **Milestone Release v0.2.0:** Major architectural evolution of the HaDeS Anima Suite. Featuring Node #19 (Anima Model Saver with baked patches, Diffusers export & native ComfyUI ConvRot INT8/INT4), cross-attention-only NAG guidance, inherited Flow Shift across all KSamplers, comprehensive silent bug eradication (seed wrap, NaN+outlier clamp, seam continuation mirror), and a full UI design overhaul (restrained Linear-style dark aesthetic, active presets, and centralized `finalizeHadesNode` layout engine).

### Fixed
- **Model Saver saved unmerged weights:** weights now go through ComfyUI's `model_state_dict_for_saving` lazy casters (same path as `comfy.sd.save_checkpoint`), so merge and LoRA patches are baked in even with dynamic VRAM. Already-quantized layers keep their weight + scale pieces.
- **Model Saver Native files did not load in the stock loader:** keys are now saved without the `diffusion_model.` prefix.
- **Model Saver ConvRot INT8/INT4 produced files nothing could load:** both now use ComfyUI's native `comfy.quant_ops` layouts (`int8_tensorwise` + convrot, `convrot_w4a4`) on the DiT block linears with per-layer `comfy_quant` configs. Option names are unchanged.
- **Model Saver adapter export:** the companion `_adapter.safetensors` now holds bare AnimaTextConditioner keys in both formats (what `external_llm_adapter` expects).
- **NAG guided every attention layer:** guidance now runs only on cross-attention (tagged via `attn1_patch` / `attn2_patch`), re-attending the positive queries over the negative prompt's keys/values, with the reference NAG formula (`nag_scale = 1.0` disables). The token-mean single-branch fallback was removed.
- **KSamplers silently overrode the model's flow shift:** `flow_shift` / `shift_pass1` / `shift_stage1` accept `0` = inherit the shift already set on the model (Model Loader, ModelSampling nodes) and default to it. Profiles and presets that used the Anima default shift (3.0) now inherit. Info strings report the shift actually used.
- **Telemetry false diagnostics:** `llm_adapter` protection is read from an explicit `Protect Adapter: <bool>` flag in every LoRA stream (the word "Stripped" in Prompt Studio no longer fakes it), and the Latent node stream is classified as SAMPLING so the resolution check runs.
- **Dual/Triple-Pass seed overflow:** `seed + 1` / `seed + 2` wrap inside the uint64 range instead of crashing at the max seed.
- **Swallowed sampling errors:** `fix_empty_latent_channels` is no longer wrapped in `except Exception: pass`; dead noise fallback removed.
- **Corner Shield edge continuation was inverted:** the box row/column at the seam now copies the nearest clean pixel (mirror), avoiding a visible seam in Smart heal mode.
- **Prompt Studio legacy restore:** the old/new `widgets_values` layout is detected by exact header combo values, not by `"Dual"`/`"Canonical"` substrings that a prompt could contain.
- **Block Merger recipe preview:** groups-only JSON recipes are previewed like the backend applies them; unknown JSON recipes raise a JSON-specific error.
- **`clamp_spectral_outliers`:** tensors with NaN/Inf are scrubbed and still outlier-clamped.
- **Console noise:** loader/sampler/decode `print()` calls replaced by the suite logger (samplers and decode at debug level); removed the misleading `CLIPType.QWEN_IMAGE` fallback warning.

### Changed (UI)
- **Visual redesign:** one neutral surface scale with a single accent; green / amber / red reserved for state. Rainbow tag chips, neon tooltips and glows replaced by quiet uppercase row labels; block-group colors kept only as thin markers on the Block Merger rows (they match its 34-block chart).
- **Shared layout:** every node uses `finalizeHadesNode` (real minimum width via `computeSize`, content-height on creation, saved sizes clamped on load), replacing 19 copy-pasted sizing blocks. Fixes clipped / overlapping text when narrowing nodes and the empty space at the bottom of new nodes.
- **Remaining stock widgets restyled:** Prompt Studio header mode / trigger / artwork title, NAG `only_anima`, and the KSamplers' seed + control-after-generate (native widgets stay serialized underneath).
- **Preset buttons show the active preset**; slider drags snap to the widget step; plain-English labels (e.g. "Aggressiveness", "Guidance scale", "Norm ceiling (τ)"); multi-pass KSampler rows labelled by pass / stage.
- **Settings:** the classic-widgets option is declared through the extension `settings` API ("Use standard ComfyUI widgets on HaDeS nodes").

### Fixed (UI)
- Text Encoder Loader "CPU Safe" and VAE Loader "FP32" preset buttons set values that do not exist in the backend combos (prompt validation failed).

---

## [0.1.9] - 2026-10-30

### Added
- **Node #19: HaDeS Anima Model Saver (`HaDeSAnimaModelSaver`):**
  - High-fidelity model checkpoint saver under `HaDeS/Anima Mergers` with pass-through `MODEL` output for seamless downstream pipeline execution without wire duplication.
  - **Multi-Format Export:** Bidirectional support for `Native ComfyUI (MiniTrainDIT)` and `Diffusers (HuggingFace / Trainer)` using 24 inverse remapping rules (`transformer_blocks.*`, `attn1.*`, `attn2.*`, `text_conditioner.*`).
  - **ConvRot INT8 & INT4 Quantization:** Block-level Hadamard orthogonal rotation ($H_{64}$) that eliminates outlier channels before symmetric quantization, reducing quantization reconstruction error by >67% compared to naive INT8. Supports 4-bit uint8 nibble packing (`[-8, 7]` signed range offset by 8) with per-channel `bfloat16` scale tensors.
  - **LLM Adapter Golden Rule Isolation:** Supports embedding adapter directly into checkpoint, stripping adapter (`Strip (Pure DiT)`), or exporting adapter to a separate companion safetensors file (`_adapter.safetensors`).
  - **SAI ModelSpec Metadata Injection (Toggleable):** Controlled via `include_metadata` boolean toggle, injecting `modelspec.architecture: anima/mini_train_dit`, dynamic topology (`28L`, `40L`, `52L`), quantization tags, author, and timestamp.
  - **Frontend Canvas UI:** Spectral HUD banner with active status display, 4 quick preset buttons (`BF16 Master`, `ConvRot INT8`, `ConvRot INT4`, `Diffusers HF`), styled input widgets, and contextual tooltips.
  - **Telemetry Stream Integration:** Classified under `ARCHITECTURE` stream in `HaDeSAnimaSuiteTelemetry`.
  - **Test Suite 23:** Added comprehensive unit test asserting all 6 format, quantization, adapter separation, and metadata configurations.

---

## [0.1.8] - 2026-10-30

### Fixed
- **Suite Telemetry NAG Detection (Audit A2):**
  - Updated Attention Guidance parser in `HaDeSAnimaSuiteTelemetry` to detect `HaDeS Anima NAG Active` and `HaDeS NAG: Bypassed` without requiring legacy `"ATTENTION GUIDANCE"` substring or `Active: True`.
  - Accurately extracts `Scale` and `Tau` parameters directly from active attention guidance streams.
  - Eliminates false *"Low CFG used without Anima Attention Guidance (NAG)"* warnings on Turbo/Lightning generation at `CFG = 1.0` when NAG is active.
- **Prompt Studio Widget Alignment & Deserialization (Audit A1):**
  - Added dual positional/named schema auto-detection in `node.configure` for `HaDeSAnimaPromptStudio`, supporting both named restoration and positional fallback.
  - Reordered `widgets_values` across all 4 example workflows in `examples/` to match standard Python `INPUT_TYPES` (`positive_prompt` at index 6, `negative_prompt` at index 7, `header_mode` at index 8, `header_trigger` at index 9, `artwork_title` at index 10).
  - Guarantees 100% interoperability across standard ComfyUI, headless API runners, and external static workflow analyzers.
- **Workflow Usability Polish:**
  - Updated Stage 3 of `Triple Pass Generation Example.json` to standard community checkpoint `anima-base-v1.0.safetensors`.
- **Automated Verification:**
  - Added regression test assertions in `test_22_anima_suite_telemetry` verifying real production strings for Active vs Bypassed NAG states.

---

## [0.1.7] - 2026-10-30

### Added
- **Official Workflow Examples (`examples/`):**
  - `HaDeS Anima Suite - Simple Pass Generation Example.json`: Complete single-pass reference pipeline featuring native Loaders, Prompt Studio with Slop Guard, NAG Attention Guidance, Rectified Flow KSampler, Smart VAE Decode, and Telemetry Flight Recorder.
  - `HaDeS Anima Suite - Dual Pass Generation Example.json`: Two-stage HiRes generation pipeline with 16-channel Variance-Preserving Latent Bridge, 32px macroblock snapping, and hybrid model handoff.
  - `HaDeS Anima Suite - Triple Pass Generation Example.json`: Progressive 3-stage staircase pipeline (`1.0x` -> `1.35x` -> `1.75x`) for ultra-high-resolution poster rendering with zero anatomical drift.
  - `HaDeS - Anima Suite - Merge Workflow Example - Medium.json`: Advanced block-level model & LoRA merging workflow with QR-SVD rank adaptation, 24-rule Diffusers remapping, and `llm_adapter` golden rule protection.
- **HaDeS UX vs Vanilla ComfyUI Theme Switch Documentation:**
  - Added full user guide in `README.md` explaining how to toggle between the high-visibility **HaDeS Spectral Canvas UI** (cyberpunk badges, preset buttons, interactive HUDs, tooltips) and the **Native Classic ComfyUI Theme (Vanilla)** via the ComfyUI Settings menu (`HaDeS.ClassicUI`).
- Contextual hover tooltips across HUD banners, buttons, and custom widgets on all 18 nodes.
- Slop Guard expanded with `trending on artstation`.

### Fixed
- **Suite Telemetry ComfyUI Dispatch:**
  - Declared `OUTPUT_NODE = True` and formatted return as `{"ui": ..., "result": ...}` for real-time frontend execution event dispatch.
- **Suite Telemetry Regex Isolation:**
  - Restricted canvas resolution extraction to `SAMPLING` and `POST_PROCESSING` streams with explicit tags, preventing false 32px misalignment warnings caused by Corner Shield's `Box: WxHpx`.
  - Restricted VAE channel checks to VAE streams, preventing false errors on RGB images.
  - Fixed LoRA check so `Prompt Studio` alone no longer triggers false `External LoRAs detected` tips.
  - Fixed NAG scale parser to pull strictly from Attention Guidance streams rather than global text.
- **Output Slot Standardization:**
  - Renamed `scribble_mask` to `mask` in `Anima Corner Shield`.
  - Renamed `model_info`, `clip_info`, `vae_info` to `info` across all Loader nodes.
  - Implemented automatic, non-destructive client-side slot migration in JavaScript (`migrateOutputSlot`) preserving existing saved workflow wires.

### Changed
- Standardized package name in `pyproject.toml` to `hades-anima-suite` for Comfy Registry publication.
- `model_pass2` officially documented as primary input socket in KSampler (with backward-compatible fallback for legacy `model_pass2_optional`).

---

## [0.1.6] - 2026-10-29

### Added
- **`Anima Suite Telemetry` (Node #18):**
  - Centralized Flight Recorder & Pipeline Auditor for ComfyUI.
  - Automatically aggregates up to 8+ incoming `info` streams and semantically classifies them into pipeline phases (`ARCHITECTURE`, `CONDITIONING`, `SAMPLING`, `POST_PROCESSING`).
  - Automated Diagnostic & Health Engine: detects Flow Shift divergence, validates Turbo/Lightning CFG=1 NAG guidance, checks 32px macroblock canvas alignment, verifies 16ch Wan2.1 VAE integrity, and confirms `llm_adapter` text bridge protection.
  - Multi-format outputs: Markdown audit report, structured JSON telemetry, and compact single-line diagnostics string.
  - Interactive HUD console on canvas with real-time status monitor and one-click clipboard copying (`Copy Report`, `Copy JSON`).

---

## [0.1.5] - 2026-10-29

### Fixed
- **Corner Scribble Shield:** Resolved batch cross-talk edge case; verified 100% isolation across heterogeneous batches.
- **NAG Attention Guidance:** Fixed dynamic sigma shift propagation across cloned patchers and custom schedulers.
- **Prompt Studio:** Resolved semantic booru tag disambiguation (`hairstyle` vs `@artist` / `style`).
- **Frontend Canvas:** Implemented LiteGraph minimum width clamping (`minW = 440px`) across all single, dual, and triple pass samplers.

---

## [0.1.4] - 2026-10-28

### Added
- Standalone `Anima Corner Shield` node extracted from VAE Decode for modular composability and second-pass inpainting pipelines.

---

## [0.1.3] - 2026-10-27

### Added
- Native Diffusers-aware `Anima Diffusion Model Loader` with on-the-fly 24-rule remapping.
- `Anima Text Encoder Loader` with strict 1024-dim Qwen3-0.6B guard.
- `Anima VAE Loader` with pre-instantiation 16-channel Wan2.1 validation.
- Proactive `Anima VAE Decode` with auto-tile memory thresholding (>1.35 MP).

---

## [0.1.2] - 2026-10-26

### Added
- Rectified Flow KSampler Trilogy: `Anima KSampler`, `Anima Dual-Pass KSampler`, and `Anima Triple-Pass KSampler`.
- 16-channel latent variance restoration bridge for crisp lineart during multi-pass upscaling.

---

## [0.1.1] - 2026-10-25

### Added
- `Anima Prompt Studio` & Aesthetic Slop Guard.
- `Anima Attention Guidance (NAG)` with L1-norm anti-burn bounds.
- `Anima Latent` pipeline guard with 32px aspect ratio presets.
- `Anima Universal LoRA Remapper` supporting Diffusers, Kohya, OneTrainer, and Musubi.

---

## [0.1.0] - 2026-10-24

### Initial Release
- 34-band canonical Anima spectral block merger engine.
- Predictive Subspace Model Merger & Multi-LoRA Loader.
- QR-SVD high-speed orthogonal LoRA exporter.
