# Scripts behind `tools/RESULTS.md`

The scripts as they were run, with local paths removed. Terse (only reformatted since) and not nodes: read them before running them. They were run on Windows
with one RTX 5090 and assume CUDA. Ports to other hardware are welcome; please publish your numbers.

- `COMFYUI_DIR`: ComfyUI folder (default: found from this folder). Run with ComfyUI's Python.
- `LAB_DIR`: output folder (default `tools/lab/out`). `LAB_O` and `LAB_M` choose the run folder and the model in `v2_*` and `w_*`.
- Models are looked up by name in ComfyUI's model folders. "HaDeS v3.0" is not published: set `LAB_M=anima-base-v1.0` where a script allows it.
  `w_gen.py` and `sw.py` name it directly.
- `artist_tags.json` (not included): `{"test": [5 artist tags], "train": [12 artist tags]}`, each like `"@name"`.
- Free the GPU first: they load the models in their own process.

| Section of RESULTS.md | Scripts |
|---|---|
| Swapping one text path | `sw.py` |
| 9B text encoder, all-in-one file | `nb_fit.py`, `nb_img.py`, `nb_aio.py`, `ab_gen.py`, `ab_judge.py`, `hd_run.py`, `hd_run2.py` |
| A 9B that writes the prompt | data only: `nine_exam.json`, `nine_languages.json`, `nine_images.json` |
| First text LoRA | `mvp_data.py`, `mvp_train.py`, `mvp_eval.py` |
| Second text LoRA | `v2_gen.py`, `v2_fix.py`, `v2_check.py`, `v2_train.py` (unstable), `v2b_train.py` (stable), `v2_eval.py`, `v2_vocab.py`, `v2_vocab_texts.py`, `v2_curve.py`; `run2b.sh` |
| Learning words, forgetting | `w_words.py`, `w_data.sh`, `w_run.sh`, then `w_forget.py 1000` |
| Style separation | `sty_models.py` |
| Turbo LoRAs | `turbo_map.py <base>`, `turbo_ablation.py`, `turbo_ablation_official.py`, `turbo_cos.py`; the LoRAs go in `LAB_DIR/turbos` |
| Aesthetic v1.1 | `model_diff.py <base> <model> [third model]` |

The script that skips one block at a time was not kept.
