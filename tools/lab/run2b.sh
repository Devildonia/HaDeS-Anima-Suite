# set LAB_DIR to the output folder (and PY to ComfyUI's python) first
export PYTHONIOENCODING=utf-8; PY=${PY:-python}; V=$LAB_DIR/v2/texto_v2b
$PY v2b_train.py 1500 2 1e-4 texto_v2b mid 4 > $LAB_DIR/v2/train_b.log 2>&1
$PY v2_eval.py dev v2b_1000=${V}_1000.safetensors@1.0 v2b_1500=${V}_1500.safetensors@1.0 v2b_1500x06=${V}_1500.safetensors@0.6 > $LAB_DIR/v2/dev_b.log 2>&1
grep -hE "CHK|Error:" $LAB_DIR/v2/train_b.log $LAB_DIR/v2/dev_b.log | grep -v ON_DET
