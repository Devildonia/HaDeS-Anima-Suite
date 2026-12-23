# set LAB_DIR to the output folder (and PY to ComfyUI's python) first
export PYTHONIOENCODING=utf-8 LAB_O=$LAB_DIR/w12 LAB_M=anima-base-v1.0; PY=${PY:-python}
$PY w_train.py 1000 2 1e-4 w12 mid 4 > $LAB_DIR/w12/train.log 2>&1; $PY w_eval.py 200,500,1000 > $LAB_DIR/w12/eval.log 2>&1
grep -hE "CHK|Error:" $LAB_DIR/w12/train.log $LAB_DIR/w12/eval.log | grep -vE "ON_DET|rendered"
