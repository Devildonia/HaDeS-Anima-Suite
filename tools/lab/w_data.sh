# set LAB_DIR to the output folder (and PY to ComfyUI's python) first
export PYTHONIOENCODING=utf-8 LAB_O=$LAB_DIR/w12; PY=${PY:-python}
$PY w_gen.py > $LAB_DIR/w12/gen.log 2>&1; $PY v2_fix.py 216 run 0.7,.15,14 0.7,.35,30 > $LAB_DIR/w12/fix.log 2>&1; $PY v2_check.py > $LAB_DIR/w12/check.log 2>&1
grep -hE "CHK|Error:" $LAB_DIR/w12/*.log | grep -vE "ON_DET|s each"
