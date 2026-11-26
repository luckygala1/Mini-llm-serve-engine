set -euo pipefail
src=$(ls -dt /workspace/gemv01-fixed-* | head -1)
cd "$src"
source /workspace/venvs/qwen38-quant/bin/activate
nvidia-smi
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$1"
nvcc -O3 -arch=sm_120 --shared -Xcompiler=-fPIC -Xptxas=-v paired.cu -o paired.so
PYTHONPATH="$src/src" python measure.py "$PWD/paired.so" > result.json
cat result.json
