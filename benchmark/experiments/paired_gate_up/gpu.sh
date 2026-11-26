set -euo pipefail
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
src=$(git -C "$script_dir" rev-parse --show-toplevel)
out=${1:?supply a new output directory}
mkdir "$out"
source /workspace/venvs/qwen38-quant/bin/activate
nvidia-smi
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$out"
nvcc -O3 -arch=sm_120 --shared -Xcompiler=-fPIC -Xptxas=-v "$script_dir/paired.cu" -o paired.so
PYTHONPATH="$src/src" python "$script_dir/measure.py" "$PWD/paired.so" > result.json
cat result.json
