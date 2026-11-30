# Source this file from the project root to activate TensorFlow's CUDA libraries.
_TF_GPU_VENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.venv_tf312"
_TF_GPU_SITE="$_TF_GPU_VENV/lib/python3.12/site-packages"
_TF_GPU_LIBS="$(find "$_TF_GPU_SITE/nvidia" -type f -path '*/lib/*.so*' -printf '%h\n' 2>/dev/null | sort -u | paste -sd: -)"
export LD_LIBRARY_PATH="${_TF_GPU_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source "$_TF_GPU_VENV/bin/activate"
unset _TF_GPU_VENV _TF_GPU_SITE _TF_GPU_LIBS
