# Shared by the scripts: the project directory, the pipeline, and the LlamaFactory image.
#   GPU=0                         the GPU a container uses
#   IMAGE=llamafactory:router-lab built from docker/Dockerfile
#   HF_HOME=~/.cache/huggingface  where LlamaFactory's own download keeps Qwen/Qwen3.5-0.8B
#   HF_ENDPOINT, HTTPS_PROXY      passed to the container when set (a mirror, a proxy)
#   HF_HUB_OFFLINE=1              use the cached model only (no network from the container)
#   TEST_SET=router_test          the test set to score and evaluate: router_test (300 questions) or
#                                 router_test_50 (the 50-question smoke set; see subset_test.sh)
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU="${GPU:-0}"
IMAGE="${IMAGE:-llamafactory:router-lab}"
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
TEST_SET="${TEST_SET:-router_test}"

# The pipeline CLI, from the project's own locked environment.
rl() { uv run --project "$PROJECT" --frozen router-lab "$@"; }

# A config's default work directory: work/<name>, or work/<name>.<test set> for a subset, so the
# two never share a prepared job.
work_dir() { # <config name>
  if [ "$TEST_SET" = router_test ]; then echo "$PROJECT/work/$1"; else echo "$PROJECT/work/$1.$TEST_SET"; fi
}

# A command in the LlamaFactory image, as this user, with the run at /work/run and the job at
# /work/job, and the Hugging Face cache at /hf.
in_image() { # <run dir> <job dir> <command> [extra docker args...]
  local run="$1" job="$2" cmd="$3"; shift 3
  mkdir -p "$HF_HOME"
  local env=(-e USER=lf -e LOGNAME=lf -e HOME=/tmp -e MPLCONFIGDIR=/tmp -e DISABLE_VERSION_CHECK=1
             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/hf)
  [ -n "${HF_ENDPOINT:-}" ] && env+=(-e "HF_ENDPOINT=$HF_ENDPOINT")
  [ -n "${HF_HUB_OFFLINE:-}" ] && env+=(-e "HF_HUB_OFFLINE=$HF_HUB_OFFLINE" -e "TRANSFORMERS_OFFLINE=$HF_HUB_OFFLINE")
  [ -n "${HTTPS_PROXY:-}" ] && env+=(-e "HTTPS_PROXY=$HTTPS_PROXY" -e "HTTP_PROXY=${HTTP_PROXY:-$HTTPS_PROXY}")
  docker run --rm --gpus "device=$GPU" --ipc=host --user "$(id -u):$(id -g)" "${env[@]}" \
    -v "$HF_HOME:/hf" -v "$run:/work/run" -v "$job:/work/job" "$@" \
    --entrypoint /bin/sh "$IMAGE" -c "$cmd"
}

# NVIDIA has priority on mixed hosts, as in the workbench.
use_npu() {
  local nvidia
  command -v npu-smi >/dev/null || return 1
  nvidia="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)"
  if grep -Eq '^[[:space:]]*[0-9]+[[:space:]]*$' <<< "$nvidia"; then return 1; fi
  npu-smi info -m 2>/dev/null | python3 "$PROJECT/tools/npu_eval.py" --detect
}

in_npu_evaluate() { # <run dir> <job dir> <output dir> <config name>
  local cli python interpreter arg
  cli="$(command -v llamafactory-cli)" || { echo "Ascend evaluation requires local llamafactory-cli" >&2; return 1; }
  cli="$(readlink -f "$cli")"
  read -r interpreter arg _ < "$cli"
  interpreter="${interpreter#\#!}"
  # pip entry points name their interpreter; shell launchers typically live in the venv's bin.
  if [[ "$interpreter" = /* && "${interpreter##*/}" =~ ^python[0-9.]*$ ]]; then
    python="$interpreter"
  elif [[ "${interpreter##*/}" = env && "$arg" =~ ^python[0-9.]*$ ]]; then
    python="$(command -v "$arg")"
  else
    python="$(dirname "$cli")/python"
    [ -x "$python" ] || python="$(dirname "$cli")/python3"
  fi
  [ -x "$python" ] || { echo "Cannot find the Python interpreter for $cli" >&2; return 1; }
  HF_HOME="$HF_HOME" "$python" "$PROJECT/tools/npu_eval.py" "$1" "$2" "$3" "$4" "$GPU"
}
