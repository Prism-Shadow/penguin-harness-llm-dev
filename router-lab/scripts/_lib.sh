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
  if command -v docker >/dev/null 2>&1 && docker image inspect "$IMAGE" >/dev/null 2>&1; then
    local env=(-e USER=lf -e LOGNAME=lf -e HOME=/tmp -e MPLCONFIGDIR=/tmp -e DISABLE_VERSION_CHECK=1
               -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/hf)
    [ -n "${HF_ENDPOINT:-}" ] && env+=(-e "HF_ENDPOINT=$HF_ENDPOINT")
    [ -n "${HF_HUB_OFFLINE:-}" ] && env+=(-e "HF_HUB_OFFLINE=$HF_HUB_OFFLINE" -e "TRANSFORMERS_OFFLINE=$HF_HUB_OFFLINE")
    [ -n "${HTTPS_PROXY:-}" ] && env+=(-e "HTTPS_PROXY=$HTTPS_PROXY" -e "HTTP_PROXY=${HTTP_PROXY:-$HTTPS_PROXY}")
    docker run --rm --gpus "device=$GPU" --ipc=host --user "$(id -u):$(id -g)" "${env[@]}" \
      -v "$HF_HOME:/hf" -v "$run:/work/run" -v "$job:/work/job" "$@" \
      --entrypoint /bin/sh "$IMAGE" -c "$cmd"
    return
  fi
  local detach=0 port="" v_src="" v_dst=""
  while [ $# -gt 0 ]; do
    case "$1" in
      -d) detach=1; shift ;;
      --name) shift 2 ;;
      -p) port="${2%:*}"; port="${port##*:}"; shift 2 ;;
      -v) v_src="${2%%:*}"; v_dst="${2#*:}"; shift 2 ;;
      *) shift ;;
    esac
  done
  python3 - "$job" "$run" "$v_src" "$v_dst" "$port" <<'PY'
import pathlib, sys
job, run, v_src, v_dst, port = sys.argv[1:6]
jp = pathlib.Path(job)
for name in ("train.yaml", "select.json", "score.json"):
    p = jp / name
    if not p.exists():
        continue
    t = p.read_text(encoding="utf-8")
    if v_src and v_dst:
        t = t.replace(v_dst, v_src)
    t = t.replace("/work/run", run).replace("/work/job", job)
    if name == "score.json" and port:
        t = t.replace('"port": 8000', f'"port": {port}')
    (jp / f".local_{name}").write_text(t, encoding="utf-8")
PY
  cmd="${cmd//\/work\/job\/train.yaml/$job/.local_train.yaml}"
  cmd="${cmd//\/work\/job\/select.json/$job/.local_select.json}"
  cmd="${cmd//\/work\/job\/score.json/$job/.local_score.json}"
  cmd="${cmd//\/work\/job/$job}"
  cmd="${cmd//\/work\/run/$run}"
  local lf_bin; lf_bin="$(command -v llamafactory-cli 2>/dev/null || true)"
  [ -n "$lf_bin" ] && export PATH="$(dirname "$lf_bin"):$PATH"
  export DISABLE_VERSION_CHECK=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME="$HF_HOME" CUDA_VISIBLE_DEVICES="$GPU"
  [ -e "/dev/davinci$GPU" ] && export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$GPU}"
  if [ "$detach" = 1 ]; then
    nohup /bin/sh -c "$cmd" >"$job/serve.log" 2>&1 &
  else
    /bin/sh -c "$cmd"
  fi
}
