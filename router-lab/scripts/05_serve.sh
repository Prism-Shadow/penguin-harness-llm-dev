#!/usr/bin/env bash
# Step 6: serve a trained router: the scorer (score.py serve) in the image on port 18601, and the
# routing gateway (router-lab serve, configs/serve/default.yaml) on 18600 in front of it. Every
# answer is a paid API call (TOKENDANCE_KEY_FILE needed).
#   scripts/05_serve.sh <config.yaml> <output_dir> <threshold>   DRY_RUN=1 prints the commands only
source "$(dirname "$0")/_lib.sh"
CFG="$(readlink -f "${1:?usage: 05_serve.sh <config.yaml> <output_dir> <threshold>}")"; OUT="${2:?output_dir}"; THRESHOLD="${3:?threshold}"
NAME="$(basename "$CFG" .yaml)"; WORK="$PROJECT/work/serve-$NAME"
ARGS="$(rl config-args "$PROJECT/configs/serve/default.yaml")"
if [ -n "${DRY_RUN:-}" ]; then
  echo "score.py serve (image $IMAGE, GPU $GPU, port 18601) for $OUT"
  echo "router-lab serve $ARGS --threshold $THRESHOLD"
  exit 0
fi
rl repro prepare --project "$PROJECT" --config "$CFG" --work "$WORK" >/dev/null
mkdir -p "$WORK/run/checkpoints/$NAME"
python3 - "$WORK/job/score.json" <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c.pop("predict", None); c["port"] = 8000
json.dump(c, open(p, "w"), indent=2)
PY
in_image "$WORK/run" "$WORK/job" "python /work/job/score.py serve --config /work/job/score.json" \
  -d --name "router-lab-serve-$NAME" -p 127.0.0.1:18601:8000 -v "$(cd "$OUT" && pwd):/work/run/checkpoints/$NAME"
eval rl serve "$ARGS" --threshold "$THRESHOLD"
