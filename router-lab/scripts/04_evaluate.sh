#!/usr/bin/env bash
# Step 5: score a trained run's checkpoints and evaluate it. Keeps the half-epoch checkpoint with the
# best validation AUC (score.py select), scores validation and test by the expected value of the
# config's target, then tunes the threshold on validation within 1 point of always hy4 and reads
# test once. Prints the savings table and writes <work>/report.json.
#   scripts/04_evaluate.sh <config.yaml> <output_dir> [work dir]
# <output_dir> is the LlamaFactory output_dir the config trained into (for the Agent route, the
# workbench's <runsRoot>/<run>); it is mounted where the config expects its checkpoints. The kept
# checkpoint becomes the run's model in <output_dir>; the other half-epoch checkpoints are removed.
source "$(dirname "$0")/_lib.sh"
CFG="$(readlink -f "${1:?usage: 04_evaluate.sh <config.yaml> <output_dir> [work dir]}")"
OUT="$(cd "${2:?output_dir}" && pwd)"
NAME="$(basename "$CFG" .yaml)"
WORK="${3:-$PROJECT/work/$NAME}"
if [ ! -d "$WORK/run" ]; then rl repro prepare --project "$PROJECT" --config "$CFG" --work "$WORK" >/dev/null; fi
# The checkpoints are mounted over this directory; made here, it is ours, not root's (Docker would make it).
mkdir -p "$WORK/run/checkpoints/$NAME"
in_image "$WORK/run" "$WORK/job" \
  "python /work/job/score.py select --config /work/job/select.json && python /work/job/score.py predict --config /work/job/score.json" \
  -v "$OUT:/work/run/checkpoints/$NAME"
rl repro collect --project "$PROJECT" --config "$CFG" --work "$WORK" >/dev/null
rl repro report --project "$PROJECT" --config "$CFG" --work "$WORK" --checkpoint "$OUT" | tail -n 1
