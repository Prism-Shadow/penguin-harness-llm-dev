#!/usr/bin/env bash
# Step 5: score a trained run's checkpoints and evaluate it. Keeps the half-epoch checkpoint with the
# best validation AUC (score.py select), scores validation and the test set by the expected value of
# the config's target, then tunes the threshold on validation within 1 point of always hy4 and reads
# the test set once. Prints one JSON line, the rerun beside the committed numbers for the same test
# set, and writes <work>/report.json (the policies are in <work>/metrics/).
#   [TEST_SET=router_test_50] scripts/04_evaluate.sh <config.yaml> <output_dir> [work dir]
# TEST_SET is router_test (the 300 test questions, the default) or router_test_50 (the 50-question
# smoke set of the lab manual's command-line route); only that set is scored. The default work dir
# is work/<config name>, or work/<config name>.<TEST_SET> for a subset.
# <output_dir> is the LlamaFactory output_dir the config trained into (for the Agent route, the
# workbench's <runsRoot>/<run>); it is mounted where the config expects its checkpoints. The kept
# checkpoint becomes the run's model in <output_dir>; the other half-epoch checkpoints are removed.
source "$(dirname "$0")/_lib.sh"
CFG="$(readlink -f "${1:?usage: 04_evaluate.sh <config.yaml> <output_dir> [work dir]}")"
OUT="$(cd "${2:?output_dir}" && pwd)"
NAME="$(basename "$CFG" .yaml)"
WORK="${3:-$(work_dir "$NAME")}"
backend=docker
if use_npu; then
  backend=npu
  # prepare can recreate WORK. Hold a sibling lock through collect and report as well.
  lock="$(readlink -m "$WORK").lock"
  mkdir -p "$(dirname "$lock")"
  exec 9>"$lock"
  flock -x 9
fi
if [ ! -d "$WORK/run" ]; then rl repro prepare --project "$PROJECT" --config "$CFG" --work "$WORK" --test-set "$TEST_SET" >/dev/null; fi
# The checkpoints are mounted over this directory; made here, it is ours, not root's (Docker would make it).
mkdir -p "$WORK/run/checkpoints/$NAME"
if [ "$backend" = npu ]; then
  in_npu_evaluate "$WORK/run" "$WORK/job" "$OUT" "$NAME"
else
  in_image "$WORK/run" "$WORK/job" \
    "python /work/job/score.py select --config /work/job/select.json && python /work/job/score.py predict --config /work/job/score.json" \
    -v "$OUT:/work/run/checkpoints/$NAME"
fi
rl repro collect --project "$PROJECT" --config "$CFG" --work "$WORK" --test-set "$TEST_SET" >/dev/null
rl repro report --project "$PROJECT" --config "$CFG" --work "$WORK" --checkpoint "$OUT" --test-set "$TEST_SET" | tail -n 1
