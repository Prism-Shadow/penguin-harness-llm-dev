#!/usr/bin/env bash
# L2, step 2: ask the two tiers (configs/data/answer.yaml) and record every answer, its usage and
# cost. This is the only paid step: about CNY 80 for 1,500 questions (TOKENDANCE_KEY_FILE needed).
#   scripts/01_answer.sh <run dir>
#   DRY_RUN=1 scripts/01_answer.sh <run dir>   the calls and their cost estimate; reads no key, sends nothing
source "$(dirname "$0")/_lib.sh"
RUN="${1:?usage: 01_answer.sh <run dir>}"
ARGS="$(rl config-args "$PROJECT/configs/data/answer.yaml")"
if [ -n "${DRY_RUN:-}" ]; then
  eval rl answer --run "\"$RUN\"" "$ARGS" --dry-run --price-reference "\"$PROJECT/data/answers.jsonl\""
  exit 0
fi
eval rl answer --run "\"$RUN\"" "$ARGS"
