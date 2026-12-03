#!/usr/bin/env bash
# L2, step 3: labels, splits, the LlamaFactory files, outcomes and stats (configs/data/label.yaml).
#   scripts/02_label.sh <run dir>        DRY_RUN=1 prints the command only
source "$(dirname "$0")/_lib.sh"
RUN="${1:?usage: 02_label.sh <run dir>}"
ARGS="$(rl config-args "$PROJECT/configs/data/label.yaml")"
if [ -n "${DRY_RUN:-}" ]; then echo "router-lab label --run $RUN $ARGS"; exit 0; fi
eval rl label --run "\"$RUN\"" "$ARGS"
