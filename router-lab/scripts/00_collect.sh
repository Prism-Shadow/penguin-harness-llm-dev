#!/usr/bin/env bash
# L2, step 1: sample the candidate questions (configs/data/collect.yaml) into a new run directory.
# Downloads the six source datasets at their pinned revisions; no API calls, no cost.
#   scripts/00_collect.sh <run dir>        DRY_RUN=1 prints the command only
source "$(dirname "$0")/_lib.sh"
RUN="${1:?usage: 00_collect.sh <run dir>}"
ARGS="$(rl config-args "$PROJECT/configs/data/collect.yaml")"
if [ -n "${DRY_RUN:-}" ]; then echo "router-lab collect --run $RUN $ARGS"; exit 0; fi
eval rl collect --run "\"$RUN\"" "$ARGS"
