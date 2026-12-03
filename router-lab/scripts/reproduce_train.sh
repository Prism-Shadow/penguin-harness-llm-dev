#!/usr/bin/env bash
# L1: retrain one config from scratch on a GPU in the LlamaFactory image, keep its best checkpoint by
# validation AUC, score validation and test, and evaluate it as reproduce_tables.sh does; prints
# the rerun's numbers beside the committed ones (<work>/report.json). About 5-10 minutes on one
# 32 GB GPU; no API calls. Results go to work/, never to results/.
#   scripts/reproduce_train.sh configs/train/best.yaml [work dir]
source "$(dirname "$0")/_lib.sh"
CFG="$(cd "$(dirname "${1:?usage: reproduce_train.sh <config.yaml> [work dir]}")" && pwd)/$(basename "$1")"
NAME="$(basename "$(readlink -f "$CFG")" .yaml)"
WORK="${2:-$PROJECT/work/$NAME}"
rl repro prepare --project "$PROJECT" --config "$(readlink -f "$CFG")" --work "$WORK" | tail -n 1
in_image "$WORK/run" "$WORK/job" "llamafactory-cli train /work/job/train.yaml > /work/job/train.log 2>&1"
exec "$PROJECT/scripts/04_evaluate.sh" "$(readlink -f "$CFG")" "$WORK/run/checkpoints/$NAME" "$WORK"
