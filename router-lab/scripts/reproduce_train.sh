#!/usr/bin/env bash
# L1: retrain one config from scratch on a GPU in the LlamaFactory image, keep its best checkpoint by
# validation AUC, score validation and test, and evaluate it as reproduce_tables.sh does; prints
# the rerun's numbers beside the committed ones (<work>/report.json). About 5-10 minutes on one
# 32 GB GPU; no API calls. Results go to work/, never to results/. TEST_SET=router_test_50 scores
# and evaluates the 50-question smoke set instead of the 300 (see 04_evaluate.sh).
#   [TEST_SET=router_test_50] scripts/reproduce_train.sh configs/train/s-lora16.yaml [work dir]
source "$(dirname "$0")/_lib.sh"
CFG="$(cd "$(dirname "${1:?usage: reproduce_train.sh <config.yaml> [work dir]}")" && pwd)/$(basename "$1")"
NAME="$(basename "$(readlink -f "$CFG")" .yaml)"
WORK="${2:-$(work_dir "$NAME")}"
rl repro prepare --project "$PROJECT" --config "$(readlink -f "$CFG")" --work "$WORK" --test-set "$TEST_SET" | tail -n 1
in_image "$WORK/run" "$WORK/job" "llamafactory-cli train /work/job/train.yaml > /work/job/train.log 2>&1"
exec "$PROJECT/scripts/04_evaluate.sh" "$(readlink -f "$CFG")" "$WORK/run/checkpoints/$NAME" "$WORK"
