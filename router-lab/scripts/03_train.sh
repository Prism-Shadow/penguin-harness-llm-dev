#!/usr/bin/env bash
# Step 4: train one config on the GPU, keep its best checkpoint by validation AUC, score and
# evaluate it: the same as reproduce_train.sh.
exec "$(dirname "$0")/reproduce_train.sh" "$@"
