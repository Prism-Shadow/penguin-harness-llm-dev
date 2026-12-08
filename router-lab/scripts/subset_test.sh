#!/usr/bin/env bash
# The smoke test set: a stratified subset of the fixed 300-question test set (by difficulty label and
# source), for runs that only check the pipeline, such as the lab manual's command-line route. CPU
# only, no key, under a second. Writes data/llamafactory/router_test_<size>.json with its
# dataset_info.json entry, data/outcomes_test_<size>.jsonl and data/subset_test_<size>.json (the
# seed, the strata, both mixes and the ids). The defaults rebuild the committed router_test_50 byte
# for byte; `git diff --exit-code router-lab/data/` shows it.
#   scripts/subset_test.sh [size = 50] [seed = 0]
source "$(dirname "$0")/_lib.sh"
rl subset --run "$PROJECT/data" --of router_test --size "${1:-50}" --seed "${2:-0}" | tail -n 1
