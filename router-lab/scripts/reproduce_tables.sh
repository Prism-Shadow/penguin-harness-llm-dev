#!/usr/bin/env bash
# L0: rebuild every metrics file, table and the figure under results/ from the released predictions
# (results/predictions/) and the dataset (data/). CPU only, no key, a few seconds. The rebuilt files
# are byte-identical to the committed ones; `git diff --exit-code results/` shows it.
source "$(dirname "$0")/_lib.sh"
cd "$PROJECT"
rl tables --project . | tail -n 1
