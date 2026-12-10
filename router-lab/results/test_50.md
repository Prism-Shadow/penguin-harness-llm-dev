Smoke set `router_test_50`, n = 50 of the 300 test questions (seed 0; stratified like the 300, by difficulty label, hy4 correctness and source). Thresholds are tuned on validation, as for the 300.

| Policy | Accuracy | Δ vs all-hy4 | Cost (CNY) | Savings | hy4 share | AUC |
| --- | --- | --- | --- | --- | --- | --- |
| All hy4-flash (no thinking) | 64.0% | -8.0 pt | 0.008 | 99.7% | 0.0% | – |
| All hy4 (thinking) | 72.0% | +0.0 pt | 2.733 | 0.0% | 100.0% | – |
| Oracle (hy4-flash when its first sample is right) | 82.0% | +10.0 pt | 1.626 | 40.5% | 36.0% | – |
| Router s-lora16: strings target, LoRA r16 (this lab's recipe) | 72.0% | +0.0 pt | 2.129 | 22.1% | 72.0% | 0.747 |
| Router base-1: strings target, full fine-tune, for comparison | 72.0% | +0.0 pt | 2.162 | 20.9% | 68.0% | 0.712 |
| Router b1-l64-lr5e5-e5: val-AUC best of the sweep | 70.0% | -2.0 pt | 1.753 | 35.9% | 56.0% | 0.713 |
| Ceiling: the labels as scores | 78.0% | +6.0 pt | 1.409 | 48.4% | 30.0% | 0.991 |

How much more 50 questions vary: 95% percentile bootstrap at the validation-tuned threshold (1,000 resamples) on the 300 and on the 50, and the range over 20 other stratified 50-question draws (seeds 1–20). The 50-question intervals are on average 2.7 times as wide.

| Router | Measure | 300 | 95% interval, 300 | 50 | 95% interval, 50 | 20 other draws of 50 |
| --- | --- | --- | --- | --- | --- | --- |
| s-lora16 | Δ vs all-hy4 (pt) | -1.7 | -4.3 to +1.0 | +0.0 | -6.0 to +6.0 | -8.0 to +2.0 |
| s-lora16 | Savings (%) | 17.4 | 11.9 to 23.5 | 22.1 | 7.4 to 39.2 | 4.3 to 24.5 |
| s-lora16 | AUC | 0.711 | 0.648 to 0.771 | 0.747 | 0.585 to 0.895 | 0.577 to 0.848 |
| base-1 | Δ vs all-hy4 (pt) | -0.3 | -3.7 to +2.3 | +0.0 | -8.0 to +8.0 | -4.0 to +4.0 |
| base-1 | Savings (%) | 20.1 | 14.4 to 26.4 | 20.9 | 8.7 to 35.6 | 9.8 to 27.9 |
| base-1 | AUC | 0.699 | 0.638 to 0.755 | 0.712 | 0.544 to 0.849 | 0.604 to 0.842 |
| b1-l64-lr5e5-e5 | Δ vs all-hy4 (pt) | -1.7 | -4.3 to +1.0 | -2.0 | -12.0 to +6.0 | -4.0 to +4.0 |
| b1-l64-lr5e5-e5 | Savings (%) | 20.9 | 15.1 to 26.8 | 35.9 | 18.6 to 55.1 | 9.3 to 28.3 |
| b1-l64-lr5e5-e5 | AUC | 0.705 | 0.644 to 0.763 | 0.713 | 0.559 to 0.853 | 0.620 to 0.865 |
