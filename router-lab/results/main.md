Test split, n = 300. A router's threshold is tuned on validation: the cheapest whose validation accuracy is within 1 point of always hy4.

| Policy | Accuracy | Δ vs all-hy4 | Cost (CNY) | Savings | hy4 share | AUC |
| --- | --- | --- | --- | --- | --- | --- |
| All hy4-flash (no thinking) | 60.7% | -11.7 pt | 0.043 | 99.7% | 0.0% | – |
| All hy4 (thinking) | 72.3% | +0.0 pt | 14.757 | 0.0% | 100.0% | – |
| Oracle (hy4-flash when its first sample is right) | 81.0% | +8.7 pt | 8.467 | 42.6% | 39.3% | – |
| Router s-lora16: strings target, LoRA r16 (this lab's recipe) | 70.7% | -1.7 pt | 12.197 | 17.4% | 70.7% | 0.711 |
| Router base-1: strings target, full fine-tune, for comparison | 72.0% | -0.3 pt | 11.798 | 20.1% | 68.7% | 0.699 |
| Router b1-l64-lr5e5-e5: val-AUC best of the sweep | 70.7% | -1.7 pt | 11.671 | 20.9% | 64.3% | 0.705 |
| Ceiling: the labels as scores | 75.3% | +3.0 pt | 6.912 | 53.2% | 31.3% | 0.990 |
