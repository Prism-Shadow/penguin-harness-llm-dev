Sorted by validation AUC. Test columns use the validation-tuned threshold; always hy4 scores 72.3% on test.

| Run | Target | Method | LR | Epochs | Balance | Kept step | Val AUC | Val threshold | Test AUC | Test acc (Δ) | Test savings | hy4 share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b1-l64-lr5e5-e5 | binary>=1 | LoRA r64 | 5.0e-5 | 5 | none | 150 | 0.741 | 0.3486 | 0.705 | 70.7% (-1.7 pt) | 20.9% | 64.3% |
| b1-l64-lr5e5 | binary>=1 | LoRA r64 | 5.0e-5 | 3 | none | 150 | 0.736 | 0.0293 | 0.741 | 71.7% (-0.7 pt) | 10.2% | 76.0% |
| b1-l64-lr5e5-bal | binary>=1 | LoRA r64 | 5.0e-5 | 3 | oversample | 160 | 0.736 | 0.0293 | 0.723 | 70.0% (-2.3 pt) | 35.9% | 49.3% |
| b1-l64-lr5e5-e2 | binary>=1 | LoRA r64 | 5.0e-5 | 2 | none | 100 | 0.708 | 0.2689 | 0.737 | 71.3% (-1.0 pt) | 22.5% | 58.3% |
| b1-lora64 | binary>=1 | LoRA r64 | 1.0e-4 | 3 | none | 125 | 0.703 | 0.0036 | 0.693 | 70.0% (-2.3 pt) | 16.0% | 68.7% |
| t-bin1 | binary>=1 | full | 1.0e-5 | 3 | none | 150 | 0.698 | 0.0534 | 0.689 | 69.7% (-2.7 pt) | 22.2% | 59.7% |
| b1-l64-lr5e5-e5-bal | binary>=1 | LoRA r64 | 5.0e-5 | 5 | oversample | 160 | 0.697 | 0.0017 | 0.683 | 70.3% (-2.0 pt) | 20.1% | 65.7% |
| s-lora16 | strings | LoRA r16 | 1.0e-4 | 3 | none | 125 | 0.688 | 0.1920 | 0.711 | 70.7% (-1.7 pt) | 17.4% | 70.7% |
| base-1 | strings | full | 1.0e-5 | 3 | none | 125 | 0.683 | 0.1268 | 0.699 | 72.0% (-0.3 pt) | 20.1% | 68.7% |
| bal-1 | strings | full | 1.0e-5 | 3 | oversample | 192 | 0.677 | 0.0012 | 0.669 | 71.0% (-1.3 pt) | 19.7% | 70.7% |
| t-count | count | full | 1.0e-5 | 3 | none | 150 | 0.655 | 0.1743 | 0.685 | 71.3% (-1.0 pt) | 12.1% | 74.3% |
| b1-lora16 | binary>=1 | LoRA r16 | 1.0e-4 | 3 | none | 125 | 0.653 | 0.2227 | 0.683 | 72.3% (+0.0 pt) | 4.1% | 87.7% |
| b1-l64-lr2e4 | binary>=1 | LoRA r64 | 2.0e-4 | 3 | none | 125 | 0.632 | 0.0759 | 0.693 | 71.3% (-1.0 pt) | 7.2% | 79.7% |
| t-bin2 | binary>=2 | full | 1.0e-5 | 3 | none | 50 | 0.599 | 0.2018 | 0.576 | 72.7% (+0.3 pt) | 3.5% | 95.7% |
