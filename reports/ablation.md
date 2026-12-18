# Whisper-small LoRA Ablation & Benchmark Report

> **Note:** Every value below is populated programmatically from `outputs/*.json` generated on Kaggle T4. Any unexecuted section displays `[PENDING_KAGGLE_RUN]`.

## 1. 3-Way Clean Test Ablation & S/D/I Error Breakdown

| Model | WER | CER | Substitutions (S) | Deletions (D) | Insertions (I) | Hallucinations Filtered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot `openai/whisper-small` | 50.39% | 30.13% | 4692 | 1373 | 1447 | 0 (0.00%) |
| LoRA (no SpecAugment) | 43.32% | 18.79% | 4504 | 854 | 1100 | 0 (0.00%) |
| LoRA + SpecAugment | 44.56% | 19.15% | 4576 | 891 | 1176 | 0 (0.00%) |

## 2. Calibrated SNR Stress Test (Clean vs. 20 dB / 10 dB / 5 dB)

| Model | Clean WER | 20 dB SNR WER | 10 dB SNR WER | 5 dB SNR WER |
| --- | ---: | ---: | ---: | ---: |
| Zero-Shot | 50.39% | 56.94% | 73.23% | 85.71% |
| LoRA | 43.32% | 47.65% | 58.84% | 69.13% |
| LoRA + SpecAugment | 44.56% | 47.93% | 57.14% | 68.84% |

![SNR Robustness Curve](snr_curve.png)

## 3. Merged LoRA Inference Benchmark: FP16 vs. INT8

| Backend | WER | CER | Real-Time Factor (RTF) | Peak GPU VRAM (MB) |
| --- | ---: | ---: | ---: | ---: |
| `pytorch_fp16` | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |
| `bnb_int8` | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |
| `faster_whisper_int8` | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |
